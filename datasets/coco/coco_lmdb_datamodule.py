import io
import pickle
from pathlib import Path
from typing import Callable

import albumentations as A
import albumentations.pytorch as ap
import cv2
import lmdb
import numpy as np
import lightning as L
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset


class CocoLMDBDataset(Dataset):
    """
    PyTorch Dataset for COCO data stored in an LMDB database.
    """

    def __init__(self, lmdb_path: str, transform=None):
        super().__init__()
        self.lmdb_path = lmdb_path
        self.transform = transform

        # Open the LMDB environment. We'll keep it open.
        # It's recommended to do this in the main process and not in each worker.
        # The DataModule's setup hook is a good place to initialize this.
        self.env = None
        self.txn = None
        self.length = -1  # To be set in setup

    def _init_db(self):
        """Initializes the LMDB environment and transaction. To be called in the worker process."""
        self.env = lmdb.open(
            self.lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        self.txn = self.env.begin(write=False)

    def __len__(self):
        if self.length == -1:
            # This should be set by the DataModule's setup
            raise RuntimeError(
                "Dataset length not initialized. `setup()` must be called on the DataModule."
            )
        return self.length

    def __getitem__(self, index):
        # The environment should be initialized in each worker.
        if self.env is None or self.txn is None:
            self._init_db()

        # Fetch the data from LMDB
        value = self.txn.get(str(index).encode("utf-8"))

        # Deserialize the data package
        data_package = pickle.loads(value)

        # Decode image
        img_bytes = data_package["image"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Prepare annotations for transformation
        ann_dict = {
            "bboxes": data_package["bboxes"],
            "labels": data_package["labels"],
        }

        # The transform is the albumentations_map_fn from the DataModule
        if self.transform:
            return self.transform((img, ann_dict))

        return img, ann_dict


class CocoLMDBDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_data_dir: str,
        val_data_dir: str,
        batch_size: int = 1,
        num_workers: int = 4,
        img_size: int = 512,
        train_samples_n: int = None,
    ):
        super().__init__()
        self.train_data_dir = train_data_dir
        self.val_data_dir = val_data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size
        self.train_samples_n = train_samples_n

        self.train_transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=5,
                    p=0.4,
                    border_mode=cv2.BORDER_CONSTANT,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.3
                ),
                A.Blur(blur_limit=3, p=0.1),
                A.Resize(height=self.img_size, width=self.img_size, p=1.0),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], p=1.0
                ),
                ap.ToTensorV2(p=1.0),
            ],
            bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
        )

        self.val_transform = A.Compose(
            [
                A.Resize(height=self.img_size, width=self.img_size, p=1.0),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], p=1.0
                ),
                ap.ToTensorV2(p=1.0),
            ],
            bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
        )

    def albumentations_map_fn(self, sample):
        img_pil, ann_dict = sample[0], sample[1]

        img_np = np.array(img_pil)
        h, w = img_np.shape[:2]
        orig_size = (h, w)

        bboxes_coco = ann_dict["bboxes"]
        labels = ann_dict["labels"]

        is_training = self.trainer is not None and self.trainer.training
        transform = self.train_transform if is_training else self.val_transform

        transformed = transform(image=img_np, bboxes=bboxes_coco, labels=labels)

        # After resizing, some boxes might become invalid (w or h <= 0)
        # We need to filter these out.
        valid_boxes = []
        valid_labels = []
        for box, label in zip(transformed["bboxes"], transformed["labels"]):
            # Albumentations returns bboxes in 'coco' format [x, y, w, h]
            if box[2] > 0 and box[3] > 0:
                valid_boxes.append(box)
                valid_labels.append(label)

        return (
            transformed["image"],
            {
                "orig_size": torch.tensor(orig_size, dtype=torch.int64),
                "boxes": valid_boxes,
                "labels": valid_labels,
            },
        )

    def collate_fn(self, batch):
        images = [item[0] for item in batch]
        target_dicts_raw = [item[1] for item in batch]

        # Stack images. They are already padded (or resized) to the same size
        # and are torch.Tensors from the ToTensorV2 transform.
        images_batch = torch.stack(images)

        targets = []
        for target_dict in target_dicts_raw:
            # Boxes are in [x, y, w, h] (coco) format from our transform
            # target_dict["boxes"] and ["labels"] are lists from dataset.
            # Convert them to tensors here
            boxes_xywh = torch.tensor(target_dict["boxes"], dtype=torch.float32)
            labels = torch.tensor(target_dict["labels"], dtype=torch.int64)

            if boxes_xywh.shape[0] > 0:
                # Convert COCO boxes [x, y, w, h] to [ymin, xmin, ymax, xmax]
                # which is expected by the model/loss function.
                boxes_yxyx = torch.zeros_like(boxes_xywh)
                boxes_yxyx[:, 0] = boxes_xywh[:, 1]  # ymin = y
                boxes_yxyx[:, 1] = boxes_xywh[:, 0]  # xmin = x
                boxes_yxyx[:, 2] = boxes_xywh[:, 1] + boxes_xywh[:, 3]  # ymax = y + h
                boxes_yxyx[:, 3] = boxes_xywh[:, 0] + boxes_xywh[:, 2]  # xmax = x + w
            else:
                # Handle images with no boxes
                boxes_yxyx = torch.zeros((0, 4), dtype=torch.float32)

            # This is the target format our LightningModule expects
            new_target = {
                "bbox": boxes_yxyx,
                "cls": labels,
                "img_size": target_dict["orig_size"],
            }
            targets.append(new_target)

        # The batch is a tuple of (images_batch, targets_list)
        return images_batch, targets

    def _setup_dataset(self, lmdb_path: str, transform: Callable) -> CocoLMDBDataset:
        dataset = CocoLMDBDataset(lmdb_path=lmdb_path, transform=transform)
        # Safely get the length from the main process
        env = lmdb.open(
            lmdb_path, readonly=True, lock=False, readahead=False, meminit=False
        )
        with env.begin(write=False) as txn:
            dataset.length = int(txn.get(b"__len__").decode("utf-8"))
        env.close()
        return dataset

    def setup(self, stage: str = None):
        if stage == "fit" or stage is None:
            self.val_dataset = self._setup_dataset(
                self.val_data_dir, self.albumentations_map_fn
            )

            full_train_dataset = self._setup_dataset(
                self.train_data_dir, self.albumentations_map_fn
            )

            if self.train_samples_n is not None:
                full_len = len(full_train_dataset)

                # Ensure train_samples_n is not larger than the dataset
                if self.train_samples_n > full_len:
                    print(
                        f"Warning: Requested {self.train_samples_n} training samples, "
                        f"but dataset only has {full_len}. Using full dataset."
                    )
                    self.train_dataset = full_train_dataset
                else:
                    # Generate random indices
                    indices = np.random.choice(
                        full_len, self.train_samples_n, replace=False
                    )

                    # Create the Subset
                    self.train_dataset = Subset(full_train_dataset, indices)
                    print(
                        f"Using a random subset of {self.train_samples_n} samples for training."
                    )
            else:
                self.train_dataset = full_train_dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=1,
            collate_fn=self.collate_fn,
            shuffle=False,
        )
