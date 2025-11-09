from pathlib import Path
import json
import torch
import webdataset as wds
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import numpy as np
import cv2
import albumentations as A

# We don't need ToTensorV2 anymore, processor will handle it
# from albumentations.pytorch.transforms import ToTensorV2

# Import the processor
from transformers import DetrImageProcessor


class CocoWebDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str = "./coco_wds/train",
        batch_size: int = 1,
        num_workers: int = 4,
        num_shards: int = 12,
        img_size: int = 512,  # Note: The processor will handle the final sizing
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_shards = num_shards
        self.img_size = img_size  # We can still use this for Albumentations' max size

        # 1. Load the processor
        # This will handle resizing, padding, normalization, and pixel_mask creation
        self.processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")

        # 2. Define Albumentations pipeline for training (AUGMENTATION ONLY)
        # We REMOVE Resizing, Padding, Normalizing, and ToTensorV2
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
                # Optional: Ensure image isn't *too* big, but let processor do final resize
                A.LongestMaxSize(max_size=self.img_size, p=1.0),
            ],
            # Use A.BboxParams from albumentations directly
            # format='coco' is [x, y, w, h] (pixel-based)
            bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
        )

        # 3. Define Validation transform (No augmentation)
        self.val_transform = A.Compose(
            [
                A.LongestMaxSize(max_size=self.img_size, p=1.0),
            ],
            bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
        )

    def albumentations_map_fn(self, sample):
        """
        Applies Albumentations (augmentations only).
        Input: (PIL.Image, JSON_dict)
        Output: (augmented_np_image, target_dict)
        """
        img_pil, ann_dict = sample[0], sample[1]

        # 1. Convert PIL Image to numpy array (H, W, C)
        img_np = np.array(img_pil)

        # 2. Get original image size (for processor)
        h, w = img_np.shape[:2]
        orig_size = (h, w)

        # 3. Extract bounding boxes (COCO format: [x, y, w, h]) and labels
        bboxes_coco = [ann["bbox"] for ann in ann_dict["annotations"]]
        labels = [ann["category_id"] for ann in ann_dict["annotations"]]

        # 4. Select transformation pipeline
        is_training = self.trainer is not None and self.trainer.training
        transform = self.train_transform if is_training else self.val_transform

        # 5. Apply Albumentations
        transformed = transform(image=img_np, bboxes=bboxes_coco, labels=labels)

        # 6. Prepare output for the *collate_fn*
        # We pass the NumPy image and a dict of augmented pixel-boxes
        return (
            transformed["image"],  # This is an augmented np.array
            {
                "orig_size": torch.tensor(orig_size, dtype=torch.int64),
                "boxes": transformed["bboxes"],  # Pixel-based, 'coco' format
                "labels": transformed["labels"],  # List of ints
            },
        )

    def collate_fn(self, batch):
        """
        This is the new, critical collate_fn.
        It uses the DetrImageProcessor to create the model-ready batch.
        """
        # 1. Unzip the batch
        images = [item[0] for item in batch]  # List of np.arrays
        target_dicts_raw = [item[1] for item in batch]  # List of dicts

        # 2. Format annotations for the processor
        # The processor expects COCO-style annotations
        annotations = []
        for target_dict in target_dicts_raw:
            ann_data = {
                "image_id": torch.tensor(0),  # Dummy image_id
                "orig_size": target_dict["orig_size"],
                "size": target_dict["orig_size"],  # Will be updated by processor
                "annotations": [],
            }
            for box, label in zip(target_dict["boxes"], target_dict["labels"]):
                ann_data["annotations"].append(
                    {
                        "iscrowd": 0,
                        "category_id": label,
                        "bbox": box,  # [x, y, w, h]
                        "area": box[2] * box[3],  # w * h
                    }
                )
            annotations.append(ann_data)

        # 3. Use the processor to create the batch
        # This will:
        # - Resize/pad/normalize images and create 'pixel_values'
        # - Create 'pixel_mask'
        # - Convert 'annotations' into the 'labels' format
        #   (normalized, cxcywh)
        batch_dict = self.processor(
            images=images,
            annotations=annotations,
            return_tensors="pt",
            # padding=True,
        )

        # The processor nests 'labels' inside the batch_dict.
        # This is exactly what our LightningModule will expect.
        return batch_dict

    def setup(self, stage: str = None):
        shard_range = "{%06d..%06d}" % (0, self.num_shards - 1)

        train_urls = str(self.data_dir / "coco-train-") + shard_range + ".tar"
        self.train_dataset = (
            wds.WebDataset(train_urls, shardshuffle=5)
            .shuffle(1000)
            .decode("pil")
            .to_tuple("jpg", "json")
            .map(self.albumentations_map_fn)
        )

        val_urls = str(self.data_dir / "coco-val-000000.tar")
        self.val_dataset = (
            wds.WebDataset(val_urls, shardshuffle=False)
            .decode("pil")
            .to_tuple("jpg", "json")
            .map(self.albumentations_map_fn)
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,  # Use the new class method
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=1,
            collate_fn=self.collate_fn,  # Use the new class method
        )


if __name__ == "__main__":
    dm = CocoWebDataModule(data_dir="/mnt/c/datasets/webdatasets/coco")
    dm.setup(stage="fit")
    train_loader = dm.train_dataloader()

    for item in train_loader:
        print(item)
        break

#
