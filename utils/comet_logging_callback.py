import lightning as L
import torch
import numpy as np
from PIL import Image  # <-- Import the Image module from PIL

# --- Constants for un-normalization ---
# These are the standard ImageNet mean/std used in your datamodule
COCO_MEAN = [0.485, 0.456, 0.406]
COCO_STD = [0.229, 0.224, 0.225]


class CometLoggerImageCallback(L.Callback):
    """
    A Lightning Callback to log example images with ground truth and
    prediction bounding boxes to Comet.ml using the 'annotations' feature.
    """

    def __init__(
        self, log_every_n_epochs=1, log_first_n_batches=2, score_threshold=0.3
    ):
        """
        Args:
            log_every_n_epochs (int): Log images every N epochs.
            log_first_n_batches (int): Log images from the first N batches
                                       of each validation epoch.
            score_threshold (float): The minimum score to draw a predicted box.
        """
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.log_first_n_batches = log_first_n_batches
        self.score_threshold = score_threshold

        self.mean = torch.tensor(COCO_MEAN).view(3, 1, 1)
        self.std = torch.tensor(COCO_STD).view(3, 1, 1)

    def _unnormalize_image_to_numpy(self, image_tensor):
        """Converts a normalized (C, H, W) tensor back to an (H, W, 3) np.array"""
        self.mean = self.mean.to(image_tensor.device)
        self.std = self.std.to(image_tensor.device)

        img = image_tensor.clone() * self.std + self.mean
        img = img.permute(1, 2, 0)
        img_np = (img.clamp(0, 1) * 255).cpu().numpy().astype(np.uint8)

        return img_np

    def _format_annotations(self, preds, targets):
        """
        Formats predictions and targets into the list structure
        required by Comet's 'annotations' argument.
        """
        preds_data = []
        for box, score, label in zip(preds["boxes"], preds["scores"], preds["labels"]):
            if score < self.score_threshold:
                continue

            box_list = box.int().cpu().numpy().tolist()

            preds_data.append(
                {
                    "boxes": [box_list],
                    "label": str(label.item()),
                    "score": score.item(),
                }
            )

        gt_data = []
        for box, label in zip(targets["boxes"], targets["labels"]):
            box_list = box.int().cpu().numpy().tolist()

            gt_data.append(
                {
                    "boxes": [box_list],
                    "label": str(label.item()),
                    "score": 1.0,
                }
            )

        annotations_list = []

        if preds_data:
            annotations_list.append({"name": "Predictions", "data": preds_data})

        if gt_data:
            annotations_list.append({"name": "Ground Truth", "data": gt_data})

        return annotations_list

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Called at the end of each validation batch."""

        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return

        if batch_idx >= self.log_first_n_batches:
            return

        logger = trainer.logger
        if not logger or not hasattr(logger, "experiment"):
            print("CometLogger not found, skipping image logging.")
            return

        experiment = logger.experiment

        images = outputs["images"]
        preds_list = outputs["preds"]
        targets_list = outputs["targets"]

        for i in range(min(len(images), 4)):
            image_tensor = images[i]
            preds = preds_list[i]
            targets = targets_list[i]

            # Un-normalize image to a numpy array (H, W, 3)
            img_np = self._unnormalize_image_to_numpy(image_tensor)

            # Format the annotations
            annotations_list = self._format_annotations(preds, targets)

            # --- THIS IS THE FIX ---
            # Convert the NumPy array to a PIL Image object
            img_pil = Image.fromarray(img_np)

            # Log to Comet
            experiment.log_image(
                image_data=img_pil,  # <-- Pass the PIL Image
                name=f"epoch_{trainer.current_epoch:03d}_batch_{batch_idx:03d}_img_{i}",
                annotations=annotations_list,
            )
