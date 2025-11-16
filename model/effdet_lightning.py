import torch
import lightning as L
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from effdet import (
    create_model,
    get_efficientdet_config,
    EfficientDet,
    DetBenchTrain,
    DetBenchPredict,
)
from effdet.loss import DetectionLoss

from torchmetrics.detection import MeanAveragePrecision


class EfficientDetModule(L.LightningModule):
    """
    A PyTorch Lightning module for training an EffientDet model.
    """

    def __init__(
        self,
        model_name: str = "tf_efficientdet_d0",
        img_size: int = 512,
        num_classes: int = 90,
        lr: float = 1e-4,
        max_epochs: int = 50,
    ):
        """
        Initializes the model, loss function, and metrics.
        """
        super().__init__()
        self.save_hyperparameters()

        # 1. Get the base config
        config = get_efficientdet_config(model_name)

        # 2. Modify config for your dataset
        config.num_classes = self.hparams.num_classes
        config.image_size = (self.hparams.img_size, self.hparams.img_size)

        # 3. Create ONE base model
        base_model = EfficientDet(config, pretrained_backbone=True)

        # 4. Create the 'train' wrapper (reverting to original structure)
        # This wrapper takes raw images and targets, and returns the loss
        self.model = DetBenchTrain(base_model, config)

        # 5. Create the 'eval' wrapper (reverting to original structure)
        # This wrapper takes raw images and returns final NMS-applied detections
        self.model_eval = DetBenchPredict(base_model)
        self.model_eval.model = base_model  # Share the base model

        # 6. Stand-alone loss function (still needed for val loss)
        self.loss_fn = DetectionLoss(config)

        # 7. mAP metric
        # We will feed it normalized boxes, so format is still xyxy
        self.val_map = MeanAveragePrecision(box_format="xyxy")

    def _format_targets(self, targets: list) -> dict:
        """
        Converts the target format from our DataModule (list of dicts)
        to the format expected by the effdet loss function (dict of batched tensors).

        We are reverting to the 2-element tensors for size/scale, as this
        is correct for the DetBenchTrain loss calculation.
        """
        target_boxes = [t["bbox"] for t in targets]
        target_classes = [t["cls"] for t in targets]

        # 1. Get img_size and calculate img_scale
        img_sizes_list = []
        img_scales_list = []
        for t in targets:
            orig_h, orig_w = t["img_size"]

            # Use 2-element tensors [h, w]
            img_sizes_list.append(torch.tensor([orig_h, orig_w], device=self.device))

            scale_h = self.hparams.img_size / orig_h.float()
            scale_w = self.hparams.img_size / orig_w.float()

            # Use 2-element tensors [scale_h, scale_w]
            img_scales_list.append(torch.tensor([scale_h, scale_w], device=self.device))

        img_sizes_tensor = torch.stack(img_sizes_list)
        img_scales_tensor = torch.stack(img_scales_list)

        # 2. Calculate num_positives
        num_positives = torch.tensor(
            [t["cls"].shape[0] for t in targets], dtype=torch.int64, device=self.device
        )

        # 3. Pad the bounding boxes and classes
        max_boxes = 0
        if num_positives.sum() > 0:
            max_boxes = max(t.shape[0] for t in target_boxes)

        padded_boxes = torch.full(
            (len(targets), max_boxes, 4), -1.0, dtype=torch.float32, device=self.device
        )
        padded_classes = torch.full(
            (len(targets), max_boxes), -1, dtype=torch.int64, device=self.device
        )

        for i, (boxes, classes) in enumerate(zip(target_boxes, target_classes)):
            if boxes.shape[0] > 0:
                padded_boxes[i, : boxes.shape[0], :] = boxes
                padded_classes[i, : classes.shape[0]] = classes

        return {
            "bbox": padded_boxes,
            "cls": padded_classes,
            "label_num_positives": num_positives,
            "img_size": img_sizes_tensor,  # (B, 2)
            "img_scale": img_scales_tensor,  # (B, 2)
        }

    def training_step(self, batch, batch_idx):
        images, targets = batch
        target_for_loss = self._format_targets(targets)

        # DetBenchTrain's forward pass computes the loss directly
        # In train() mode, this does not call the broken detection code.
        loss_dict = self.model(images, target_for_loss)

        loss = loss_dict["loss"]

        self.log("train/loss", loss, prog_bar=True)
        self.log_dict(
            {f"train/{k}": v for k, v in loss_dict.items() if k != "loss"},
            logger=True,
            on_step=True,
            on_epoch=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        images, targets = batch

        # --- 1. Calculate Validation Loss ---
        # We MUST use the DetBenchTrain wrapper (self.model) to compute the loss.
        targets_loss = self._format_targets(targets)
        # Force self.model (DetBenchTrain) into TRAIN mode to calculate loss.
        # This avoids its broken eval-mode path.
        self.model.train()
        loss_dict = self.model(images, targets_loss)
        # Put it back into eval mode for the rest of the validation loop
        self.model.eval()

        loss = loss_dict["loss"]
        self.log("val/loss", loss, prog_bar=True)
        self.log_dict(
            {f"val/{k}": v for k, v in loss_dict.items() if k != "loss"},
            logger=True,
            on_step=False,
            on_epoch=True,
        )

        # --- 2. Calculate Validation Metrics (mAP) ---
        # Get final NMS-applied detections from the EVAL wrapper
        #
        # --- THIS IS THE FIX ---
        # We call model_eval *without* img_scales or img_sizes.
        # This bypasses the broken clipping and scaling functions.
        # Detections will be (0, 1) normalized yxyx.
        detections_final = self.model_eval(images)

        preds_for_metric = []
        for d in detections_final:
            boxes_yxyx_norm = d[:, :4]  # These are (0, 1) normalized
            preds_for_metric.append(
                {
                    # Convert normalized yxyx -> normalized xyxy
                    "boxes": boxes_yxyx_norm[
                        :, [1, 0, 3, 2]
                    ],  # [x_min, y_min, x_max, y_max]
                    "scores": d[:, 4],
                    "labels": d[:, 5].int(),
                }
            )

        targets_for_metric = []
        for t in targets:
            # t["bbox"] is from our collate_fn, scaled to (0, 512)
            boxes_yxyx_scaled = t["bbox"]

            # --- THIS IS THE FIX ---
            # Normalize the target boxes to (0, 1) to match the preds
            # We assume all images are 512x512 at this point
            boxes_yxyx_norm = boxes_yxyx_scaled / self.hparams.img_size

            targets_for_metric.append(
                {
                    # Convert normalized yxyx -> normalized xyxy
                    "boxes": boxes_yxyx_norm[
                        :, [1, 0, 3, 2]
                    ],  # [x_min, y_min, x_max, y_max]
                    "labels": t["cls"].int(),
                }
            )

        # Update the mAP metric
        self.val_map.update(preds_for_metric, targets_for_metric)

    def on_validation_epoch_end(self):
        """
        Called at the end of the validation epoch to compute and log mAP.
        """
        map_metrics_raw = self.val_map.compute()
        map_metrics_to_log = {
            k: v for k, v in map_metrics_raw.items() if v.numel() == 1
        }
        self.log_dict(map_metrics_to_log, logger=True)
        self.val_map.reset()

    def configure_optimizers(self):
        """
        Configures the optimizer and learning rate scheduler.
        """
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
