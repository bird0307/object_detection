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

        Args:
            model_name (str): The name of the EfficientDet model to use (e.g., 'tf_efficientdet_d0').
            img_size (int): The input image size (must match the DataModule).
            num_classes (int): The number of classes in the dataset (e.g., 90 for COCO).
            lr (float): The learning rate.
            max_epochs (int): The total number of epochs for the LR scheduler.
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

        # 4. Create the 'train' wrapper
        # This wrapper takes raw images and targets, and returns the loss
        self.model = DetBenchTrain(base_model, config)

        # 5. Create the 'eval' wrapper
        # This wrapper takes raw images and returns final NMS-applied detections
        self.model_eval = DetBenchPredict(base_model)
        # Manually overwrite the eval wrapper's internal model
        # with our shared base_model.
        self.model_eval.model = base_model

        # 6. Stand-alone loss function (still needed for val loss)
        self.loss_fn = DetectionLoss(config)

        # 7. mAP metric
        self.val_map = MeanAveragePrecision(box_format="xyxy")

    def _format_targets(self, targets: list) -> dict:
        """
        Converts the target format from our DataModule (list of dicts)
        to the format expected by the effdet loss function (dict of batched tensors).

        Args:
            targets (list): A list of target dictionaries from the collate_fn.
                            [{'bbox': tensor, 'cls': tensor, 'img_size': tensor}, ...]

        Returns:
            dict: A dictionary formatted for the DetBenchTrain loss function.
                  {
                      'bbox': (B, N, 4) tensor,
                      'cls': (B, N) tensor,
                      'label_num_positives': (B,) tensor,
                      'img_size': (B, 2) tensor,
                      'img_scale': (B, 2) tensor,
                  }
        """
        target_boxes = [t["bbox"] for t in targets]
        target_classes = [t["cls"] for t in targets]

        # 1. Get img_size and calculate img_scale
        # 'img_size' is (original_h, original_w) from our DataModule
        img_sizes = torch.stack([t["img_size"] for t in targets]).to(self.device)

        # Calculate scales (target_size / original_size)
        img_sizes_list = []
        img_scales_list = []
        for t in targets:
            orig_h, orig_w = t["img_size"]
            # Append 4-element img_size [h, w, h, w]
            img_sizes_list.append(
                torch.tensor([orig_h, orig_w, orig_h, orig_w], device=self.device)
            )
            # Calculate scales (target_size / original_size)
            scale_h = self.hparams.img_size / orig_h.float()
            scale_w = self.hparams.img_size / orig_w.float()

            # Append 4-element img_scale [scale_h, scale_w, scale_h, scale_w]
            img_scales_list.append(
                torch.tensor([scale_h, scale_w, scale_h, scale_w], device=self.device)
            )
        img_sizes_tensor = torch.stack(img_sizes_list)
        img_scales_tensor = torch.stack(img_scales_list)

        # 2. Calculate num_positives (number of GT boxes for each image)
        # This is the key that caused the AssertionError.
        num_positives = torch.tensor(
            [t["cls"].shape[0] for t in targets], dtype=torch.int64, device=self.device
        )

        # 3. Pad the bounding boxes and classes
        # The bench wrapper expects tensors padded to the max number of
        # objects in the batch, not a list of tensors.
        max_boxes = 0
        if num_positives.sum() > 0:
            max_boxes = max(t.shape[0] for t in target_boxes)

        # effdet uses -1 as the "ignore" value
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
            # "img_size": img_sizes_tensor,
            "img_scale": img_scales_tensor,
        }

    def training_step(self, batch, batch_idx):
        images, targets = batch
        target_for_loss = self._format_targets(targets)

        # DetBenchTrain's forward pass computes the loss directly
        # It takes images AND targets
        loss_dict = self.model(images, target_for_loss)

        loss = loss_dict["loss"]

        # Log the the total loss and the sub-losses (class and box)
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
        # We MUST use the DetBenchTrain wrapper (self.model) to compute the loss,
        # as it's the only object that correctly processes the padded targets.
        targets_loss = self._format_targets(targets)
        # Force self.model (DetBenchTrain) into TRAIN mode to calculate loss.
        # In .eval() mode, it tries to run detections and crashes.
        self.model.train()
        loss_dict = self.model(images, targets_loss)
        # Put it back into eval mode for the rest of the validation loop
        self.model.eval()

        loss = loss_dict["loss"]
        self.log("val/loss", loss, prog_bar=True)
        # Log the sub-losses as well
        self.log_dict(
            {f"val/{k}": v for k, v in loss_dict.items() if k != "loss"},
            logger=True,
            on_step=False,
            on_epoch=True,
        )

        # --- 2. Calculate Validation Metrics (mAP) ---
        # Get final NMS-applied detections from the EVAL wrapper
        # This performs a second forward pass, which is necessary.
        detections_final = self.model_eval(images)

        # --- The rest of your metric logic is CORRECT ---
        preds_for_metric = []
        for d in detections_final:
            boxes_yxyx = d[:, :4]
            preds_for_metric.append(
                {
                    # 🚨 FIX: Convert yxyx -> xyxy
                    "boxes": boxes_yxyx[
                        :, [1, 0, 3, 2]
                    ],  # [x_min, y_min, x_max, y_max]
                    "scores": d[:, 4],
                    "labels": d[:, 5].int(),
                }
            )

        targets_for_metric = []
        for t in targets:
            boxes_yxyx = t["bbox"]  # These are from our collate_fn
            targets_for_metric.append(
                {
                    # Convert yxyx -> xyxy
                    "boxes": boxes_yxyx[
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
        # Compute the final mAP metrics
        map_metrics_raw = self.val_map.compute()

        # Log the metrics
        # Create a new dictionary, filtering out any non-scalar tensors.
        # We only log items where the value is a single-element tensor.
        map_metrics_to_log = {
            k: v for k, v in map_metrics_raw.items() if v.numel() == 1
        }

        # Log the filtered dictionary
        self.log_dict(map_metrics_to_log, logger=True)

        # Reset the metric for the next epoch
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
