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
        debug: bool = False,  # You can leave this in, it's harmless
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

        # 4. Create the 'train' wrapper
        self.model = DetBenchTrain(base_model, config)

        # 5. Create the 'eval' wrapper
        self.model_eval = DetBenchPredict(base_model)
        self.model_eval.model = base_model  # Share the base model

        # 6. Stand-alone loss function
        self.loss_fn = DetectionLoss(config)

        # 7. mAP metric
        self.val_map = MeanAveragePrecision(box_format="xyxy")

    def _format_targets(self, targets: list) -> dict:
        """
        Converts the target format from our DataModule (list of dicts)
        to the format expected by the effdet loss function (dict of batched tensors).
        """
        target_boxes = [t["bbox"] for t in targets]
        target_classes = [t["cls"] for t in targets]

        img_sizes_list = []
        img_scales_list = []
        for t in targets:
            orig_h, orig_w = t["img_size"]
            img_sizes_list.append(torch.tensor([orig_h, orig_w], device=self.device))
            scale_h = self.hparams.img_size / orig_h.float()
            scale_w = self.hparams.img_size / orig_w.float()
            img_scales_list.append(torch.tensor([scale_h, scale_w], device=self.device))

        img_sizes_tensor = torch.stack(img_sizes_list)
        img_scales_tensor = torch.stack(img_scales_list)

        num_positives = torch.tensor(
            [t["cls"].shape[0] for t in targets], dtype=torch.int64, device=self.device
        )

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
            "img_size": img_sizes_tensor,
            "img_scale": img_scales_tensor,
        }

    def training_step(self, batch, batch_idx):
        images, targets = batch
        target_for_loss = self._format_targets(targets)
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
        targets_loss = self._format_targets(targets)
        self.model.train()
        loss_dict = self.model(images, targets_loss)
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
        # These predictions are in SCALED (0-512) pixel coordinates
        detections_final = self.model_eval(images)

        preds_for_metric = []
        for d in detections_final:
            boxes_yxyx_scaled = d[:, :4]
            preds_for_metric.append(
                {
                    # Convert scaled yxyx -> scaled xyxy
                    "boxes": boxes_yxyx_scaled[:, [1, 0, 3, 2]],
                    "scores": d[:, 4],
                    "labels": d[:, 5].int(),
                }
            )

        targets_for_metric = []
        for t in targets:
            # These boxes are also in SCALED (0-512) pixel coordinates
            # (from our collate_fn)
            boxes_yxyx_scaled = t["bbox"]

            # --- THIS IS THE FIX ---
            # We must NOT normalize them. We use the scaled boxes directly.

            targets_for_metric.append(
                {
                    # Convert scaled yxyx -> scaled xyxy
                    "boxes": boxes_yxyx_scaled[:, [1, 0, 3, 2]],
                    "labels": t["cls"].int() - 1,  # Keep the 1-90 -> 0-89 fix
                }
            )

        # Update the mAP metric
        self.val_map.update(preds_for_metric, targets_for_metric)

        # --- 3. DEBUGGING BLOCK ---
        # (This code will no longer be reached if you turn off debug,
        # but it's safe to leave in)
        if self.hparams.debug and batch_idx == 0:
            print("\n" + "=" * 50)
            print("--- DEBUG: preds_for_metric (Batch 0) ---")
            print(f"(List of {len(preds_for_metric)} dicts)")
            for i, p in enumerate(preds_for_metric):
                print(f"  Image {i}:")
                print(f"    boxes shape: {p['boxes'].shape}")
                if p["boxes"].shape[0] > 0:
                    print(
                        f"    boxes (min/max): {p['boxes'].min():.4f} / {p['boxes'].max():.4f}"
                    )
                    print(
                        f"    labels (min/max): {p['labels'].min()} / {p['labels'].max()}"
                    )
            print("=" * 50)

            print("--- DEBUG: targets_for_metric (Batch 0) ---")
            print(f"(List of {len(targets_for_metric)} dicts)")
            for i, t in enumerate(targets_for_metric):
                print(f"  Image {i}:")
                print(f"    boxes shape: {t['boxes'].shape}")
                if t["boxes"].shape[0] > 0:
                    print(
                        f"    boxes (min/max): {t['boxes'].min():.4f} / {t['boxes'].max():.4f}"
                    )
                    print(
                        f"    labels (min/max): {t['labels'].min()} / {t['labels'].max()}"
                    )
            print("=" * 50)

            raise RuntimeError("Debug step complete. Stopping training.")

        return {
            "images": images,
            "preds": preds_for_metric,
            "targets": targets_for_metric,
        }

    def on_validation_epoch_end(self):
        map_metrics_raw = self.val_map.compute()
        map_metrics_to_log = {
            k: v for k, v in map_metrics_raw.items() if v.numel() == 1
        }
        self.log_dict(map_metrics_to_log, logger=True)
        self.val_map.reset()

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
