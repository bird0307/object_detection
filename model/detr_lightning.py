import torch
import pytorch_lightning as pl
from transformers import DetrForObjectDetection, DetrImageProcessor
from torchmetrics.detection import MeanAveragePrecision


class DetrLightningModule(pl.LightningModule):
    def __init__(
        self,
        lr: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-4,
        num_classes: int = 91,
    ):
        """
        Initializes the DETR model, processor and metrics

        Args:
            num_classes (int): Number of classes. For COCO, this is 91.
                               The model head will be re-initialized.
            lr (float): Learning rate
        """
        super().__init__()
        self.save_hyperparameters()

        # 1. Load the model
        self.model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,  # Replace pre-trained head
        )

        # 2. Load the processor (for post-processing in val)
        self.processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")

        # 3. Initialize the COCO mAP metric
        # We use box_format='cxcywh' because of our DataModules processor
        # and the model's output are in this format.
        # But wait, torchmetrics wants the *input* format.
        # Let's check the val_step. We post-process to get the 'preds'.
        # self.processor.post_process_object_detection returns xyxy
        # So we shoud use 'xyxy.
        self.val_map = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    def forward(self, pixel_values, pixel_mask):
        return self.model(pixel_values=pixel_values, pixel_mask=pixel_mask)

    def common_step(self, batch, batch_idx):
        """
        Common logic for training and validation.
        The batch is a dict from our new collate_fn.
        """
        pixel_values = batch["pixel_values"]
        pixel_mask = batch["pixel_mask"]
        labels_raw = batch["labels"]  # List of dicts (with tensors on CPU)

        labels = []
        for l in labels_raw:
            labels.append(
                {
                    "class_labels": l["class_labels"].to(self.device),
                    "boxes": l["boxes"].to(self.device),
                }
            )

        # Forward pass
        # The model computes the loss internally when 'labels' are provided
        outputs = self.model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            labels=labels,
        )

        loss = outputs.loss
        loss_dict = outputs.loss_dict

        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        # Ensure the model is in training mode
        self.model.train()

        loss, loss_dict = self.common_step(batch, batch_idx)

        # Log training losses
        self.log("train/loss", loss, batch_size=self.hparams.get("batch_size"))
        for k, v in loss_dict.items():
            self.log(f"train/{k}", v.item(), batch_size=self.hparams.get("batch_size"))

        return loss

    def validation_step(self, batch, batch_idx):
        loss, loss_dict = self.common_step(batch, batch_idx)
        self.log("val/loss", loss, batch_size=self.hparams.get("batch_size"))
        for k, v in loss_dict.items():
            self.log(f"val/{k}", v.item(), batch_size=self.hparams.get("batch_size"))

        # --- mAP Calculation ---
        pixel_values = batch["pixel_values"]
        pixel_mask = batch["pixel_mask"]
        labels_raw = batch["labels"]

        # 1. Get raw predictions (no labels)
        outputs = self.model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
        )

        # 2. Post-process predictions
        # We need the original image sizes which our DataModule now provides
        # in the 'labels' dict
        orig_sizes = torch.stack([label["orig_size"] for label in labels_raw])

        # Use processor to convert model outputs to COCO format (xyxy)
        preds = self.processor.post_process_object_detection(
            outputs=outputs,
            threshold=0.1,
            target_sizes=orig_sizes,
        )

        # 3. Format ground truths for torchmetrics (xyxy)
        targets = []
        for label_dict in labels_raw:  # Iterate over CPU list

            boxes_norm_cxcywh = label_dict["boxes"].to(self.device)
            class_labels = label_dict["class_labels"].to(self.device)
            img_size_h, img_size_w = label_dict["orig_size"]

            # Un-normalize and convert cxcywh to xyxy
            scale_factor = torch.tensor(
                [img_size_w, img_size_h, img_size_w, img_size_h], device=self.device
            )
            boxes_unnorm_cxcywh = boxes_norm_cxcywh * scale_factor

            boxes_unnorm_xyxy = self.cxcywh_to_xyxy(boxes_unnorm_cxcywh)

            targets.append(
                {
                    "boxes": boxes_unnorm_xyxy,
                    "labels": class_labels,  # Use the device-moved labels
                }
            )

        # 4. Update the metric
        self.val_map.update(preds, targets)

    def on_validation_epoch_end(self):
        metrics = self.val_map.compute()

        self.log("val/map", metrics["map"], prog_bar=True)
        self.log("val/map_50", metrics["map_50"], prog_bar=True)
        self.log("val/map_75", metrics["map_75"], prog_bar=True)

        self.val_map.reset()

    def configure_optimizers(self):
        param_dicts = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if "backbone" not in n and p.requires_grad
                ]
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if "backbone" in n and p.requires_grad
                ],
                "lr": self.hparams.lr_backbone,
            },
        ]

        optimizer = torch.optim.AdamW(
            param_dicts, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100)

        return [optimizer], [scheduler]

    def cxcywh_to_xyxy(self, boxes):
        """Helper to convert box formats"""
        x_c, y_c, w, h = boxes.unbind(-1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=-1)
