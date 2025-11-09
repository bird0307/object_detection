import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

# Import the modules you just created
from datasets.coco.coco_lmdb_datamodule import CocoLMDBDataModule
from model.detr_lightning import DetrLightningModule

# --- Configuration ---
DATA_DIR = "/mnt/c/datasets/webdatasets/coco"  # Your path
BATCH_SIZE = 8
NUM_WORKERS = 4
NUM_CLASSES_COCO = 91  # 80 categories + 11 "stuff"
LR = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
EPOCHS = 50

# 1. Initialize DataModule
# Note: The batch size is passed to the DataModule
data_module = CocoLMDBDataModule(
    train_data_dir="/mnt/c/datasets/lmdb/coco/train2017",
    val_data_dir="/mnt/c/datasets/lmdb/coco/val2017",
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

# 2. Initialize LightningModule
model = DetrLightningModule(
    lr=LR,
    lr_backbone=LR_BACKBONE,
    weight_decay=WEIGHT_DECAY,
    num_classes=NUM_CLASSES_COCO,
    # Pass batch_size to hparams for logging
    # batch_size=BATCH_SIZE
    # (Actually, Lightning does this automatically if you pass it to Trainer)
)

# 3. Initialize Logger
logger = TensorBoardLogger("tb_logs", name="detr_coco_finetune")

# 4. Initialize Trainer
trainer = pl.Trainer(
    max_epochs=EPOCHS,
    accelerator="gpu",
    devices=1,
    logger=logger,
    gradient_clip_val=0.1,  # Recommended for DETR
    precision=16,  # Mixed precision
    val_check_interval=1000,
)

# 5. Start Training
print("Starting training...")
trainer.fit(model, datamodule=data_module)

print("Training finished.")

# 6. (Optional) Run Test
# trainer.test(model, datamodule=data_module)
