import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from datasets.coco.coco_lmdb_datamodule import CocoLMDBDataModule
from model.effdet_lightning import EfficientDetModule


# --- Configuration (EDIT THESE) ---
IMG_SIZE = 512
BATCH_SIZE = 8
NUM_WORKERS = 4
NUM_CLASSES = 90  # COCO has 90 classes
LEARNING_RATE = 1e-4
MAX_EPOCHS = 50
TRAIN_LMDB_PATH = "/mnt/c/datasets/lmdb/coco/train2017"  # <-- MUST EDIT
VAL_LMDB_PATH = "/mnt/c/datasets/lmdb/coco/val2017"  # <-- MUST EDIT

# Optional: Use only N random samples
# TRAIN_SAMPLES_N = 1000
TRAIN_SAMPLES_N = 1000  # Set to None to use full dataset
# --- End Configuration ---


# --- 1. Set Seed ---
L.seed_everything(42, workers=True)

# --- 2. Initialize DataModule ---
# This assumes you have your modified CocoLMDBDataModule in a file
# named coco_lmdb_datamodule.py in the same folder.
datamodule = CocoLMDBDataModule(
    train_data_dir=TRAIN_LMDB_PATH,
    val_data_dir=VAL_LMDB_PATH,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    img_size=IMG_SIZE,
    train_samples_n=TRAIN_SAMPLES_N,
)

# --- 3. Initialize LightningModule ---
model = EfficientDetModule(
    model_name="tf_efficientdet_d0",
    img_size=IMG_SIZE,
    num_classes=NUM_CLASSES,
    lr=LEARNING_RATE,
    max_epochs=MAX_EPOCHS,
)

checkpoint_callback = ModelCheckpoint(monitor="val/loss", save_top_k=1, mode="min")

# --- 4. Initialize Trainer ---
# This is a minimal trainer setup
trainer = L.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="auto",
    devices="auto",
    logger=True,  # Uses TensorBoardLogger by default
    callbacks=[checkpoint_callback],
)

# --- 5. Start Training ---
print("Starting training...")
trainer.fit(model, datamodule=datamodule)

print("Training finished.")
