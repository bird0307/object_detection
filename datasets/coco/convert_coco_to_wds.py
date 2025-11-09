import json
import argparse
from pathlib import Path
import webdataset as wds
from pycocotools.coco import COCO
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a COCO dataset into a sharded WebDataset format"
    )
    parser.add_argument(
        "--coco-root",
        type=str,
        default="./coco",
        help="Path to the root directory of the COCO dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./coco_wds/train",
        help="Path where the WebDataset .tar shards will be saved",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=10_000,
        help="Maximum number of samples (images) per shard",
    )

    return parser.parse_args()


def convert_coco_to_wds():
    args = parse_args()

    # --- Configuration ---
    ROOT_DIR = Path(args.coco_root)
    OUTPUT_DIR = Path(args.output_dir)
    SAMPLES_PER_SHARD = args.samples_per_shard

    # Assuming the standard COCO directory format
    TRAIN_IMG_DIR = ROOT_DIR / "train2017"
    TRAIN_ANN_FILE = ROOT_DIR / "annotations/instances_train2017.json"
    VAL_IMG_DIR = ROOT_DIR / "val2017"
    VAL_ANN_FILE = ROOT_DIR / "annotations/instances_val2017.json"

    # Webdataset configuration
    TRAIN_SHARD_PATTERN = "coco-train-%06d.tar"
    VAL_SHARD_PATTERN = "coco-val-%06d.tar"
    train_output_path = OUTPUT_DIR / TRAIN_SHARD_PATTERN
    val_output_path = OUTPUT_DIR / VAL_SHARD_PATTERN

    # Check if necessary files/directories exist
    if (
        not TRAIN_IMG_DIR.is_dir()
        or not TRAIN_ANN_FILE.is_file()
        or not VAL_IMG_DIR.is_dir()
        or not VAL_ANN_FILE.is_file()
    ):
        print("--- ERROR ---")
        print(
            f"Required image directory or annotation file not found under root: {ROOT_DIR}"
        )
        print(f"Looking for traib image directory: {TRAIN_IMG_DIR}")
        print(f"Looking for train annotation file: {TRAIN_ANN_FILE}")
        print(f"Looking for traib image directory: {VAL_IMG_DIR}")
        print(f"Looking for train annotation file: {VAL_ANN_FILE}")
        print("Please check your --coco-root argument.")
        return

    # Create the output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading COCO annotations from {TRAIN_ANN_FILE}")
    train_coco = COCO(str(TRAIN_ANN_FILE))
    img_ids = train_coco.getImgIds()
    print(f"Found {len(img_ids)} training images")

    # ShardWriter still needs a string path pattern
    with wds.ShardWriter(str(train_output_path), maxcount=SAMPLES_PER_SHARD) as sink:
        for img_id in tqdm(img_ids):
            img_info = train_coco.loadImgs(img_id)[0]
            img_filename = img_info["file_name"]

            img_path = TRAIN_IMG_DIR / img_filename

            ann_ids = train_coco.getAnnIds(imgIds=img_id)
            anns = train_coco.loadAnns(ann_ids)

            # --- Read the data ---
            try:
                img_data = img_path.read_bytes()
            except FileNotFoundError:
                print(f"\nWarning: Could not find image file {img_path}. Skipping...")
                continue

            # --- Format the annotation ---
            json_data = {
                "image_info": img_info,
                "annotations": anns,
            }

            # Create the sample
            sample = {
                "__key__": f"{img_id:012d}",
                "jpg": img_data,
                "json": json.dumps(json_data),
            }

            # Write the sample
            sink.write(sample)

    print("\nConversion for training complete.")
    print(f"Wrote {len(img_ids)} samples to shards in: {OUTPUT_DIR}")

    print(f"Loading COCO annotations from {VAL_ANN_FILE}")
    val_coco = COCO(str(VAL_ANN_FILE))
    img_ids = val_coco.getImgIds()
    print(f"Found {len(img_ids)} validation images")

    # ShardWriter still needs a string path pattern
    with wds.ShardWriter(str(val_output_path), maxcount=SAMPLES_PER_SHARD) as sink:
        for img_id in tqdm(img_ids):
            img_info = val_coco.loadImgs(img_id)[0]
            img_filename = img_info["file_name"]

            img_path = VAL_IMG_DIR / img_filename

            ann_ids = val_coco.getAnnIds(imgIds=img_id)
            anns = val_coco.loadAnns(ann_ids)

            # --- Read the data ---
            try:
                img_data = img_path.read_bytes()
            except FileNotFoundError:
                print(f"\nWarning: Could not find image file {img_path}. Skipping...")
                continue

            # --- Format the annotation ---
            json_data = {
                "image_info": img_info,
                "annotations": anns,
            }

            # Create the sample
            sample = {
                "__key__": f"{img_id:012d}",
                "jpg": img_data,
                "json": json.dumps(json_data),
            }

            # Write the sample
            sink.write(sample)

    print("\nConversion for validation complete.")
    print(f"Wrote {len(img_ids)} samples to shards in: {OUTPUT_DIR}")


if __name__ == "__main__":
    convert_coco_to_wds()
