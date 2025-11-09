import pickle
import argparse
import lmdb
import sys
from tqdm import tqdm
from pycocotools.coco import COCO
from pathlib import Path


def create_lmdb(root_dir_str, split, lmdb_path_str, map_size_gb=100):
    """
    Converts COCO dataset images and bounding box annotations into an LMDB
    using a standard COCO directory layout.

    Args:
        root_dir_str (str): Path to the COCO root directory.
        split (str): The dataset split (e.g., 'train2017', 'val2017').
        lmdb_path_str (str): Path to save the output LMDB directory.
        map_size_gb (int): Maximum size for the LMDB file in gigabytes.
    """

    root_dir = Path(root_dir_str)
    lmdb_path = Path(lmdb_path_str)

    # 1. Determine paths based on standard COCO format
    image_dir = root_dir / split
    ann_file = root_dir / "annotations" / f"instances_{split}.json"

    # 2. Validate paths
    print(f"Using COCO root: {root_dir}")
    if not image_dir.is_dir():
        print(f"Error: Image directory not found at: {image_dir}")
        sys.exit(1)
    if not ann_file.is_file():
        print(f"Error: Annotation file not found at: {ann_file}")
        sys.exit(1)

    print(f"Found Image Dir: {image_dir}")
    print(f"Found Annotation File: {ann_file}")

    # 3. Create LMDB environment
    lmdb_path.mkdir(parents=True, exist_ok=True)
    map_size = map_size_gb * 1024**3
    print(f"Creating LMDB at: {lmdb_path}")
    print(f"Setting map size to: {map_size_gb} GB")

    env = lmdb.open(str(lmdb_path), map_size=map_size)

    # 4. Load COCO annotations
    coco = COCO(str(ann_file))
    img_ids = sorted(coco.getImgIds())
    print(f"Found {len(img_ids)} images with annotations.")

    count = 0

    txn = env.begin(write=True)

    for i, img_id in enumerate(tqdm(img_ids, desc="Writing to LMDB")):

        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info["file_name"]
        img_path = image_dir / file_name

        if not img_path.exists():
            print(f"Warning: Image file not found, skipping: {img_path}")
            continue

        with open(img_path, "rb") as f:
            img_bytes = f.read()

        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        bboxes = []
        labels = []

        for ann in anns:
            if "bbox" in ann and ann.get("iscrowd", 0) == 0:
                bbox = ann["bbox"]
                # Check for degenerate bounding boxes (width or height is zero)
                if bbox[2] > 0 and bbox[3] > 0:
                    bboxes.append(bbox)
                    labels.append(ann["category_id"])

        data_package = {
            "image": img_bytes,
            "bboxes": bboxes,
            "labels": labels,
            "id": img_id,
            "file_name": file_name,
        }

        key = str(i).encode("utf-8")
        value = pickle.dumps(data_package)

        txn.put(key, value)
        count += 1

        if (i + 1) % 1000 == 0:
            txn.commit()
            txn = env.begin(write=True)

    txn.put(b"__len__", str(count).encode("utf-8"))
    txn.commit()

    print(f"\nSuccessfully created LMDB with {count} entries.")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert COCO dataset to LMDB using root directory."
    )

    parser.add_argument(
        "--root-dir",
        required=True,
        help="Path to the COCO root directory (e.g., /data/coco)",
    )
    parser.add_argument(
        "--split",
        required=True,
        help="The dataset split (e.g., 'train2017', 'val2017')",
    )
    parser.add_argument(
        "--lmdb-path", required=True, help="Path to output LMDB directory"
    )
    parser.add_argument(
        "--map-size",
        type=int,
        default=100,
        help="Max size (GB) for the LMDB file. Default: 100",
    )

    args = parser.parse_args()

    create_lmdb(args.root_dir, args.split, args.lmdb_path, args.map_size)
