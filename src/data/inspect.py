#importing csv reading
import csv

#importing json writing
import json

#importing path handling
from pathlib import Path

#importing image handling
from PIL import Image

#importing progress bar
from tqdm import tqdm


#setting dataset root
DATA_ROOT = Path("data/raw/cropandweed")

#setting input folders
IMAGES_DIR = DATA_ROOT / "images"
BBOXES_DIR = DATA_ROOT / "bboxes"
LABEL_IDS_DIR = DATA_ROOT / "labelIds"
PARAMS_DIR = DATA_ROOT / "params"

#setting output folder
OUTPUT_DIR = Path("data/processed/agrivla/manifests")

#setting useful dataset variants
VARIANTS = [
    "CropAndWeed",
    "CropOrWeed2",
    "CropsOrWeed9",
    "Fine24",
]


#reading bbox rows from csv
def read_bbox_rows(csv_path: Path):
    #returning empty list if missing
    if not csv_path.exists():
        return []

    #creating rows list
    rows = []

    #opening csv
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        #reading rows without header
        reader = csv.DictReader(
            file,
            fieldnames=[
                "left",
                "top",
                "right",
                "bottom",
                "label_id",
                "stem_x",
                "stem_y",
            ],
        )

        #processing rows
        for row in reader:
            #skipping empty rows
            if row["left"] is None:
                continue

            #adding parsed row
            rows.append(
                {
                    "left": int(float(row["left"])),
                    "top": int(float(row["top"])),
                    "right": int(float(row["right"])),
                    "bottom": int(float(row["bottom"])),
                    "label_id": int(float(row["label_id"])),
                    "stem_x": int(float(row["stem_x"])),
                    "stem_y": int(float(row["stem_y"])),
                }
            )

    #returning rows
    return rows


#checking whether stem is inside bbox
def stem_inside_bbox(row):
    #checking x coordinate
    x_ok = row["left"] <= row["stem_x"] <= row["right"]

    #checking y coordinate
    y_ok = row["top"] <= row["stem_y"] <= row["bottom"]

    #returning combined result
    return x_ok and y_ok


#reading image size
def read_image_size(image_path: Path):
    #opening image
    with Image.open(image_path) as image:
        #returning size
        return image.size


#building one manifest record
def build_record(image_path: Path):
    #getting image id
    image_id = image_path.stem

    #reading image size
    width, height = read_image_size(image_path)

    #creating record
    record = {
        "image_id": image_id,
        "image_path": str(image_path).replace("\\", "/"),
        "width": width,
        "height": height,
        "variants": {},
    }

    #processing variants
    for variant in VARIANTS:
        #setting paths
        bbox_path = BBOXES_DIR / variant / f"{image_id}.csv"
        bbox_eval_path = BBOXES_DIR / f"{variant}Eval" / f"{image_id}.csv"
        mask_path = LABEL_IDS_DIR / variant / f"{image_id}.png"

        #reading bbox rows
        rows = read_bbox_rows(bbox_path)

        #reading eval bbox rows
        eval_rows = read_bbox_rows(bbox_eval_path)

        #counting valid stems
        stems_inside = sum(stem_inside_bbox(row) for row in rows)

        #creating variant record
        record["variants"][variant] = {
            "bbox_path": str(bbox_path).replace("\\", "/") if bbox_path.exists() else None,
            "bbox_eval_path": str(bbox_eval_path).replace("\\", "/") if bbox_eval_path.exists() else None,
            "mask_path": str(mask_path).replace("\\", "/") if mask_path.exists() else None,
            "num_instances": len(rows),
            "num_eval_instances": len(eval_rows),
            "num_stems_inside_bboxes": stems_inside,
            "has_bboxes": bbox_path.exists(),
            "has_eval_bboxes": bbox_eval_path.exists(),
            "has_mask": mask_path.exists(),
        }

    #returning record
    return record


#building full manifest
def build_manifest():
    #creating output folder
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #collecting image paths
    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))

    #checking images exist
    if not image_paths:
        raise FileNotFoundError(f"no images found in {IMAGES_DIR}")

    #creating manifest
    manifest = {
        "project": "AgriVLA",
        "dataset": "CropAndWeed",
        "data_root": str(DATA_ROOT).replace("\\", "/"),
        "num_images": len(image_paths),
        "variants": VARIANTS,
        "records": [],
    }

    #creating summary
    summary = {
        "num_images": len(image_paths),
        "variants": {},
    }

    #initializing variant summary
    for variant in VARIANTS:
        summary["variants"][variant] = {
            "images_with_bboxes": 0,
            "images_with_eval_bboxes": 0,
            "images_with_masks": 0,
            "total_instances": 0,
            "total_eval_instances": 0,
            "total_stems_inside_bboxes": 0,
        }

    #building records
    for image_path in tqdm(image_paths, desc="building cropandweed manifest"):
        #building record
        record = build_record(image_path)

        #adding record
        manifest["records"].append(record)

        #updating summary
        for variant in VARIANTS:
            #reading variant info
            info = record["variants"][variant]

            #counting availability
            if info["has_bboxes"]:
                summary["variants"][variant]["images_with_bboxes"] += 1

            if info["has_eval_bboxes"]:
                summary["variants"][variant]["images_with_eval_bboxes"] += 1

            if info["has_mask"]:
                summary["variants"][variant]["images_with_masks"] += 1

            #counting instances
            summary["variants"][variant]["total_instances"] += info["num_instances"]
            summary["variants"][variant]["total_eval_instances"] += info["num_eval_instances"]
            summary["variants"][variant]["total_stems_inside_bboxes"] += info["num_stems_inside_bboxes"]

    #setting output paths
    manifest_path = OUTPUT_DIR / "agrivla_manifest.json"
    summary_path = OUTPUT_DIR / "cropandweed_summary.json"

    #writing manifest
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    #writing summary
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    #printing summary
    print()
    print("manifest built")
    print(f"images: {len(image_paths)}")
    print(f"manifest: {manifest_path}")
    print(f"summary: {summary_path}")
    print()

    #printing variant summary
    for variant, stats in summary["variants"].items():
        print(f"{variant}:")
        print(f"  images with bboxes: {stats['images_with_bboxes']}")
        print(f"  images with eval bboxes: {stats['images_with_eval_bboxes']}")
        print(f"  images with masks: {stats['images_with_masks']}")
        print(f"  total instances: {stats['total_instances']}")
        print(f"  total eval instances: {stats['total_eval_instances']}")
        print(f"  stems inside bboxes: {stats['total_stems_inside_bboxes']}")


#if running directly
if __name__ == "__main__":
    #building manifest
    build_manifest()