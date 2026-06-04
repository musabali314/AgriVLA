#importing json handling
import json

#importing random utilities
import random

#importing path handling
from pathlib import Path

#importing collections
from collections import defaultdict


#setting paths
MANIFEST_PATH = Path("data/processed/agrivla/manifests/agrivla_manifest.json")
OUTPUT_DIR = Path("data/processed/agrivla/splits")
OUTPUT_PATH = OUTPUT_DIR / "croporweed2_session_split.json"


#setting variant to use for v0.2
VARIANT = "CropOrWeed2"


#setting split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


#setting reproducibility
RANDOM_SEED = 42


#extracting session id from image id
def get_session_id(image_id: str) -> str:
    #splitting filename such as ave-0035-0001 or vwg-1304-0007
    parts = image_id.split("-")

    #checking expected format
    if len(parts) < 3:
        return image_id

    #returning recording session id
    return f"{parts[0]}-{parts[1]}"


#loading manifest
def load_manifest(path: Path):
    #opening file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


#checking if record is usable for crop/weed segmentation
def is_usable_record(record):
    #reading variant info
    variant_info = record["variants"].get(VARIANT, {})

    #requiring image, bbox, and mask
    has_mask = variant_info.get("has_mask", False)
    has_bboxes = variant_info.get("has_bboxes", False)
    num_instances = variant_info.get("num_instances", 0)

    #returning usability
    return has_mask and has_bboxes and num_instances > 0


#creating split from sessions
def split_sessions(session_to_records):
    #getting session ids
    session_ids = sorted(session_to_records.keys())

    #shuffling sessions reproducibly
    random.seed(RANDOM_SEED)
    random.shuffle(session_ids)

    #counting sessions
    n_sessions = len(session_ids)

    #computing split cutoffs
    n_train = int(n_sessions * TRAIN_RATIO)
    n_val = int(n_sessions * VAL_RATIO)

    #splitting sessions
    train_sessions = session_ids[:n_train]
    val_sessions = session_ids[n_train:n_train + n_val]
    test_sessions = session_ids[n_train + n_val:]

    #returning splits
    return train_sessions, val_sessions, test_sessions


#collecting records from sessions
def collect_records(session_ids, session_to_records):
    #creating list
    records = []

    #collecting records
    for session_id in session_ids:
        records.extend(session_to_records[session_id])

    #returning records
    return records


#creating compact split records
def make_split_items(records):
    #creating items
    items = []

    #looping records
    for record in records:
        #reading image id
        image_id = record["image_id"]

        #reading variant info
        variant_info = record["variants"][VARIANT]

        #adding item
        items.append(
            {
                "image_id": image_id,
                "session_id": get_session_id(image_id),
                "image_path": record["image_path"],
                "mask_path": variant_info["mask_path"],
                "bbox_path": variant_info["bbox_path"],
                "width": record["width"],
                "height": record["height"],
                "num_instances": variant_info["num_instances"],
            }
        )

    #returning items
    return items


#building split file
def create_splits():
    #creating output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #loading manifest
    manifest = load_manifest(MANIFEST_PATH)

    #getting records
    all_records = manifest["records"]

    #filtering usable records
    usable_records = [record for record in all_records if is_usable_record(record)]

    #grouping by session
    session_to_records = defaultdict(list)

    #looping through records
    for record in usable_records:
        #getting session id
        session_id = get_session_id(record["image_id"])

        #adding record
        session_to_records[session_id].append(record)

    #splitting sessions
    train_sessions, val_sessions, test_sessions = split_sessions(session_to_records)

    #collecting split records
    train_records = collect_records(train_sessions, session_to_records)
    val_records = collect_records(val_sessions, session_to_records)
    test_records = collect_records(test_sessions, session_to_records)

    #creating split data
    split_data = {
        "project": "AgriVLA",
        "version": "v0.2",
        "task": "crop_weed_segmentation",
        "variant": VARIANT,
        "split_type": "session_level",
        "random_seed": RANDOM_SEED,
        "ratios": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO,
        },
        "summary": {
            "total_manifest_records": len(all_records),
            "usable_records": len(usable_records),
            "num_sessions": len(session_to_records),
            "train_sessions": len(train_sessions),
            "val_sessions": len(val_sessions),
            "test_sessions": len(test_sessions),
            "train_images": len(train_records),
            "val_images": len(val_records),
            "test_images": len(test_records),
        },
        "sessions": {
            "train": train_sessions,
            "val": val_sessions,
            "test": test_sessions,
        },
        "splits": {
            "train": make_split_items(train_records),
            "val": make_split_items(val_records),
            "test": make_split_items(test_records),
        },
    }

    #writing split file
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(split_data, file, indent=2)

    #printing summary
    print()
    print("session-level split created")
    print(f"usable records: {len(usable_records)}")
    print(f"sessions: {len(session_to_records)}")
    print(f"train sessions: {len(train_sessions)}")
    print(f"val sessions: {len(val_sessions)}")
    print(f"test sessions: {len(test_sessions)}")
    print(f"train images: {len(train_records)}")
    print(f"val images: {len(val_records)}")
    print(f"test images: {len(test_records)}")
    print(f"output: {OUTPUT_PATH}")


#if running directly
if __name__ == "__main__":
    #creating splits
    create_splits()