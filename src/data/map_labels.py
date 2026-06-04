#importing csv handling
import csv

#importing path handling
from pathlib import Path

#importing image processing
import cv2

#importing array handling
import numpy as np

#importing progress bar
from tqdm import tqdm


#setting dataset root
DATA_ROOT = Path("data/raw/cropandweed")

#setting source folders
SOURCE_BBOX_DIR = DATA_ROOT / "bboxes" / "CropAndWeed"
SOURCE_MASK_DIR = DATA_ROOT / "labelIds" / "CropAndWeed"

#setting target folders
BBOX_ROOT = DATA_ROOT / "bboxes"
MASK_ROOT = DATA_ROOT / "labelIds"


#mapping source label ids to crop/weed binary ids
#0 = crop, 1 = weed
CROP_OR_WEED_2 = {
    "name": "CropOrWeed2",
    "num_labels": 2,
    "mapping": {}
}

#adding crop ids
for source_id in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 94, 24, 18, 13, 26, 27, 15]:
    CROP_OR_WEED_2["mapping"][source_id] = 0

#adding weed ids
for source_id in [
    31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86,
    32, 29, 33, 37, 49, 30, 44, 66, 87, 89, 91,
    61, 79, 34, 41, 52, 35, 36, 78, 38, 39, 71,
    72, 88, 42, 45, 70, 47, 51, 54, 58, 60, 80,
    83, 96, 22, 63, 85, 56, 57, 64, 77, 50, 59,
    67, 76
]:
    CROP_OR_WEED_2["mapping"][source_id] = 1


#mapping source label ids to major crop classes + weed
#0 maize, 1 sugar beet, 2 soy, 3 sunflower, 4 potato, 5 pea, 6 bean, 7 pumpkin, 8 weed
CROPS_OR_WEED_9 = {
    "name": "CropsOrWeed9",
    "num_labels": 9,
    "mapping": {}
}

#adding crop mappings
for source_id in [1, 2, 3, 4, 5, 6]:
    CROPS_OR_WEED_9["mapping"][source_id] = 0

for source_id in [7, 8, 9, 10, 11, 12]:
    CROPS_OR_WEED_9["mapping"][source_id] = 1

CROPS_OR_WEED_9["mapping"][94] = 2
CROPS_OR_WEED_9["mapping"][24] = 3
CROPS_OR_WEED_9["mapping"][18] = 4
CROPS_OR_WEED_9["mapping"][13] = 5

for source_id in [26, 27]:
    CROPS_OR_WEED_9["mapping"][source_id] = 6

CROPS_OR_WEED_9["mapping"][15] = 7

#adding weed mappings
for source_id in [
    31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86,
    32, 29, 33, 37, 49, 30, 44, 66, 87, 89, 91,
    61, 79, 34, 41, 52, 35, 36, 78, 38, 39, 71,
    72, 88, 42, 45, 70, 47, 51, 54, 58, 60, 80,
    83, 96, 22, 63, 85, 56, 57, 64, 77, 50, 59,
    67, 76
]:
    CROPS_OR_WEED_9["mapping"][source_id] = 8


#setting variants to create
TARGET_VARIANTS = [
    CROP_OR_WEED_2,
    CROPS_OR_WEED_9,
]


#reading source bbox rows
def read_bbox_rows(csv_path: Path):
    #creating rows list
    rows = []

    #opening csv
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        #reading csv rows without header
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

        #looping through rows
        for row in reader:
            #skipping invalid rows
            if row["left"] is None:
                continue

            #adding row
            rows.append(row)

    #returning rows
    return rows


#writing bbox rows
def write_bbox_rows(csv_path: Path, rows):
    #creating parent folder
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    #opening csv
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        #creating writer
        writer = csv.DictWriter(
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

        #writing rows
        for row in rows:
            writer.writerow(row)


#mapping bbox files
def map_bboxes(variant):
    #reading variant name
    variant_name = variant["name"]

    #reading label mapping
    mapping = variant["mapping"]

    #setting output folders
    target_bbox_dir = BBOX_ROOT / variant_name
    target_eval_dir = BBOX_ROOT / f"{variant_name}Eval"

    #creating output folders
    target_bbox_dir.mkdir(parents=True, exist_ok=True)
    target_eval_dir.mkdir(parents=True, exist_ok=True)

    #collecting source csvs
    source_csvs = sorted(SOURCE_BBOX_DIR.glob("*.csv"))

    #looping through csvs
    for csv_path in tqdm(source_csvs, desc=f"mapping bboxes to {variant_name}"):
        #reading rows
        rows = read_bbox_rows(csv_path)

        #creating normal and eval rows
        mapped_rows = []
        eval_rows = []

        #mapping rows
        for row in rows:
            #reading source label
            source_label = int(float(row["label_id"]))

            #copying row
            mapped_row = dict(row)

            #checking if source label maps
            if source_label in mapping:
                #setting mapped label id
                mapped_row["label_id"] = mapping[source_label]

                #adding to normal and eval rows
                mapped_rows.append(mapped_row)
                eval_rows.append(mapped_row)

            else:
                #setting fallback vegetation/ignored label
                mapped_row["label_id"] = 255

                #adding only to eval rows
                eval_rows.append(mapped_row)

        #writing normal mapped bboxes only if non-empty
        if mapped_rows:
            write_bbox_rows(target_bbox_dir / csv_path.name, mapped_rows)

        #always writing eval bboxes
        write_bbox_rows(target_eval_dir / csv_path.name, eval_rows)


#mapping semantic mask files
def map_masks(variant):
    #reading variant name
    variant_name = variant["name"]

    #reading label mapping
    mapping = variant["mapping"]

    #reading background id
    background_id = variant["num_labels"]

    #setting output folder
    target_mask_dir = MASK_ROOT / variant_name
    target_mask_dir.mkdir(parents=True, exist_ok=True)

    #collecting source masks
    source_masks = sorted(SOURCE_MASK_DIR.glob("*.png"))

    #looping through source masks
    for mask_path in tqdm(source_masks, desc=f"mapping masks to {variant_name}"):
        #reading source mask
        source_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        #skipping unreadable masks
        if source_mask is None:
            continue

        #creating output mask with background id
        output_mask = np.full_like(source_mask, fill_value=background_id, dtype=np.uint8)

        #tracking whether mapped labels exist
        include = False

        #mapping each source id
        for source_id in np.unique(source_mask):
            #converting source id
            source_id = int(source_id)

            #checking mapping exists
            if source_id in mapping:
                #setting mapped pixels
                output_mask[source_mask == source_id] = mapping[source_id]

                #marking image included
                include = True

        #saving only masks containing mapped classes
        if include:
            cv2.imwrite(str(target_mask_dir / mask_path.name), output_mask)


#main function
def main():
    #checking source folders exist
    if not SOURCE_BBOX_DIR.exists():
        raise FileNotFoundError(f"missing source bbox folder: {SOURCE_BBOX_DIR}")

    if not SOURCE_MASK_DIR.exists():
        raise FileNotFoundError(f"missing source mask folder: {SOURCE_MASK_DIR}")

    #mapping each target variant
    for variant in TARGET_VARIANTS:
        #printing current variant
        print()
        print(f"creating mapped variant: {variant['name']}")

        #mapping bboxes
        map_bboxes(variant)

        #mapping masks
        map_masks(variant)

    #printing done
    print()
    print("mapping complete")


#if running as main
if __name__ == "__main__":
    #running main
    main()