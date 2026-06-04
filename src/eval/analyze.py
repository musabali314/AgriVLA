#importing json handling
import json

#importing csv writing
import csv

#importing path handling
from pathlib import Path

#importing cv2
import cv2

#importing numpy
import numpy as np

#importing progress bar
from tqdm import tqdm


#setting paths
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
PRED_DIR = Path("data/processed/agrivla/predictions/segformer_b0_cropweed_v0_2")
REPORT_DIR = Path("data/processed/agrivla/reports")
OUTPUT_CSV = REPORT_DIR / "cropweed_data_prediction_diagnostics.csv"
OUTPUT_JSON = REPORT_DIR / "cropweed_data_prediction_diagnostics_summary.json"


#setting ids
CROP_ID = 0
WEED_ID = 1
BACKGROUND_ID = 2


#setting thresholds to audit
COMPONENT_THRESHOLDS = [5, 10, 25, 50, 100, 200]


#loading json
def load_json(path: Path):
    #opening file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


#normalizing mask values
def normalize_mask(mask):
    #copying mask
    clean = mask.copy()

    #mapping all unknown ids to background
    clean[clean > 2] = BACKGROUND_ID

    #returning clean mask
    return clean


#extracting session id
def get_session_id(image_id):
    #splitting image id
    parts = image_id.split("-")

    #returning session id
    if len(parts) >= 3:
        return f"{parts[0]}-{parts[1]}"

    #fallback
    return image_id


#computing class pixel stats
def class_pixel_stats(mask):
    #counting total pixels
    total = int(mask.size)

    #counting crop pixels
    crop = int((mask == CROP_ID).sum())

    #counting weed pixels
    weed = int((mask == WEED_ID).sum())

    #counting background pixels
    background = int((mask == BACKGROUND_ID).sum())

    #returning stats
    return {
        "crop_pixels": crop,
        "weed_pixels": weed,
        "background_pixels": background,
        "crop_percent": crop / total * 100.0,
        "weed_percent": weed / total * 100.0,
        "background_percent": background / total * 100.0,
    }


#computing connected component areas
def component_areas(mask, class_id):
    #creating binary mask
    binary = (mask == class_id).astype(np.uint8)

    #running components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    #collecting areas
    areas = []

    #looping components except background
    for idx in range(1, num_labels):
        #adding area
        areas.append(int(stats[idx, cv2.CC_STAT_AREA]))

    #returning areas
    return areas


#computing iou for one class
def class_iou(pred, gt, class_id):
    #creating masks
    pred_mask = pred == class_id
    gt_mask = gt == class_id

    #computing intersection
    intersection = np.logical_and(pred_mask, gt_mask).sum()

    #computing union
    union = np.logical_or(pred_mask, gt_mask).sum()

    #returning iou
    return float(intersection / union) if union > 0 else None


#computing recall for one class
def class_recall(pred, gt, class_id):
    #creating masks
    pred_mask = pred == class_id
    gt_mask = gt == class_id

    #computing intersection
    intersection = np.logical_and(pred_mask, gt_mask).sum()

    #computing gt pixels
    gt_pixels = gt_mask.sum()

    #returning recall
    return float(intersection / gt_pixels) if gt_pixels > 0 else None


#computing precision for one class
def class_precision(pred, gt, class_id):
    #creating masks
    pred_mask = pred == class_id
    gt_mask = gt == class_id

    #computing intersection
    intersection = np.logical_and(pred_mask, gt_mask).sum()

    #computing predicted pixels
    pred_pixels = pred_mask.sum()

    #returning precision
    return float(intersection / pred_pixels) if pred_pixels > 0 else None


#summarizing list safely
def summarize_values(values):
    #handling empty list
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }

    #converting to numpy
    arr = np.array(values, dtype=np.float64)

    #returning summary
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


#analyzing one split
def analyze_split(split_name, items):
    #creating records
    rows = []

    #creating aggregate lists
    aggregate = {
        "weed_percent": [],
        "crop_percent": [],
        "background_percent": [],
        "gt_weed_component_areas": [],
        "gt_crop_component_areas": [],
        "pred_weed_component_areas": [],
        "pred_crop_component_areas": [],
        "weed_iou": [],
        "crop_iou": [],
        "weed_recall": [],
        "weed_precision": [],
        "crop_recall": [],
        "crop_precision": [],
    }

    #looping items
    for item in tqdm(items, desc=f"analyzing {split_name}"):
        #reading image id
        image_id = item["image_id"]

        #reading gt mask path
        gt_mask_path = Path(item["mask_path"])

        #reading pred mask path
        pred_mask_path = PRED_DIR / split_name / "masks" / f"{image_id}.png"

        #skipping if missing prediction
        if not pred_mask_path.exists():
            continue

        #loading masks
        gt = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_mask_path), cv2.IMREAD_GRAYSCALE)

        #skipping unreadable masks
        if gt is None or pred is None:
            continue

        #normalizing masks
        gt = normalize_mask(gt)
        pred = normalize_mask(pred)

        #resizing gt if needed
        if gt.shape[:2] != pred.shape[:2]:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)

        #computing pixel stats
        gt_stats = class_pixel_stats(gt)
        pred_stats = class_pixel_stats(pred)

        #computing components
        gt_weed_areas = component_areas(gt, WEED_ID)
        gt_crop_areas = component_areas(gt, CROP_ID)
        pred_weed_areas = component_areas(pred, WEED_ID)
        pred_crop_areas = component_areas(pred, CROP_ID)

        #computing metrics
        weed_iou = class_iou(pred, gt, WEED_ID)
        crop_iou = class_iou(pred, gt, CROP_ID)
        weed_recall = class_recall(pred, gt, WEED_ID)
        weed_precision = class_precision(pred, gt, WEED_ID)
        crop_recall = class_recall(pred, gt, CROP_ID)
        crop_precision = class_precision(pred, gt, CROP_ID)

        #counting gt weed components below thresholds
        threshold_counts = {}
        for threshold in COMPONENT_THRESHOLDS:
            threshold_counts[f"gt_weed_components_below_{threshold}px"] = sum(
                1 for area in gt_weed_areas if area < threshold
            )

        #creating row
        row = {
            "split": split_name,
            "image_id": image_id,
            "session_id": get_session_id(image_id),

            "gt_crop_percent": gt_stats["crop_percent"],
            "gt_weed_percent": gt_stats["weed_percent"],
            "gt_background_percent": gt_stats["background_percent"],

            "pred_crop_percent": pred_stats["crop_percent"],
            "pred_weed_percent": pred_stats["weed_percent"],
            "pred_background_percent": pred_stats["background_percent"],

            "gt_crop_components": len(gt_crop_areas),
            "gt_weed_components": len(gt_weed_areas),
            "pred_crop_components": len(pred_crop_areas),
            "pred_weed_components": len(pred_weed_areas),

            "gt_weed_area_median": summarize_values(gt_weed_areas)["median"],
            "pred_weed_area_median": summarize_values(pred_weed_areas)["median"],

            "weed_iou": weed_iou,
            "crop_iou": crop_iou,
            "weed_recall": weed_recall,
            "weed_precision": weed_precision,
            "crop_recall": crop_recall,
            "crop_precision": crop_precision,
            **threshold_counts,
        }

        #adding row
        rows.append(row)

        #updating aggregates
        aggregate["weed_percent"].append(gt_stats["weed_percent"])
        aggregate["crop_percent"].append(gt_stats["crop_percent"])
        aggregate["background_percent"].append(gt_stats["background_percent"])
        aggregate["gt_weed_component_areas"].extend(gt_weed_areas)
        aggregate["gt_crop_component_areas"].extend(gt_crop_areas)
        aggregate["pred_weed_component_areas"].extend(pred_weed_areas)
        aggregate["pred_crop_component_areas"].extend(pred_crop_areas)

        for key, value in [
            ("weed_iou", weed_iou),
            ("crop_iou", crop_iou),
            ("weed_recall", weed_recall),
            ("weed_precision", weed_precision),
            ("crop_recall", crop_recall),
            ("crop_precision", crop_precision),
        ]:
            if value is not None:
                aggregate[key].append(value)

    #creating split summary
    summary = {
        "num_images_analyzed": len(rows),
        "gt_weed_percent": summarize_values(aggregate["weed_percent"]),
        "gt_crop_percent": summarize_values(aggregate["crop_percent"]),
        "gt_background_percent": summarize_values(aggregate["background_percent"]),
        "gt_weed_component_area_px": summarize_values(aggregate["gt_weed_component_areas"]),
        "gt_crop_component_area_px": summarize_values(aggregate["gt_crop_component_areas"]),
        "pred_weed_component_area_px": summarize_values(aggregate["pred_weed_component_areas"]),
        "pred_crop_component_area_px": summarize_values(aggregate["pred_crop_component_areas"]),
        "weed_iou": summarize_values(aggregate["weed_iou"]),
        "crop_iou": summarize_values(aggregate["crop_iou"]),
        "weed_recall": summarize_values(aggregate["weed_recall"]),
        "weed_precision": summarize_values(aggregate["weed_precision"]),
        "crop_recall": summarize_values(aggregate["crop_recall"]),
        "crop_precision": summarize_values(aggregate["crop_precision"]),
    }

    #returning rows and summary
    return rows, summary


#main function
def main():
    #creating report dir
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    #loading split
    split_data = load_json(SPLIT_PATH)

    #creating all rows
    all_rows = []

    #creating summaries
    summaries = {}

    #analyzing val and test
    for split_name in ["val", "test"]:
        #analyzing split
        rows, summary = analyze_split(split_name, split_data["splits"][split_name])

        #adding rows
        all_rows.extend(rows)

        #storing summary
        summaries[split_name] = summary

    #writing csv
    if all_rows:
        #getting fieldnames
        fieldnames = list(all_rows[0].keys())

        #opening csv
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
            #creating writer
            writer = csv.DictWriter(file, fieldnames=fieldnames)

            #writing header
            writer.writeheader()

            #writing rows
            writer.writerows(all_rows)

    #writing json
    report = {
        "project": "AgriVLA",
        "version": "diagnostics_v0_2",
        "purpose": "analyze class imbalance, component sizes, and prediction failure modes before retraining",
        "component_thresholds_px": COMPONENT_THRESHOLDS,
        "summaries": summaries,
        "csv_path": str(OUTPUT_CSV).replace("\\", "/"),
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    #printing result
    print()
    print("diagnostics complete")
    print(f"csv: {OUTPUT_CSV}")
    print(f"summary: {OUTPUT_JSON}")

    #printing compact summary
    for split_name, summary in summaries.items():
        print()
        print(split_name)
        print(f"  images analyzed: {summary['num_images_analyzed']}")
        print(f"  gt weed percent median: {summary['gt_weed_percent']['median']}")
        print(f"  gt crop percent median: {summary['gt_crop_percent']['median']}")
        print(f"  gt background percent median: {summary['gt_background_percent']['median']}")
        print(f"  gt weed component area median: {summary['gt_weed_component_area_px']['median']}")
        print(f"  pred weed component area median: {summary['pred_weed_component_area_px']['median']}")
        print(f"  weed recall mean: {summary['weed_recall']['mean']}")
        print(f"  weed precision mean: {summary['weed_precision']['mean']}")


#if running directly
if __name__ == "__main__":
    #running main
    main()