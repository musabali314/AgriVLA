#importing csv reading
import csv

#importing json handling
import json

#importing math tools
import math

#importing path handling
from pathlib import Path

#importing progress bar
from tqdm import tqdm


#setting paths
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
PRED_ACTION_DIR = Path("data/processed/agrivla/action_maps/pred_segformer_b0_v0_2")
REPORT_DIR = Path("data/processed/agrivla/reports")


#setting crop/weed ids
CROP_LABEL_ID = 0
WEED_LABEL_ID = 1


#setting action parameters
MATCH_DISTANCE_PX = 50
CROP_PROTECTION_RADIUS_PX = 80
HIGH_RISK_MARGIN_PX = 80
MEDIUM_RISK_MARGIN_PX = 140
MIN_WEED_AREA_PX = 25


#loading json
def load_json(path: Path):
    #opening json file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


#reading bbox rows
def read_bbox_rows(csv_path: Path):
    #creating rows
    rows = []

    #returning empty if missing
    if not csv_path.exists():
        return rows

    #opening csv
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        #reading rows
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

        #looping rows
        for row in reader:
            #skipping bad rows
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


#computing bbox area
def bbox_area(row):
    #computing width
    width = max(0, row["right"] - row["left"])

    #computing height
    height = max(0, row["bottom"] - row["top"])

    #returning area
    return width * height


#computing euclidean distance
def distance(a, b):
    #computing dx
    dx = float(a[0] - b[0])

    #computing dy
    dy = float(a[1] - b[1])

    #returning distance
    return math.sqrt(dx * dx + dy * dy)


#finding nearest crop stem
def nearest_crop_distance(point, crop_points):
    #returning none if no crops
    if not crop_points:
        return None, None

    #creating distances
    distances = [
        (idx, distance(point, crop_point))
        for idx, crop_point in enumerate(crop_points)
    ]

    #returning nearest crop
    return min(distances, key=lambda item: item[1])


#classifying risk
def classify_risk(distance_px):
    #handling no crop
    if distance_px is None:
        return "low"

    #checking high risk
    if distance_px < HIGH_RISK_MARGIN_PX:
        return "high"

    #checking medium risk
    if distance_px < MEDIUM_RISK_MARGIN_PX:
        return "medium"

    #returning low risk
    return "low"


#checking action safety
def is_safe(distance_px):
    #handling no crop
    if distance_px is None:
        return True

    #checking protection radius
    return distance_px >= CROP_PROTECTION_RADIUS_PX


#building gt actions from bbox file
def build_gt_actions_from_bboxes(bbox_path: Path):
    #reading rows
    rows = read_bbox_rows(bbox_path)

    #splitting crop and weed rows
    crop_rows = [row for row in rows if row["label_id"] == CROP_LABEL_ID]
    weed_rows = [row for row in rows if row["label_id"] == WEED_LABEL_ID]

    #creating crop points
    crop_points = [
        [row["stem_x"], row["stem_y"]]
        for row in crop_rows
    ]

    #creating actions
    actions = []

    #looping weeds
    for row in weed_rows:
        #skipping tiny weeds
        if bbox_area(row) < MIN_WEED_AREA_PX:
            continue

        #setting action point
        action_point = [row["stem_x"], row["stem_y"]]

        #finding nearest crop
        nearest_crop_idx, nearest_dist = nearest_crop_distance(action_point, crop_points)

        #classifying risk
        risk = classify_risk(nearest_dist)

        #checking safe
        safe = is_safe(nearest_dist)

        #setting action type
        if not safe:
            action_type = "blocked"
        elif risk == "medium":
            action_type = "caution"
        else:
            action_type = "safe"

        #adding action
        actions.append(
            {
                "type": action_type,
                "point": action_point,
                "risk": risk,
                "nearest_crop_index": nearest_crop_idx,
                "nearest_crop_distance_px": float(nearest_dist) if nearest_dist is not None else None,
            }
        )

    #returning gt actions
    return actions


#collecting predicted action points
def collect_pred_actions(plan):
    #creating actions
    actions = []

    #adding safe actions
    for action in plan.get("safe_actions", []):
        actions.append(
            {
                "type": "safe",
                "point": action["action_point_xy"],
                "risk": action.get("risk", "low"),
            }
        )

    #adding caution actions
    for action in plan.get("caution_actions", []):
        actions.append(
            {
                "type": "caution",
                "point": action["action_point_xy"],
                "risk": action.get("risk", "medium"),
            }
        )

    #adding blocked actions
    for action in plan.get("blocked_actions", []):
        actions.append(
            {
                "type": "blocked",
                "point": action["action_point_xy"],
                "risk": action.get("risk", "high"),
            }
        )

    #returning actions
    return actions


#matching predicted actions to gt actions
def match_actions(pred_actions, gt_actions):
    #creating matched gt set
    matched_gt = set()

    #creating matches
    matches = []

    #creating false positives
    false_positives = []

    #looping predicted actions
    for pred_idx, pred in enumerate(pred_actions):
        #tracking best match
        best_gt_idx = None
        best_dist = None

        #looping gt actions
        for gt_idx, gt in enumerate(gt_actions):
            #skipping matched gt
            if gt_idx in matched_gt:
                continue

            #computing distance
            d = distance(pred["point"], gt["point"])

            #updating best
            if best_dist is None or d < best_dist:
                best_dist = d
                best_gt_idx = gt_idx

        #checking match threshold
        if best_gt_idx is not None and best_dist <= MATCH_DISTANCE_PX:
            #marking matched gt
            matched_gt.add(best_gt_idx)

            #reading gt
            gt = gt_actions[best_gt_idx]

            #adding match
            matches.append(
                {
                    "pred_index": pred_idx,
                    "gt_index": best_gt_idx,
                    "distance_px": float(best_dist),
                    "pred_type": pred["type"],
                    "gt_type": gt["type"],
                    "type_match": pred["type"] == gt["type"],
                }
            )
        else:
            #adding false positive
            false_positives.append(
                {
                    "pred_index": pred_idx,
                    "pred_type": pred["type"],
                    "point": pred["point"],
                    "nearest_distance_px": float(best_dist) if best_dist is not None else None,
                }
            )

    #creating false negatives
    false_negatives = []

    #looping gt actions
    for gt_idx, gt in enumerate(gt_actions):
        #checking unmatched gt
        if gt_idx not in matched_gt:
            false_negatives.append(
                {
                    "gt_index": gt_idx,
                    "gt_type": gt["type"],
                    "point": gt["point"],
                }
            )

    #returning match results
    return matches, false_positives, false_negatives


#evaluating one split
def evaluate_split(split_name, split_items):
    #setting predicted split dir
    pred_split_dir = PRED_ACTION_DIR / split_name

    #creating totals
    totals = {
        "split": split_name,
        "num_split_items": len(split_items),
        "num_pred_files": 0,
        "num_evaluated": 0,
        "gt_actions": 0,
        "pred_actions": 0,
        "matched_actions": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "type_matches": 0,
        "safe_matches": 0,
        "caution_matches": 0,
        "blocked_matches": 0,
        "distance_sum_px": 0.0,
    }

    #creating records
    records = []

    #looping split items
    for item in tqdm(split_items, desc=f"evaluating {split_name}"):
        #reading image id
        image_id = item["image_id"]

        #setting pred path
        pred_path = pred_split_dir / f"{image_id}.json"

        #skipping missing prediction
        if not pred_path.exists():
            continue

        #reading bbox path
        bbox_path = Path(item["bbox_path"])

        #skipping missing bbox
        if not bbox_path.exists():
            continue

        #loading predicted plan
        pred_plan = load_json(pred_path)

        #collecting actions
        pred_actions = collect_pred_actions(pred_plan)
        gt_actions = build_gt_actions_from_bboxes(bbox_path)

        #matching actions
        matches, fps, fns = match_actions(pred_actions, gt_actions)

        #counting type matches
        type_matches = sum(1 for match in matches if match["type_match"])

        #counting matched gt types
        safe_matches = sum(1 for match in matches if match["gt_type"] == "safe")
        caution_matches = sum(1 for match in matches if match["gt_type"] == "caution")
        blocked_matches = sum(1 for match in matches if match["gt_type"] == "blocked")

        #updating totals
        totals["num_pred_files"] += 1
        totals["num_evaluated"] += 1
        totals["gt_actions"] += len(gt_actions)
        totals["pred_actions"] += len(pred_actions)
        totals["matched_actions"] += len(matches)
        totals["false_positives"] += len(fps)
        totals["false_negatives"] += len(fns)
        totals["type_matches"] += type_matches
        totals["safe_matches"] += safe_matches
        totals["caution_matches"] += caution_matches
        totals["blocked_matches"] += blocked_matches
        totals["distance_sum_px"] += sum(match["distance_px"] for match in matches)

        #adding record
        records.append(
            {
                "image_id": image_id,
                "gt_actions": len(gt_actions),
                "pred_actions": len(pred_actions),
                "matched_actions": len(matches),
                "false_positives": len(fps),
                "false_negatives": len(fns),
                "type_matches": type_matches,
                "matches": matches,
            }
        )

    #computing derived metrics
    precision = totals["matched_actions"] / totals["pred_actions"] if totals["pred_actions"] > 0 else 0.0
    recall = totals["matched_actions"] / totals["gt_actions"] if totals["gt_actions"] > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    type_accuracy = totals["type_matches"] / totals["matched_actions"] if totals["matched_actions"] > 0 else 0.0
    mean_distance = totals["distance_sum_px"] / totals["matched_actions"] if totals["matched_actions"] > 0 else None

    #creating summary
    summary = {
        **totals,
        "match_distance_px": MATCH_DISTANCE_PX,
        "crop_protection_radius_px": CROP_PROTECTION_RADIUS_PX,
        "high_risk_margin_px": HIGH_RISK_MARGIN_PX,
        "medium_risk_margin_px": MEDIUM_RISK_MARGIN_PX,
        "min_weed_area_px": MIN_WEED_AREA_PX,
        "action_precision": precision,
        "action_recall": recall,
        "action_f1": f1,
        "action_type_accuracy": type_accuracy,
        "mean_matched_distance_px": mean_distance,
    }

    #returning eval
    return {
        "summary": summary,
        "records": records,
    }


#main function
def main():
    #creating report dir
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    #loading split file
    split_data = load_json(SPLIT_PATH)

    #creating results
    results = {
        "project": "AgriVLA",
        "task": "predicted_action_map_evaluation",
        "gt_source": "CropOrWeed2 bbox stem points from split file",
        "pred_action_dir": str(PRED_ACTION_DIR).replace("\\", "/"),
        "match_distance_px": MATCH_DISTANCE_PX,
        "splits": {},
    }

    #evaluating val and test
    for split_name in ["val", "test"]:
        #evaluating split
        split_result = evaluate_split(split_name, split_data["splits"][split_name])

        #storing split result
        results["splits"][split_name] = split_result

    #writing report
    report_path = REPORT_DIR / "action_eval.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    #printing summary
    print()
    print("predicted action map evaluation complete")
    print(f"report: {report_path}")

    #printing split summaries
    for split_name in ["val", "test"]:
        #reading summary
        summary = results["splits"][split_name]["summary"]

        #printing summary
        print()
        print(split_name)
        print(f"  evaluated images: {summary['num_evaluated']}")
        print(f"  gt actions: {summary['gt_actions']}")
        print(f"  pred actions: {summary['pred_actions']}")
        print(f"  matched actions: {summary['matched_actions']}")
        print(f"  false positives: {summary['false_positives']}")
        print(f"  false negatives: {summary['false_negatives']}")
        print(f"  precision: {summary['action_precision']:.4f}")
        print(f"  recall: {summary['action_recall']:.4f}")
        print(f"  f1: {summary['action_f1']:.4f}")
        print(f"  type accuracy: {summary['action_type_accuracy']:.4f}")
        print(f"  mean distance px: {summary['mean_matched_distance_px']}")


#if running as script
if __name__ == "__main__":
    #running main
    main()