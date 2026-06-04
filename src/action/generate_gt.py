#importing argument parsing
import argparse

#importing csv reading
import csv

#importing json writing
import json

#importing math utilities
import math

#importing file copying
import shutil

#importing path handling
from pathlib import Path

#importing image processing
import cv2

#importing progress bar
from tqdm import tqdm


#setting project paths
MANIFEST_PATH = Path("data/processed/agrivla/manifests/agrivla_manifest.json")
BASE_OUTPUT_DIR = Path("data/processed/agrivla/action_maps")
BASE_VIS_DIR = Path("data/processed/agrivla/visualizations")
REPORTS_DIR = Path("data/processed/agrivla/reports")


#setting dataset variant
VARIANT = "CropOrWeed2"


#setting label ids for CropOrWeed2
CROP_LABEL_ID = 0
WEED_LABEL_ID = 1


#setting output colors in BGR
COLOR_CROP_ZONE = (0, 180, 0)
COLOR_WEED_SAFE = (0, 255, 255)
COLOR_WEED_MEDIUM = (0, 165, 255)
COLOR_WEED_BLOCKED = (0, 0, 255)
COLOR_TOOL_RADIUS = (255, 180, 0)
COLOR_TEXT_BG = (0, 0, 0)
COLOR_TEXT = (255, 255, 255)


#loading manifest json
def load_manifest(path: Path):
    #opening manifest file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


#reading bbox rows
def read_bbox_rows(csv_path: Path):
    #creating row list
    rows = []

    #returning empty if missing
    if not csv_path.exists():
        return rows

    #opening csv file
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

        #looping through rows
        for row in reader:
            #skipping invalid row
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

    #returning parsed rows
    return rows


#computing euclidean distance between two points
def point_distance(point_a, point_b):
    #computing dx
    dx = float(point_a[0] - point_b[0])

    #computing dy
    dy = float(point_a[1] - point_b[1])

    #returning distance
    return math.sqrt(dx * dx + dy * dy)


#computing bbox area
def bbox_area(row):
    #computing width
    width = max(0, row["right"] - row["left"])

    #computing height
    height = max(0, row["bottom"] - row["top"])

    #returning area
    return width * height


#finding nearest crop stem to a weed point
def nearest_crop_distance(weed_point, crop_points):
    #returning none if no crops
    if not crop_points:
        return None, None

    #creating distance list
    distances = [
        (idx, point_distance(weed_point, crop_point))
        for idx, crop_point in enumerate(crop_points)
    ]

    #finding minimum distance
    nearest_idx, nearest_distance = min(distances, key=lambda item: item[1])

    #returning nearest crop index and distance
    return nearest_idx, nearest_distance


#classifying risk based on nearest crop distance
def classify_risk(nearest_crop_distance_px, high_risk_margin_px, medium_risk_margin_px):
    #handling no crop case
    if nearest_crop_distance_px is None:
        return "low"

    #checking high risk
    if nearest_crop_distance_px < high_risk_margin_px:
        return "high"

    #checking medium risk
    if nearest_crop_distance_px < medium_risk_margin_px:
        return "medium"

    #returning low risk
    return "low"


#checking if action is safe
def is_safe_action(nearest_crop_distance_px, crop_protection_radius_px):
    #allowing if no crop exists
    if nearest_crop_distance_px is None:
        return True

    #checking crop protection radius
    return nearest_crop_distance_px >= crop_protection_radius_px


#creating action plan for one image
def build_action_plan(record, args):
    #reading image id
    image_id = record["image_id"]

    #reading image path
    image_path = Path(record["image_path"])

    #reading variant info
    variant_info = record["variants"][VARIANT]

    #reading bbox path
    bbox_path = Path(variant_info["bbox_path"]) if variant_info["bbox_path"] else None

    #returning none if no bbox path
    if bbox_path is None or not bbox_path.exists():
        return None

    #reading bbox rows
    rows = read_bbox_rows(bbox_path)

    #splitting crop and weed rows
    crop_rows = [row for row in rows if row["label_id"] == CROP_LABEL_ID]
    weed_rows = [row for row in rows if row["label_id"] == WEED_LABEL_ID]

    #creating crop stem points
    crop_points = [[row["stem_x"], row["stem_y"]] for row in crop_rows]

    #creating crop protection zones
    crop_protection_zones = []

    #looping through crops
    for crop_idx, row in enumerate(crop_rows):
        #adding crop zone
        crop_protection_zones.append(
            {
                "crop_index": crop_idx,
                "stem_xy": [row["stem_x"], row["stem_y"]],
                "bbox_xyxy": [row["left"], row["top"], row["right"], row["bottom"]],
                "protection_radius_px": args.crop_protection_radius_px,
            }
        )

    #creating action lists
    safe_actions = []
    caution_actions = []
    blocked_actions = []

    #looping through weeds
    for weed_idx, row in enumerate(weed_rows):
        #computing weed area
        area = bbox_area(row)

        #skipping tiny weeds
        if area < args.min_weed_area_px:
            continue

        #setting action point as stem point
        action_point = [row["stem_x"], row["stem_y"]]

        #finding nearest crop
        nearest_crop_idx, nearest_dist = nearest_crop_distance(action_point, crop_points)

        #classifying risk
        risk = classify_risk(
            nearest_crop_distance_px=nearest_dist,
            high_risk_margin_px=args.high_risk_margin_px,
            medium_risk_margin_px=args.medium_risk_margin_px,
        )

        #checking safety
        safe = is_safe_action(
            nearest_crop_distance_px=nearest_dist,
            crop_protection_radius_px=args.crop_protection_radius_px,
        )

        #creating action record
        action = {
            "weed_index": weed_idx,
            "action_type": "cut_or_spot_spray",
            "target_type": "weed",
            "action_point_xy": action_point,
            "weed_bbox_xyxy": [row["left"], row["top"], row["right"], row["bottom"]],
            "weed_bbox_area_px": area,
            "tool_radius_px": args.tool_radius_px,
            "nearest_crop_index": nearest_crop_idx,
            "nearest_crop_distance_px": float(nearest_dist) if nearest_dist is not None else None,
            "crop_protection_radius_px": args.crop_protection_radius_px,
            "risk": risk,
            "safe": safe,
        }

        #sorting action into buckets
        if not safe:
            action["reason"] = "weed action point is inside crop protection radius"
            blocked_actions.append(action)
        elif risk == "medium":
            action["reason"] = "weed is outside protection zone but close enough to require caution"
            caution_actions.append(action)
        else:
            action["reason"] = "weed action point is safely outside crop protection radius"
            safe_actions.append(action)

    #creating action plan
    action_plan = {
        "project": "AgriVLA",
        "version": "v0.1.1",
        "task": "crop_safe_precision_weeding",
        "instruction": "remove weeds while protecting crop plants",
        "image_id": image_id,
        "image_path": str(image_path).replace("\\", "/"),
        "dataset_variant": VARIANT,
        "num_crop_instances": len(crop_rows),
        "num_weed_instances": len(weed_rows),
        "num_safe_actions": len(safe_actions),
        "num_caution_actions": len(caution_actions),
        "num_blocked_actions": len(blocked_actions),
        "tool_radius_px": args.tool_radius_px,
        "crop_protection_radius_px": args.crop_protection_radius_px,
        "high_risk_margin_px": args.high_risk_margin_px,
        "medium_risk_margin_px": args.medium_risk_margin_px,
        "min_weed_area_px": args.min_weed_area_px,
        "crop_protection_zones": crop_protection_zones,
        "safe_actions": safe_actions,
        "caution_actions": caution_actions,
        "blocked_actions": blocked_actions,
    }

    #returning action plan
    return action_plan


#drawing text with background
def draw_label(image, text, origin, color=COLOR_TEXT):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #setting font scale
    font_scale = 0.45

    #setting thickness
    thickness = 1

    #getting text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    #reading origin
    x, y = origin

    #drawing background
    cv2.rectangle(
        image,
        (x, y - text_height - baseline - 4),
        (x + text_width + 4, y + baseline + 4),
        COLOR_TEXT_BG,
        -1,
    )

    #drawing text
    cv2.putText(
        image,
        text,
        (x + 2, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


#drawing action map visualization
def draw_action_visualization(action_plan):
    #reading image path
    image_path = Path(action_plan["image_path"])

    #loading image
    image = cv2.imread(str(image_path))

    #returning none if unreadable
    if image is None:
        return None

    #drawing crop protection zones
    for zone in action_plan["crop_protection_zones"]:
        #reading center
        center = tuple(map(int, zone["stem_xy"]))

        #drawing crop protection circle
        cv2.circle(image, center, zone["protection_radius_px"], COLOR_CROP_ZONE, 2)

        #drawing crop stem point
        cv2.circle(image, center, 5, COLOR_CROP_ZONE, -1)

    #drawing safe actions
    for action in action_plan["safe_actions"]:
        #reading point
        point = tuple(map(int, action["action_point_xy"]))

        #drawing tool radius
        cv2.circle(image, point, action["tool_radius_px"], COLOR_TOOL_RADIUS, 2)

        #drawing action point
        cv2.circle(image, point, 6, COLOR_WEED_SAFE, -1)

    #drawing caution actions
    for action in action_plan["caution_actions"]:
        #reading point
        point = tuple(map(int, action["action_point_xy"]))

        #drawing tool radius
        cv2.circle(image, point, action["tool_radius_px"], COLOR_WEED_MEDIUM, 2)

        #drawing action point
        cv2.circle(image, point, 6, COLOR_WEED_MEDIUM, -1)

    #drawing blocked actions
    for action in action_plan["blocked_actions"]:
        #reading point
        point = tuple(map(int, action["action_point_xy"]))

        #drawing blocked circle
        cv2.circle(image, point, action["tool_radius_px"], COLOR_WEED_BLOCKED, 2)

        #drawing cross
        cv2.line(image, (point[0] - 8, point[1] - 8), (point[0] + 8, point[1] + 8), COLOR_WEED_BLOCKED, 2)
        cv2.line(image, (point[0] - 8, point[1] + 8), (point[0] + 8, point[1] - 8), COLOR_WEED_BLOCKED, 2)

    #drawing summary label
    summary = (
        f"AgriVLA v0.1.1 | crops={action_plan['num_crop_instances']} "
        f"weeds={action_plan['num_weed_instances']} "
        f"safe={action_plan['num_safe_actions']} "
        f"caution={action_plan['num_caution_actions']} "
        f"blocked={action_plan['num_blocked_actions']}"
    )

    #drawing summary
    draw_label(image, summary, (10, 25), COLOR_TEXT)

    #returning visualized image
    return image


#adding plan to review pack
def maybe_add_to_review_pack(action_plan, vis_path, review_dir, review_counts, max_per_bucket):
    #skipping if visualization missing
    if not vis_path.exists():
        return

    #adding blocked examples
    if action_plan["num_blocked_actions"] > 0 and review_counts["blocked"] < max_per_bucket:
        target_dir = review_dir / "blocked_examples"
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(vis_path, target_dir / vis_path.name)
        review_counts["blocked"] += 1

    #adding caution examples
    elif action_plan["num_caution_actions"] > 0 and review_counts["caution"] < max_per_bucket:
        target_dir = review_dir / "caution_examples"
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(vis_path, target_dir / vis_path.name)
        review_counts["caution"] += 1

    #adding safe-only examples
    elif action_plan["num_safe_actions"] > 0 and review_counts["safe"] < max_per_bucket:
        target_dir = review_dir / "safe_examples"
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(vis_path, target_dir / vis_path.name)
        review_counts["safe"] += 1


#generating action maps
def generate_action_maps(args):
    #setting output dirs
    output_dir = BASE_OUTPUT_DIR / args.output_suffix
    vis_dir = BASE_VIS_DIR / f"action_maps_{args.output_suffix}"
    review_dir = BASE_VIS_DIR / f"review_pack_{args.output_suffix}"

    #creating output folders
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    #loading manifest
    manifest = load_manifest(MANIFEST_PATH)

    #reading records
    records = manifest["records"]

    #limiting records if requested
    if args.max_images is not None:
        records = records[: args.max_images]

    #creating summary
    summary = {
        "project": "AgriVLA",
        "version": "v0.1.1",
        "task": "crop_safe_precision_weeding",
        "dataset_variant": VARIANT,
        "output_suffix": args.output_suffix,
        "num_records_seen": len(records),
        "num_action_maps_created": 0,
        "total_crop_instances": 0,
        "total_weed_instances": 0,
        "total_safe_actions": 0,
        "total_caution_actions": 0,
        "total_blocked_actions": 0,
        "tool_radius_px": args.tool_radius_px,
        "crop_protection_radius_px": args.crop_protection_radius_px,
        "high_risk_margin_px": args.high_risk_margin_px,
        "medium_risk_margin_px": args.medium_risk_margin_px,
        "min_weed_area_px": args.min_weed_area_px,
    }

    #creating review counters
    review_counts = {
        "safe": 0,
        "caution": 0,
        "blocked": 0,
    }

    #processing records
    for record in tqdm(records, desc=f"generating action maps [{args.output_suffix}]"):
        #building action plan
        action_plan = build_action_plan(record, args)

        #skipping unusable records
        if action_plan is None:
            continue

        #skipping images with no actions
        total_actions = (
            action_plan["num_safe_actions"]
            + action_plan["num_caution_actions"]
            + action_plan["num_blocked_actions"]
        )
        if total_actions == 0:
            continue

        #reading image id
        image_id = action_plan["image_id"]

        #setting output paths
        action_path = output_dir / f"{image_id}.json"
        vis_path = vis_dir / f"{image_id}.jpg"

        #writing action plan
        with action_path.open("w", encoding="utf-8") as file:
            json.dump(action_plan, file, indent=2)

        #drawing visualization
        visualization = draw_action_visualization(action_plan)

        #saving visualization
        if visualization is not None:
            cv2.imwrite(str(vis_path), visualization)

        #adding review examples
        maybe_add_to_review_pack(
            action_plan=action_plan,
            vis_path=vis_path,
            review_dir=review_dir,
            review_counts=review_counts,
            max_per_bucket=args.review_examples_per_bucket,
        )

        #updating summary
        summary["num_action_maps_created"] += 1
        summary["total_crop_instances"] += action_plan["num_crop_instances"]
        summary["total_weed_instances"] += action_plan["num_weed_instances"]
        summary["total_safe_actions"] += action_plan["num_safe_actions"]
        summary["total_caution_actions"] += action_plan["num_caution_actions"]
        summary["total_blocked_actions"] += action_plan["num_blocked_actions"]

    #writing summary
    summary_path = REPORTS_DIR / f"action_map_summary_{args.output_suffix}.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    #printing summary
    print()
    print("action map generation complete")
    print(f"records seen: {summary['num_records_seen']}")
    print(f"action maps created: {summary['num_action_maps_created']}")
    print(f"total crop instances: {summary['total_crop_instances']}")
    print(f"total weed instances: {summary['total_weed_instances']}")
    print(f"total safe actions: {summary['total_safe_actions']}")
    print(f"total caution actions: {summary['total_caution_actions']}")
    print(f"total blocked actions: {summary['total_blocked_actions']}")
    print(f"action maps: {output_dir}")
    print(f"visualizations: {vis_dir}")
    print(f"review pack: {review_dir}")
    print(f"summary: {summary_path}")


#parsing arguments
def parse_args():
    #creating parser
    parser = argparse.ArgumentParser()

    #adding tool radius
    parser.add_argument("--tool-radius-px", type=int, default=18)

    #adding crop protection radius
    parser.add_argument("--crop-protection-radius-px", type=int, default=40)

    #adding high risk margin
    parser.add_argument("--high-risk-margin-px", type=int, default=40)

    #adding medium risk margin
    parser.add_argument("--medium-risk-margin-px", type=int, default=80)

    #adding min weed area
    parser.add_argument("--min-weed-area-px", type=int, default=25)

    #adding output suffix
    parser.add_argument("--output-suffix", type=str, default="v0_1_1_default")

    #adding max images
    parser.add_argument("--max-images", type=int, default=None)

    #adding review examples count
    parser.add_argument("--review-examples-per-bucket", type=int, default=40)

    #returning parsed args
    return parser.parse_args()


#if running directly
if __name__ == "__main__":
    #parsing arguments
    args = parse_args()

    #generating action maps
    generate_action_maps(args)