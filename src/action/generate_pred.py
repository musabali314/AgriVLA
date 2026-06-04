#importing json handling
import json

#importing math tools
import math

#importing path handling
from pathlib import Path

#importing image processing
import cv2

#importing array handling
import numpy as np

#importing progress bar
from tqdm import tqdm


#setting paths
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
PREDICTION_DIR = Path("data/processed/agrivla/predictions/segformer_b0_cropweed_v0_2")
OUTPUT_DIR = Path("data/processed/agrivla/action_maps/pred_segformer_b0_v0_2")
VIS_DIR = Path("data/processed/agrivla/visualizations/pred_action_map_overlays_v0_2")
REPORTS_DIR = Path("data/processed/agrivla/reports")


#setting label ids
CROP_ID = 0
WEED_ID = 1
BACKGROUND_ID = 2


#setting action parameters
TOOL_RADIUS_PX = 25
CROP_PROTECTION_RADIUS_PX = 80
HIGH_RISK_MARGIN_PX = 80
MEDIUM_RISK_MARGIN_PX = 140
MIN_CROP_COMPONENT_AREA_PX = 80
MIN_WEED_COMPONENT_AREA_PX = 25


#setting colors in bgr
COLOR_CROP_ZONE = (0, 180, 0)
COLOR_SAFE = (0, 255, 255)
COLOR_CAUTION = (0, 165, 255)
COLOR_BLOCKED = (0, 0, 255)
COLOR_TEXT_BG = (0, 0, 0)
COLOR_TEXT = (255, 255, 255)


#loading json
def load_json(path: Path):
    #opening json file
    with path.open("r", encoding="utf-8") as file:
        #returning loaded data
        return json.load(file)


#computing point distance
def point_distance(a, b):
    #computing x difference
    dx = float(a[0] - b[0])

    #computing y difference
    dy = float(a[1] - b[1])

    #returning euclidean distance
    return math.sqrt(dx * dx + dy * dy)


#finding connected components for a class
def get_components(mask, class_id, min_area):
    #creating binary mask
    binary = (mask == class_id).astype(np.uint8)

    #running connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    #creating components
    components = []

    #looping over components except background
    for idx in range(1, num_labels):
        #reading area
        area = int(stats[idx, cv2.CC_STAT_AREA])

        #skipping small components
        if area < min_area:
            continue

        #reading bbox
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])

        #reading centroid
        cx, cy = centroids[idx]

        #adding component
        components.append(
            {
                "component_id": len(components),
                "area_px": area,
                "centroid_xy": [int(round(cx)), int(round(cy))],
                "bbox_xyxy": [x, y, x + w, y + h],
            }
        )

    #returning components
    return components


#finding nearest crop
def nearest_crop_distance(point, crop_components):
    #returning none if no crops
    if not crop_components:
        return None, None

    #creating distances
    distances = [
        (component["component_id"], point_distance(point, component["centroid_xy"]))
        for component in crop_components
    ]

    #returning minimum
    return min(distances, key=lambda item: item[1])


#classifying risk
def classify_risk(distance_px):
    #handling no crop case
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


#checking safety
def is_safe(distance_px):
    #handling no crop case
    if distance_px is None:
        return True

    #checking protection radius
    return distance_px >= CROP_PROTECTION_RADIUS_PX


#drawing text label
def draw_label(image, text, origin, color=COLOR_TEXT):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #setting font scale
    font_scale = 0.45

    #setting thickness
    thickness = 1

    #reading origin
    x, y = origin

    #getting text size
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    #drawing background
    cv2.rectangle(image, (x, y - th - baseline - 4), (x + tw + 4, y + baseline + 4), COLOR_TEXT_BG, -1)

    #drawing text
    cv2.putText(image, text, (x + 2, y), font, font_scale, color, thickness, cv2.LINE_AA)


#drawing action map overlay
def draw_overlay(image_path, action_plan):
    #loading image
    image = cv2.imread(str(image_path))

    #returning none if image missing
    if image is None:
        return None

    #drawing crop zones
    for crop in action_plan["crop_protection_zones"]:
        #reading center
        center = tuple(crop["center_xy"])

        #drawing crop protection circle
        cv2.circle(image, center, CROP_PROTECTION_RADIUS_PX, COLOR_CROP_ZONE, 2)

        #drawing crop point
        cv2.circle(image, center, 5, COLOR_CROP_ZONE, -1)

    #drawing safe actions
    for action in action_plan["safe_actions"]:
        #reading point
        point = tuple(action["action_point_xy"])

        #drawing tool radius
        cv2.circle(image, point, TOOL_RADIUS_PX, COLOR_SAFE, 2)

        #drawing point
        cv2.circle(image, point, 6, COLOR_SAFE, -1)

    #drawing caution actions
    for action in action_plan["caution_actions"]:
        #reading point
        point = tuple(action["action_point_xy"])

        #drawing tool radius
        cv2.circle(image, point, TOOL_RADIUS_PX, COLOR_CAUTION, 2)

        #drawing point
        cv2.circle(image, point, 6, COLOR_CAUTION, -1)

    #drawing blocked actions
    for action in action_plan["blocked_actions"]:
        #reading point
        point = tuple(action["action_point_xy"])

        #drawing tool radius
        cv2.circle(image, point, TOOL_RADIUS_PX, COLOR_BLOCKED, 2)

        #drawing cross
        cv2.line(image, (point[0] - 8, point[1] - 8), (point[0] + 8, point[1] + 8), COLOR_BLOCKED, 2)
        cv2.line(image, (point[0] - 8, point[1] + 8), (point[0] + 8, point[1] - 8), COLOR_BLOCKED, 2)

    #creating summary
    summary = (
        f"Predicted Action Map | crops={action_plan['num_crop_components']} "
        f"weeds={action_plan['num_weed_components']} "
        f"safe={action_plan['num_safe_actions']} "
        f"caution={action_plan['num_caution_actions']} "
        f"blocked={action_plan['num_blocked_actions']}"
    )

    #drawing summary
    draw_label(image, summary, (10, 25))

    #returning image
    return image


#building action plan from predicted mask
def build_action_plan(item, pred_mask_path):
    #reading image id
    image_id = item["image_id"]

    #reading image path
    image_path = Path(item["image_path"])

    #loading predicted mask
    pred_mask = cv2.imread(str(pred_mask_path), cv2.IMREAD_GRAYSCALE)

    #returning none if missing
    if pred_mask is None:
        return None

    #getting crop components
    crop_components = get_components(pred_mask, CROP_ID, MIN_CROP_COMPONENT_AREA_PX)

    #getting weed components
    weed_components = get_components(pred_mask, WEED_ID, MIN_WEED_COMPONENT_AREA_PX)

    #creating crop protection zones
    crop_zones = [
        {
            "crop_component_id": component["component_id"],
            "center_xy": component["centroid_xy"],
            "bbox_xyxy": component["bbox_xyxy"],
            "area_px": component["area_px"],
            "protection_radius_px": CROP_PROTECTION_RADIUS_PX,
        }
        for component in crop_components
    ]

    #creating action buckets
    safe_actions = []
    caution_actions = []
    blocked_actions = []

    #looping through weed components
    for weed in weed_components:
        #setting action point
        action_point = weed["centroid_xy"]

        #finding nearest crop
        nearest_crop_id, nearest_dist = nearest_crop_distance(action_point, crop_components)

        #classifying risk
        risk = classify_risk(nearest_dist)

        #checking safety
        safe = is_safe(nearest_dist)

        #creating action
        action = {
            "weed_component_id": weed["component_id"],
            "action_type": "cut_or_spot_spray",
            "target_type": "weed",
            "action_point_xy": action_point,
            "weed_bbox_xyxy": weed["bbox_xyxy"],
            "weed_area_px": weed["area_px"],
            "tool_radius_px": TOOL_RADIUS_PX,
            "nearest_crop_component_id": nearest_crop_id,
            "nearest_crop_distance_px": float(nearest_dist) if nearest_dist is not None else None,
            "risk": risk,
            "safe": safe,
        }

        #adding to bucket
        if not safe:
            action["reason"] = "predicted weed target is inside crop protection radius"
            blocked_actions.append(action)
        elif risk == "medium":
            action["reason"] = "predicted weed target is close to crop protection zone"
            caution_actions.append(action)
        else:
            action["reason"] = "predicted weed target is safely outside crop protection radius"
            safe_actions.append(action)

    #creating action plan
    return {
        "project": "AgriVLA",
        "version": "v0.3",
        "source": "segformer_b0_cropweed_v0_2_predictions",
        "task": "predicted_crop_safe_precision_weeding",
        "instruction": "remove weeds while protecting crop plants",
        "image_id": image_id,
        "image_path": str(image_path).replace("\\", "/"),
        "pred_mask_path": str(pred_mask_path).replace("\\", "/"),
        "num_crop_components": len(crop_components),
        "num_weed_components": len(weed_components),
        "num_safe_actions": len(safe_actions),
        "num_caution_actions": len(caution_actions),
        "num_blocked_actions": len(blocked_actions),
        "tool_radius_px": TOOL_RADIUS_PX,
        "crop_protection_radius_px": CROP_PROTECTION_RADIUS_PX,
        "crop_protection_zones": crop_zones,
        "safe_actions": safe_actions,
        "caution_actions": caution_actions,
        "blocked_actions": blocked_actions,
    }


#processing split
def process_split(split_name, items):
    #setting mask dir
    pred_mask_dir = PREDICTION_DIR / split_name / "masks"

    #setting output dirs
    action_dir = OUTPUT_DIR / split_name
    overlay_dir = VIS_DIR / split_name

    #creating dirs
    action_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    #creating summary
    summary = {
        "split": split_name,
        "num_items": len(items),
        "num_action_maps_created": 0,
        "total_crop_components": 0,
        "total_weed_components": 0,
        "total_safe_actions": 0,
        "total_caution_actions": 0,
        "total_blocked_actions": 0,
    }

    #looping items
    for item in tqdm(items, desc=f"generating predicted action maps [{split_name}]"):
        #reading image id
        image_id = item["image_id"]

        #setting predicted mask path
        pred_mask_path = pred_mask_dir / f"{image_id}.png"

        #skipping missing predictions
        if not pred_mask_path.exists():
            continue

        #building plan
        action_plan = build_action_plan(item, pred_mask_path)

        #skipping invalid plan
        if action_plan is None:
            continue

        #skipping empty plans
        if (
            action_plan["num_safe_actions"]
            + action_plan["num_caution_actions"]
            + action_plan["num_blocked_actions"]
        ) == 0:
            continue

        #setting action output path
        action_path = action_dir / f"{image_id}.json"

        #writing action map
        with action_path.open("w", encoding="utf-8") as file:
            json.dump(action_plan, file, indent=2)

        #drawing overlay
        overlay = draw_overlay(Path(item["image_path"]), action_plan)

        #saving overlay
        if overlay is not None:
            cv2.imwrite(str(overlay_dir / f"{image_id}.jpg"), overlay)

        #updating summary
        summary["num_action_maps_created"] += 1
        summary["total_crop_components"] += action_plan["num_crop_components"]
        summary["total_weed_components"] += action_plan["num_weed_components"]
        summary["total_safe_actions"] += action_plan["num_safe_actions"]
        summary["total_caution_actions"] += action_plan["num_caution_actions"]
        summary["total_blocked_actions"] += action_plan["num_blocked_actions"]

    #returning summary
    return summary


#main function
def main():
    #creating output dirs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    #loading split
    split_data = load_json(SPLIT_PATH)

    #processing val and test
    summaries = []
    for split_name in ["val", "test"]:
        #processing split
        split_summary = process_split(split_name, split_data["splits"][split_name])

        #adding summary
        summaries.append(split_summary)

    #creating report
    report = {
        "project": "AgriVLA",
        "version": "v0.3",
        "source_predictions": str(PREDICTION_DIR).replace("\\", "/"),
        "output_action_maps": str(OUTPUT_DIR).replace("\\", "/"),
        "output_visualizations": str(VIS_DIR).replace("\\", "/"),
        "parameters": {
            "tool_radius_px": TOOL_RADIUS_PX,
            "crop_protection_radius_px": CROP_PROTECTION_RADIUS_PX,
            "high_risk_margin_px": HIGH_RISK_MARGIN_PX,
            "medium_risk_margin_px": MEDIUM_RISK_MARGIN_PX,
            "min_crop_component_area_px": MIN_CROP_COMPONENT_AREA_PX,
            "min_weed_component_area_px": MIN_WEED_COMPONENT_AREA_PX,
        },
        "splits": summaries,
    }

    #writing report
    report_path = REPORTS_DIR / "pred_action_map_summary_segformer_b0_v0_3.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    #printing summary
    print()
    print("predicted action map generation complete")
    print(f"action maps: {OUTPUT_DIR}")
    print(f"visualizations: {VIS_DIR}")
    print(f"report: {report_path}")

    #printing split summaries
    for summary in summaries:
        print()
        print(summary["split"])
        print(f"  maps created: {summary['num_action_maps_created']}")
        print(f"  crop components: {summary['total_crop_components']}")
        print(f"  weed components: {summary['total_weed_components']}")
        print(f"  safe actions: {summary['total_safe_actions']}")
        print(f"  caution actions: {summary['total_caution_actions']}")
        print(f"  blocked actions: {summary['total_blocked_actions']}")


#if running as script
if __name__ == "__main__":
    #running main
    main()