#importing os handling
import os

#setting huggingface warning flag
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

#importing argument parsing
import argparse

#importing json handling
import json

#importing math tools
import math

#importing shutil for cleanup
import shutil

#importing path handling
from pathlib import Path

#importing image handling
from PIL import Image

#importing image processing
import cv2

#importing array handling
import numpy as np

#importing torch
import torch

#importing transformers
from transformers import AutoImageProcessor
from transformers import SegformerForSemanticSegmentation

#importing progress bar
from tqdm import tqdm


#setting model paths
VEGETATION_MODEL_DIR = Path("models/checkpoints/vegetation_b0")
CROPWEED_MODEL_DIR = Path("models/checkpoints/cropweed_b0")

#setting dataset paths for gt lookup
CROPORWEED2_GT_DIR = Path("data/raw/cropandweed/labelIds/CropOrWeed2")

#setting default output path
DEFAULT_OUTPUT_DIR = Path("outputs/demo")

#setting model image size
IMAGE_SIZE = 384

#setting final class ids
CROP_ID = 0
WEED_ID = 1
BACKGROUND_ID = 2

#setting stage class ids
VEG_BACKGROUND_ID = 0
VEG_VEGETATION_ID = 1

#setting vegetation probability threshold
VEGETATION_PROB_THRESHOLD = 0.35

#setting component cleanup parameters
USE_COMPONENT_CLEANUP = True
MIN_FOREGROUND_COMPONENT_AREA_PX = 20
COMPONENT_MAJORITY_THRESHOLD = 0.60

#setting action parameters
TOOL_RADIUS_PX = 25
CROP_PROTECTION_RADIUS_PX = 80
HIGH_RISK_MARGIN_PX = 80
MEDIUM_RISK_MARGIN_PX = 140
MIN_CROP_COMPONENT_AREA_PX = 80
MIN_WEED_COMPONENT_AREA_PX = 25

#setting supported image extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

#setting colors in bgr
COLOR_CROP = np.array([0, 180, 0], dtype=np.uint8)
COLOR_WEED = np.array([0, 0, 255], dtype=np.uint8)
COLOR_SAFE = (0, 255, 255)
COLOR_CAUTION = (0, 165, 255)
COLOR_BLOCKED = (0, 0, 255)
COLOR_CROP_ZONE = (0, 180, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_BG = (0, 0, 0)


#making path json-safe
def clean_path(path):
    #returning none if path missing
    if path is None:
        return None

    #returning forward-slash path
    return str(path).replace("\\", "/")


#checking model folder
def check_model_dir(path: Path):
    #checking folder exists
    if not path.exists():
        raise FileNotFoundError(f"model folder not found: {path}")

    #checking config exists
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"config.json not found in: {path}")

    #checking weights exist
    if not ((path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()):
        raise FileNotFoundError(f"model weights not found in: {path}")


#loading one model and processor
def load_segformer_model(model_dir: Path, device):
    #checking model dir
    check_model_dir(model_dir)

    #loading processor
    processor = AutoImageProcessor.from_pretrained(
        model_dir,
        do_reduce_labels=False,
        use_fast=False,
    )

    #loading model
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir)

    #moving model to device
    model.to(device)

    #setting eval mode
    model.eval()

    #returning model and processor
    return model, processor


#loading two-stage models
def load_models(device):
    #loading vegetation model
    vegetation_model, vegetation_processor = load_segformer_model(VEGETATION_MODEL_DIR, device)

    #loading cropweed model
    cropweed_model, cropweed_processor = load_segformer_model(CROPWEED_MODEL_DIR, device)

    #returning model bundle
    return {
        "vegetation_model": vegetation_model,
        "vegetation_processor": vegetation_processor,
        "cropweed_model": cropweed_model,
        "cropweed_processor": cropweed_processor,
    }


#collecting input images
def collect_images(input_path: Path):
    #checking input exists
    if not input_path.exists():
        raise FileNotFoundError(f"input path not found: {input_path}")

    #handling single file
    if input_path.is_file():
        #checking extension
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported image type: {input_path.suffix}")

        #returning one image
        return [input_path]

    #collecting all images from folder
    image_paths = [
        path
        for path in sorted(input_path.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    #checking images found
    if not image_paths:
        raise FileNotFoundError(f"no supported images found in: {input_path}")

    #returning image list
    return image_paths


#preparing output folders
def prepare_output_dirs(output_dir: Path, clear_output: bool):
    #clearing known generated subfolders
    if clear_output and output_dir.exists():
        for subfolder_name in [
            "mask_overlay_vs_gt",
            "action_overlay_vs_gt",
        ]:
            subfolder = output_dir / subfolder_name

            if subfolder.exists():
                shutil.rmtree(subfolder, ignore_errors=True)

        #removing summary if present
        summary_file = output_dir / "session_summary.json"
        if summary_file.exists():
            try:
                summary_file.unlink()
            except PermissionError:
                pass

    #setting output folders
    folders = {
        "root": output_dir,
        "mask_overlay_vs_gt": output_dir / "mask_overlay_vs_gt",
        "action_overlay_vs_gt": output_dir / "action_overlay_vs_gt",
    }

    #creating folders
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    #returning folders
    return folders


#running one segformer prediction
def predict_stage_mask(model, processor, image_path, device, return_probs=False):
    #opening image
    image = Image.open(image_path).convert("RGB")

    #reading original size
    original_width, original_height = image.size

    #resizing image
    resized_image = image.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BILINEAR)

    #processing image
    inputs = processor(
        images=resized_image,
        return_tensors="pt",
    )

    #moving tensors to device
    inputs = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

    #running model
    with torch.inference_mode():
        outputs = model(**inputs)

    #upsampling logits
    logits = torch.nn.functional.interpolate(
        outputs.logits,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    #computing probabilities
    probs = torch.softmax(logits, dim=1)

    #taking argmax
    pred_small = torch.argmax(probs, dim=1)[0].cpu().numpy().astype(np.uint8)

    #resizing prediction back
    pred_original = cv2.resize(
        pred_small,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    #returning prediction only if probs not requested
    if not return_probs:
        return pred_original

    #getting probability array
    prob_small = probs[0].detach().cpu().numpy().astype(np.float32)

    #resizing channels back
    prob_original = np.stack(
        [
            cv2.resize(
                prob_small[channel],
                (original_width, original_height),
                interpolation=cv2.INTER_LINEAR,
            )
            for channel in range(prob_small.shape[0])
        ],
        axis=0,
    )

    #returning prediction and probs
    return pred_original, prob_original


#cleaning cropweed mask at component level
def clean_mask_by_components(mask):
    #returning original if cleanup disabled
    if not USE_COMPONENT_CLEANUP:
        return mask

    #creating foreground mask
    foreground = (mask == CROP_ID) | (mask == WEED_ID)

    #running connected components on foreground
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8),
        connectivity=8,
    )

    #copying mask
    cleaned = mask.copy()

    #looping foreground components
    for component_id in range(1, num_labels):
        #reading area
        area = int(stats[component_id, cv2.CC_STAT_AREA])

        #creating component mask
        component_pixels = labels == component_id

        #removing tiny foreground noise
        if area < MIN_FOREGROUND_COMPONENT_AREA_PX:
            cleaned[component_pixels] = BACKGROUND_ID
            continue

        #counting crop and weed pixels inside component
        crop_count = int(np.logical_and(component_pixels, mask == CROP_ID).sum())
        weed_count = int(np.logical_and(component_pixels, mask == WEED_ID).sum())
        total = crop_count + weed_count

        #skipping empty component
        if total == 0:
            cleaned[component_pixels] = BACKGROUND_ID
            continue

        #computing ratios
        crop_ratio = crop_count / total
        weed_ratio = weed_count / total

        #assigning component to crop if crop clearly dominates
        if crop_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = CROP_ID

        #assigning component to weed if weed clearly dominates
        elif weed_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = WEED_ID

        #keeping mixed uncertain component unchanged
        else:
            cleaned[component_pixels] = mask[component_pixels]

    #returning cleaned mask
    return cleaned


#predicting final cropweed mask
def predict_mask(image_path: Path, models, device):
    #predicting vegetation stage
    vegetation_mask, vegetation_probs = predict_stage_mask(
        model=models["vegetation_model"],
        processor=models["vegetation_processor"],
        image_path=image_path,
        device=device,
        return_probs=True,
    )

    #predicting cropweed stage
    cropweed_stage_mask = predict_stage_mask(
        image_path=image_path,
        model=models["cropweed_model"],
        processor=models["cropweed_processor"],
        device=device,
    )

    #creating final mask
    final_mask = np.full_like(vegetation_mask, fill_value=BACKGROUND_ID, dtype=np.uint8)

    #creating vegetation gate
    vegetation_pixels = vegetation_probs[VEG_VEGETATION_ID] >= VEGETATION_PROB_THRESHOLD

    #copying crop pixels
    final_mask[vegetation_pixels & (cropweed_stage_mask == CROP_ID)] = CROP_ID

    #copying weed pixels
    final_mask[vegetation_pixels & (cropweed_stage_mask == WEED_ID)] = WEED_ID

    #cleaning component-level crop/weed speckling
    final_mask = clean_mask_by_components(final_mask)

    #returning mask
    return final_mask


#finding gt mask path
def find_gt_mask_path(image_path: Path):
    #building croporweed2 path
    croporweed2_path = CROPORWEED2_GT_DIR / f"{image_path.stem}.png"

    #returning croporweed2 gt if found
    if croporweed2_path.exists():
        return croporweed2_path

    #returning none if mapped gt does not exist
    return None


#normalizing mask ids
def normalize_mask(mask):
    #copying mask
    clean = mask.copy()

    #mapping invalid ids to background
    clean[clean > BACKGROUND_ID] = BACKGROUND_ID

    #returning clean mask
    return clean


#colorizing mask
def colorize_mask(mask):
    #creating empty color image
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    #coloring crop
    color_mask[mask == CROP_ID] = COLOR_CROP

    #coloring weed
    color_mask[mask == WEED_ID] = COLOR_WEED

    #returning color mask
    return color_mask


#making mask overlay
def make_mask_overlay(image_bgr, mask):
    #colorizing mask
    color_mask = colorize_mask(mask)

    #creating foreground
    foreground = mask < BACKGROUND_ID

    #copying image
    overlay = image_bgr.copy()

    #returning original if no foreground
    if foreground.sum() == 0:
        return overlay

    #blending foreground pixels
    blended = (
        image_bgr[foreground].astype(np.float32) * 0.55
        + color_mask[foreground].astype(np.float32) * 0.45
    )

    #writing blend
    overlay[foreground] = np.clip(blended, 0, 255).astype(np.uint8)

    #returning overlay
    return overlay


#finding connected components
def get_components(mask, class_id, min_area):
    #creating binary mask
    binary = (mask == class_id).astype(np.uint8)

    #running connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    #creating list
    components = []

    #looping components except background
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


#computing point distance
def point_distance(a, b):
    #computing dx
    dx = float(a[0] - b[0])

    #computing dy
    dy = float(a[1] - b[1])

    #returning euclidean distance
    return math.sqrt(dx * dx + dy * dy)


#finding nearest crop distance
def nearest_crop_distance(point, crop_components):
    #handling empty crop list
    if not crop_components:
        return None, None

    #computing all distances
    distances = [
        (component["component_id"], point_distance(point, component["centroid_xy"]))
        for component in crop_components
    ]

    #returning nearest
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


#checking action safety
def is_safe(distance_px):
    #handling no crop case
    if distance_px is None:
        return True

    #checking safety
    return distance_px >= CROP_PROTECTION_RADIUS_PX


#building action plan from mask
def build_action_plan(image_id, image_path: Path, source_name: str, source_mask: np.ndarray):
    #getting crop components
    crop_components = get_components(
        source_mask,
        class_id=CROP_ID,
        min_area=MIN_CROP_COMPONENT_AREA_PX,
    )

    #getting weed components
    weed_components = get_components(
        source_mask,
        class_id=WEED_ID,
        min_area=MIN_WEED_COMPONENT_AREA_PX,
    )

    #creating crop zones
    crop_zones = [
        {
            "crop_component_id": crop["component_id"],
            "center_xy": crop["centroid_xy"],
            "bbox_xyxy": crop["bbox_xyxy"],
            "area_px": crop["area_px"],
            "protection_radius_px": CROP_PROTECTION_RADIUS_PX,
        }
        for crop in crop_components
    ]

    #creating action buckets
    safe_actions = []
    caution_actions = []
    blocked_actions = []

    #looping weed components
    for weed in weed_components:
        #reading action point
        action_point = weed["centroid_xy"]

        #finding nearest crop
        nearest_crop_id, nearest_dist = nearest_crop_distance(action_point, crop_components)

        #classifying risk
        risk = classify_risk(nearest_dist)

        #checking safety
        safe = is_safe(nearest_dist)

        #creating action record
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

        #routing action by safety
        if not safe:
            action["reason"] = f"{source_name} weed target is inside crop protection radius"
            blocked_actions.append(action)
        elif risk == "medium":
            action["reason"] = f"{source_name} weed target is near crop protection zone"
            caution_actions.append(action)
        else:
            action["reason"] = f"{source_name} weed target is safely outside crop protection radius"
            safe_actions.append(action)

    #creating plan
    action_plan = {
        "project": "AgriVLA",
        "mode": "demo_inference",
        "model_mode": "two_stage_component_cleaned",
        "source": source_name,
        "image_id": image_id,
        "image_path": clean_path(image_path),
        "summary": {
            "num_crop_components": len(crop_components),
            "num_weed_components": len(weed_components),
            "num_safe_actions": len(safe_actions),
            "num_caution_actions": len(caution_actions),
            "num_blocked_actions": len(blocked_actions),
            "num_total_actions": len(safe_actions) + len(caution_actions) + len(blocked_actions),
        },
        "crop_protection_zones": crop_zones,
        "safe_actions": safe_actions,
        "caution_actions": caution_actions,
        "blocked_actions": blocked_actions,
    }

    #returning plan
    return action_plan


#drawing text label
def draw_label(image, text, origin, color=COLOR_TEXT):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #setting font scale
    font_scale = 0.55

    #setting thickness
    thickness = 1

    #reading origin
    x, y = origin

    #getting text size
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    #drawing text background
    cv2.rectangle(
        image,
        (x, y - th - baseline - 5),
        (x + tw + 8, y + baseline + 5),
        COLOR_TEXT_BG,
        -1,
    )

    #drawing text
    cv2.putText(
        image,
        text,
        (x + 4, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


#drawing action overlay
def make_action_overlay(image_bgr, action_plan, title_prefix):
    #copying image
    overlay = image_bgr.copy()

    #drawing crop protection zones
    for crop in action_plan["crop_protection_zones"]:
        #reading center
        center = tuple(crop["center_xy"])

        #drawing protection radius
        cv2.circle(overlay, center, CROP_PROTECTION_RADIUS_PX, COLOR_CROP_ZONE, 2)

        #drawing center point
        cv2.circle(overlay, center, 5, COLOR_CROP_ZONE, -1)

    #drawing safe actions
    for action in action_plan["safe_actions"]:
        #reading action point
        point = tuple(action["action_point_xy"])

        #drawing safe action marker
        cv2.circle(overlay, point, TOOL_RADIUS_PX, COLOR_SAFE, 2)
        cv2.circle(overlay, point, 6, COLOR_SAFE, -1)

    #drawing caution actions
    for action in action_plan["caution_actions"]:
        #reading action point
        point = tuple(action["action_point_xy"])

        #drawing caution action marker
        cv2.circle(overlay, point, TOOL_RADIUS_PX, COLOR_CAUTION, 2)
        cv2.circle(overlay, point, 6, COLOR_CAUTION, -1)

    #drawing blocked actions
    for action in action_plan["blocked_actions"]:
        #reading action point
        point = tuple(action["action_point_xy"])

        #drawing blocked radius
        cv2.circle(overlay, point, TOOL_RADIUS_PX, COLOR_BLOCKED, 2)

        #drawing cross
        cv2.line(overlay, (point[0] - 8, point[1] - 8), (point[0] + 8, point[1] + 8), COLOR_BLOCKED, 2)
        cv2.line(overlay, (point[0] - 8, point[1] + 8), (point[0] + 8, point[1] - 8), COLOR_BLOCKED, 2)

    #reading summary
    summary = action_plan["summary"]

    #drawing title
    draw_label(
        overlay,
        (
            f"{title_prefix} | crops={summary['num_crop_components']} "
            f"weeds={summary['num_weed_components']} "
            f"safe={summary['num_safe_actions']} "
            f"caution={summary['num_caution_actions']} "
            f"blocked={summary['num_blocked_actions']}"
        ),
        (10, 25),
    )

    #drawing legend
    draw_label(
        overlay,
        "green=crop zone | cyan=safe | orange=caution | red=blocked",
        (10, 55),
    )

    #returning overlay
    return overlay


#building comparison canvas
def make_comparison_image(left_image, right_image, left_title, right_title):
    #copying images
    left = left_image.copy()
    right = right_image.copy()

    #drawing titles
    draw_label(left, left_title, (10, 25))
    draw_label(right, right_title, (10, 25))

    #joining images
    comparison = cv2.hconcat([left, right])

    #returning comparison
    return comparison


#processing one image
def process_image(image_path: Path, models, device, folders):
    #creating image id
    image_id = image_path.stem

    #reading image
    image_bgr = cv2.imread(str(image_path))

    #checking readable image
    if image_bgr is None:
        raise ValueError(f"could not read image: {image_path}")

    #predicting final mask
    pred_mask = predict_mask(image_path, models, device)

    #making predicted mask overlay
    pred_mask_overlay = make_mask_overlay(image_bgr, pred_mask)

    #building predicted action plan
    pred_action_plan = build_action_plan(
        image_id=image_id,
        image_path=image_path,
        source_name="prediction",
        source_mask=pred_mask,
    )

    #making predicted action overlay
    pred_action_overlay = make_action_overlay(
        image_bgr=image_bgr,
        action_plan=pred_action_plan,
        title_prefix="pred action overlay",
    )

    #finding gt mask path
    gt_mask_path = find_gt_mask_path(image_path)

    #initializing output paths
    mask_compare_path = None
    action_compare_path = None

    #initializing gt availability
    gt_available = False

    #handling gt if available
    if gt_mask_path is not None:
        #reading gt mask
        gt_mask = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)

        #checking gt readable
        if gt_mask is not None:
            #normalizing gt ids
            gt_mask = normalize_mask(gt_mask)

            #resizing gt if needed
            if gt_mask.shape[:2] != pred_mask.shape[:2]:
                gt_mask = cv2.resize(
                    gt_mask,
                    (pred_mask.shape[1], pred_mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            #making gt mask overlay
            gt_mask_overlay = make_mask_overlay(image_bgr, gt_mask)

            #building gt action plan
            gt_action_plan = build_action_plan(
                image_id=image_id,
                image_path=image_path,
                source_name="ground_truth",
                source_mask=gt_mask,
            )

            #making gt action overlay
            gt_action_overlay = make_action_overlay(
                image_bgr=image_bgr,
                action_plan=gt_action_plan,
                title_prefix="gt action overlay",
            )

            #making side-by-side mask comparison
            mask_compare = make_comparison_image(
                pred_mask_overlay,
                gt_mask_overlay,
                "pred mask overlay",
                "gt mask overlay",
            )

            #making side-by-side action comparison
            action_compare = make_comparison_image(
                pred_action_overlay,
                gt_action_overlay,
                "pred action overlay",
                "gt action overlay",
            )

            #setting output paths
            mask_compare_path = folders["mask_overlay_vs_gt"] / f"{image_id}.jpg"
            action_compare_path = folders["action_overlay_vs_gt"] / f"{image_id}.jpg"

            #saving comparisons
            cv2.imwrite(str(mask_compare_path), mask_compare)
            cv2.imwrite(str(action_compare_path), action_compare)

            #marking gt available
            gt_available = True

    #creating result summary
    result = {
        "image_id": image_id,
        "image_path": clean_path(image_path),
        "gt_mask_path": clean_path(gt_mask_path),
        "gt_available": gt_available,
        "prediction_summary": pred_action_plan["summary"],
        "outputs": {
            "mask_overlay_vs_gt_path": clean_path(mask_compare_path),
            "action_overlay_vs_gt_path": clean_path(action_compare_path),
        },
    }

    #returning result
    return result


#running inference
def run_inference(input_path: Path, output_dir: Path, clear_output: bool):
    #selecting device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #printing device
    print(f"using device: {device}")
    print("using two-stage inference with component cleanup")
    print(f"vegetation model: {VEGETATION_MODEL_DIR}")
    print(f"cropweed model: {CROPWEED_MODEL_DIR}")
    print(f"vegetation threshold: {VEGETATION_PROB_THRESHOLD}")
    print(f"component cleanup: {USE_COMPONENT_CLEANUP}")

    #loading images
    image_paths = collect_images(input_path)

    #printing image count
    print(f"images found: {len(image_paths)}")

    #preparing folders
    folders = prepare_output_dirs(output_dir, clear_output)

    #loading models
    models = load_models(device)

    #creating result list
    results = []

    #creating totals
    totals = {
        "images_processed": 0,
        "images_with_gt": 0,
        "total_crop_components_pred": 0,
        "total_weed_components_pred": 0,
        "total_safe_actions_pred": 0,
        "total_caution_actions_pred": 0,
        "total_blocked_actions_pred": 0,
    }

    #processing images
    for image_path in tqdm(image_paths, desc="running agrivla inference"):
        #processing one image
        result = process_image(
            image_path=image_path,
            models=models,
            device=device,
            folders=folders,
        )

        #storing result
        results.append(result)

        #reading summary
        summary = result["prediction_summary"]

        #updating totals
        totals["images_processed"] += 1
        totals["images_with_gt"] += int(result["gt_available"])
        totals["total_crop_components_pred"] += summary["num_crop_components"]
        totals["total_weed_components_pred"] += summary["num_weed_components"]
        totals["total_safe_actions_pred"] += summary["num_safe_actions"]
        totals["total_caution_actions_pred"] += summary["num_caution_actions"]
        totals["total_blocked_actions_pred"] += summary["num_blocked_actions"]

    #creating session summary
    session_summary = {
        "project": "AgriVLA",
        "mode": "demo_inference",
        "model_mode": "two_stage_component_cleaned",
        "input_path": clean_path(input_path),
        "output_dir": clean_path(output_dir),
        "vegetation_model_dir": clean_path(VEGETATION_MODEL_DIR),
        "cropweed_model_dir": clean_path(CROPWEED_MODEL_DIR),
        "vegetation_prob_threshold": VEGETATION_PROB_THRESHOLD,
        "component_cleanup": {
            "enabled": USE_COMPONENT_CLEANUP,
            "min_foreground_component_area_px": MIN_FOREGROUND_COMPONENT_AREA_PX,
            "component_majority_threshold": COMPONENT_MAJORITY_THRESHOLD,
        },
        "totals": totals,
        "results": results,
    }

    #setting summary path
    summary_path = output_dir / "session_summary.json"

    #writing summary
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(session_summary, file, indent=2)

    #printing final summary
    print()
    print("AgriVLA inference complete")
    print(f"processed images: {totals['images_processed']}")
    print(f"images with gt: {totals['images_with_gt']}")
    print(f"output: {output_dir}")
    print(f"summary: {summary_path}")


#parsing cli arguments
def parse_args():
    #creating parser
    parser = argparse.ArgumentParser(description="Run AgriVLA two-stage visual inference with component cleanup.")

    #adding input argument
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a single image or folder of images.",
    )

    #adding output argument
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output folder for visual comparisons and summary.",
    )

    #adding clear flag
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Clear output folder before running inference.",
    )

    #returning args
    return parser.parse_args()


#main function
def main():
    #parsing args
    args = parse_args()

    #running inference
    run_inference(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        clear_output=args.clear_output,
    )


#if running as script
if __name__ == "__main__":
    #running main
    main()
