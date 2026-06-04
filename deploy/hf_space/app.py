#importing os handling
import os

#setting huggingface warning flag
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

#importing json handling
import json

#importing math tools
import math

#importing uuid tools
import uuid

#importing path handling
from pathlib import Path

#importing typing helpers
from typing import Dict, Any

#importing image handling
from PIL import Image

#importing cv2
import cv2

#importing numpy
import numpy as np

#importing torch
import torch

#importing fastapi tools
from fastapi import FastAPI, File, UploadFile, HTTPException

#importing cors middleware
from fastapi.middleware.cors import CORSMiddleware

#importing file response
from fastapi.responses import FileResponse

#importing transformers
from transformers import AutoImageProcessor
from transformers import SegformerForSemanticSegmentation


#setting model paths
VEGETATION_MODEL_DIR = Path("models/checkpoints/vegetation_b0")
CROPWEED_MODEL_DIR = Path("models/checkpoints/cropweed_b0")

#setting output paths
API_OUTPUT_DIR = Path("outputs/api")
UPLOAD_DIR = API_OUTPUT_DIR / "uploads"
RESULT_DIR = API_OUTPUT_DIR / "results"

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

#setting colors in bgr
COLOR_CROP = np.array([0, 180, 0], dtype=np.uint8)
COLOR_WEED = np.array([0, 0, 255], dtype=np.uint8)
COLOR_SAFE = (0, 255, 255)
COLOR_CAUTION = (0, 165, 255)
COLOR_BLOCKED = (0, 0, 255)
COLOR_CROP_ZONE = (0, 180, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_BG = (0, 0, 0)

#creating app
app = FastAPI(
    title="AgriVLA API",
    description="Two-stage crop/weed segmentation and crop-safe action-map inference.",
    version="0.5.0",
)

#adding cors for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#creating global model state
MODEL_STATE = {
    "loaded": False,
    "device": None,
    "vegetation_model": None,
    "vegetation_processor": None,
    "cropweed_model": None,
    "cropweed_processor": None,
}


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


#loading one segformer model
def load_segformer_model(model_dir: Path, device):
    #checking model folder
    check_model_dir(model_dir)

    #loading image processor
    processor = AutoImageProcessor.from_pretrained(
        model_dir,
        do_reduce_labels=False,
        use_fast=False,
    )

    #loading model
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir)

    #moving model to device
    model.to(device)

    #setting model to eval mode
    model.eval()

    #returning model and processor
    return model, processor


#loading models once
def load_models_once():
    #returning if already loaded
    if MODEL_STATE["loaded"]:
        return MODEL_STATE

    #selecting device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #loading vegetation model
    vegetation_model, vegetation_processor = load_segformer_model(VEGETATION_MODEL_DIR, device)

    #loading cropweed model
    cropweed_model, cropweed_processor = load_segformer_model(CROPWEED_MODEL_DIR, device)

    #updating state
    MODEL_STATE.update(
        {
            "loaded": True,
            "device": device,
            "vegetation_model": vegetation_model,
            "vegetation_processor": vegetation_processor,
            "cropweed_model": cropweed_model,
            "cropweed_processor": cropweed_processor,
        }
    )

    #returning state
    return MODEL_STATE


#running one segformer stage
def predict_stage_mask(model, processor, image_path: Path, device, return_probs=False):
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

    #getting prediction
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

    #getting probability map
    prob_small = probs[0].detach().cpu().numpy().astype(np.float32)

    #resizing probability channels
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

    #returning prediction and probabilities
    return pred_original, prob_original


#cleaning mask by foreground components
def clean_mask_by_components(mask):
    #returning original if cleanup disabled
    if not USE_COMPONENT_CLEANUP:
        return mask

    #creating foreground mask
    foreground = (mask == CROP_ID) | (mask == WEED_ID)

    #running connected components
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

        #counting crop and weed pixels
        crop_count = int(np.logical_and(component_pixels, mask == CROP_ID).sum())
        weed_count = int(np.logical_and(component_pixels, mask == WEED_ID).sum())
        total = crop_count + weed_count

        #handling empty component
        if total == 0:
            cleaned[component_pixels] = BACKGROUND_ID
            continue

        #computing ratios
        crop_ratio = crop_count / total
        weed_ratio = weed_count / total

        #assigning component to crop if crop dominates
        if crop_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = CROP_ID

        #assigning component to weed if weed dominates
        elif weed_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = WEED_ID

        #keeping uncertain mixed components unchanged
        else:
            cleaned[component_pixels] = mask[component_pixels]

    #returning cleaned mask
    return cleaned


#predicting final mask
def predict_mask(image_path: Path, models):
    #reading device
    device = models["device"]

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
        model=models["cropweed_model"],
        processor=models["cropweed_processor"],
        image_path=image_path,
        device=device,
    )

    #creating final mask as background
    final_mask = np.full_like(vegetation_mask, fill_value=BACKGROUND_ID, dtype=np.uint8)

    #creating vegetation gate
    vegetation_pixels = vegetation_probs[VEG_VEGETATION_ID] >= VEGETATION_PROB_THRESHOLD

    #copying crop predictions inside vegetation
    final_mask[vegetation_pixels & (cropweed_stage_mask == CROP_ID)] = CROP_ID

    #copying weed predictions inside vegetation
    final_mask[vegetation_pixels & (cropweed_stage_mask == WEED_ID)] = WEED_ID

    #cleaning final mask
    final_mask = clean_mask_by_components(final_mask)

    #returning final mask
    return final_mask


#colorizing mask
def colorize_mask(mask):
    #creating empty color mask
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    #coloring crop pixels
    color_mask[mask == CROP_ID] = COLOR_CROP

    #coloring weed pixels
    color_mask[mask == WEED_ID] = COLOR_WEED

    #returning color mask
    return color_mask


#making mask overlay
def make_mask_overlay(image_bgr, mask):
    #colorizing mask
    color_mask = colorize_mask(mask)

    #creating foreground mask
    foreground = mask < BACKGROUND_ID

    #copying image
    overlay = image_bgr.copy()

    #returning original if empty
    if foreground.sum() == 0:
        return overlay

    #blending foreground pixels
    blended = (
        image_bgr[foreground].astype(np.float32) * 0.55
        + color_mask[foreground].astype(np.float32) * 0.45
    )

    #writing blended pixels
    overlay[foreground] = np.clip(blended, 0, 255).astype(np.uint8)

    #returning overlay
    return overlay


#finding connected components
def get_components(mask, class_id, min_area):
    #creating binary mask
    binary = (mask == class_id).astype(np.uint8)

    #running connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    #creating components list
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


#computing distance
def point_distance(a, b):
    #computing dx
    dx = float(a[0] - b[0])

    #computing dy
    dy = float(a[1] - b[1])

    #returning distance
    return math.sqrt(dx * dx + dy * dy)


#finding nearest crop
def nearest_crop_distance(point, crop_components):
    #handling no crops
    if not crop_components:
        return None, None

    #computing distances
    distances = [
        (component["component_id"], point_distance(point, component["centroid_xy"]))
        for component in crop_components
    ]

    #returning nearest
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

    #checking crop protection radius
    return distance_px >= CROP_PROTECTION_RADIUS_PX


#building action plan
def build_action_plan(image_id, image_path: Path, mask):
    #getting crop components
    crop_components = get_components(
        mask,
        class_id=CROP_ID,
        min_area=MIN_CROP_COMPONENT_AREA_PX,
    )

    #getting weed components
    weed_components = get_components(
        mask,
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

        #routing action
        if not safe:
            action["reason"] = "predicted weed target is inside crop protection radius"
            blocked_actions.append(action)
        elif risk == "medium":
            action["reason"] = "predicted weed target is near crop protection zone"
            caution_actions.append(action)
        else:
            action["reason"] = "predicted weed target is safely outside crop protection radius"
            safe_actions.append(action)

    #creating action plan
    action_plan = {
        "project": "AgriVLA",
        "mode": "api_inference",
        "model_mode": "two_stage_component_cleaned",
        "task": "crop_safe_precision_weeding",
        "instruction": "remove weeds while protecting crop plants",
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
        "parameters": {
            "vegetation_prob_threshold": VEGETATION_PROB_THRESHOLD,
            "component_cleanup": USE_COMPONENT_CLEANUP,
            "component_majority_threshold": COMPONENT_MAJORITY_THRESHOLD,
            "tool_radius_px": TOOL_RADIUS_PX,
            "crop_protection_radius_px": CROP_PROTECTION_RADIUS_PX,
        },
        "crop_protection_zones": crop_zones,
        "safe_actions": safe_actions,
        "caution_actions": caution_actions,
        "blocked_actions": blocked_actions,
    }

    #returning action plan
    return action_plan


#drawing text label
def draw_label(image, text, origin, color=COLOR_TEXT):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #setting font scale
    font_scale = 0.48

    #setting thickness
    thickness = 1

    #reading origin
    x, y = origin

    #getting text size
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    #drawing background rectangle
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
def make_action_overlay(image_bgr, action_plan):
    #copying image
    overlay = image_bgr.copy()

    #drawing crop zones
    for crop in action_plan["crop_protection_zones"]:
        #reading center
        center = tuple(crop["center_xy"])

        #drawing protection radius
        cv2.circle(overlay, center, CROP_PROTECTION_RADIUS_PX, COLOR_CROP_ZONE, 2)

        #drawing crop center
        cv2.circle(overlay, center, 5, COLOR_CROP_ZONE, -1)

    #drawing safe actions
    for action in action_plan["safe_actions"]:
        #reading point
        point = tuple(action["action_point_xy"])

        #drawing safe action
        cv2.circle(overlay, point, TOOL_RADIUS_PX, COLOR_SAFE, 2)
        cv2.circle(overlay, point, 6, COLOR_SAFE, -1)

    #drawing caution actions
    for action in action_plan["caution_actions"]:
        #reading point
        point = tuple(action["action_point_xy"])

        #drawing caution action
        cv2.circle(overlay, point, TOOL_RADIUS_PX, COLOR_CAUTION, 2)
        cv2.circle(overlay, point, 6, COLOR_CAUTION, -1)

    #drawing blocked actions
    for action in action_plan["blocked_actions"]:
        #reading point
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
            f"AgriVLA | crops={summary['num_crop_components']} "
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


#processing one uploaded image
def process_uploaded_image(image_path: Path, session_dir: Path) -> Dict[str, Any]:
    #loading models
    models = load_models_once()

    #reading image
    image_bgr = cv2.imread(str(image_path))

    #checking image readable
    if image_bgr is None:
        raise ValueError("uploaded file could not be read as an image")

    #creating image id
    image_id = image_path.stem

    #predicting mask
    pred_mask = predict_mask(image_path, models)

    #building action plan
    action_plan = build_action_plan(image_id, image_path, pred_mask)

    #creating output paths
    mask_overlay_path = session_dir / "mask_overlay.jpg"
    action_overlay_path = session_dir / "action_overlay.jpg"
    action_json_path = session_dir / "action_plan.json"

    #creating overlays
    mask_overlay = make_mask_overlay(image_bgr, pred_mask)
    action_overlay = make_action_overlay(image_bgr, action_plan)

    #saving overlays
    cv2.imwrite(str(mask_overlay_path), mask_overlay)
    cv2.imwrite(str(action_overlay_path), action_overlay)

    #adding output urls
    action_plan["outputs"] = {
        "mask_overlay_url": f"/outputs/{clean_path(mask_overlay_path.relative_to(API_OUTPUT_DIR))}",
        "action_overlay_url": f"/outputs/{clean_path(action_overlay_path.relative_to(API_OUTPUT_DIR))}",
        "action_plan_url": f"/outputs/{clean_path(action_json_path.relative_to(API_OUTPUT_DIR))}",
    }

    #writing action json
    with action_json_path.open("w", encoding="utf-8") as file:
        json.dump(action_plan, file, indent=2)

    #creating response
    response = {
        "ok": True,
        "image_id": image_id,
        "summary": action_plan["summary"],
        "outputs": action_plan["outputs"],
        "action_plan": action_plan,
    }

    #returning response
    return response


#creating startup event
@app.on_event("startup")
def startup_event():
    #creating output folders
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    #loading models once at startup
    load_models_once()


#health endpoint
@app.get("/health")
def health():
    #getting device
    device = MODEL_STATE["device"]

    #returning health
    return {
        "ok": True,
        "model_loaded": MODEL_STATE["loaded"],
        "device": str(device) if device is not None else None,
        "vegetation_model_dir": clean_path(VEGETATION_MODEL_DIR),
        "cropweed_model_dir": clean_path(CROPWEED_MODEL_DIR),
        "vegetation_prob_threshold": VEGETATION_PROB_THRESHOLD,
        "component_cleanup": USE_COMPONENT_CLEANUP,
    }


#predicting one uploaded image
@app.post("/predict/image")
async def predict_image_endpoint(file: UploadFile = File(...)):
    #validating content type
    if file.content_type is not None and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="uploaded file must be an image")

    #creating session id
    session_id = uuid.uuid4().hex[:12]

    #creating session folder
    session_dir = RESULT_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    #creating upload path
    suffix = Path(file.filename or "upload.jpg").suffix.lower()
    if suffix not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        suffix = ".jpg"

    #saving upload
    upload_path = session_dir / f"input{suffix}"
    content = await file.read()
    upload_path.write_bytes(content)

    #processing upload
    try:
        result = process_uploaded_image(upload_path, session_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    #adding input url
    result["outputs"]["input_url"] = f"/outputs/{clean_path(upload_path.relative_to(API_OUTPUT_DIR))}"

    #returning result
    return result


#serving generated outputs
@app.get("/outputs/{file_path:path}")
def get_output(file_path: str):
    #building full path
    full_path = API_OUTPUT_DIR / file_path

    #resolving safety
    try:
        resolved_base = API_OUTPUT_DIR.resolve()
        resolved_path = full_path.resolve()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="file not found")

    #checking path stays inside output dir
    if resolved_base not in resolved_path.parents and resolved_path != resolved_base:
        raise HTTPException(status_code=403, detail="invalid file path")

    #checking file exists
    if not resolved_path.exists() or not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="file not found")

    #returning file response
    return FileResponse(resolved_path)
