#importing os environment handling
import os

#disabling huggingface symlink warning
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

#importing json handling
import json

#importing path handling
from pathlib import Path

#importing image handling
from PIL import Image

#importing cv2
import cv2

#importing numpy
import numpy as np

#importing torch
import torch

#importing progress bar
from tqdm import tqdm

#importing transformers
from transformers import AutoImageProcessor
from transformers import SegformerForSemanticSegmentation


#setting paths
VEGETATION_MODEL_DIR = Path("models/checkpoints/vegetation_b0")
CROPWEED_MODEL_DIR = Path("models/checkpoints/cropweed_b0")
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
OUTPUT_DIR = Path("data/processed/agrivla/predictions/segformer_b0_cropweed_v0_2")

#setting image size used during training
IMAGE_SIZE = 384

#setting final mask labels
CROP_ID = 0
WEED_ID = 1
BACKGROUND_ID = 2

#setting stage labels
VEG_BACKGROUND_ID = 0
VEG_VEGETATION_ID = 1

#setting vegetation probability threshold for permissive gate
VEGETATION_PROB_THRESHOLD = 0.35

#setting component cleanup parameters
USE_COMPONENT_CLEANUP = True
MIN_FOREGROUND_COMPONENT_AREA_PX = 20
COMPONENT_MAJORITY_THRESHOLD = 0.60

#setting labels
ID2LABEL = {
    0: "crop",
    1: "weed",
    2: "background",
}

#setting colors in bgr
COLOR_CROP = np.array([0, 180, 0], dtype=np.uint8)
COLOR_WEED = np.array([0, 0, 255], dtype=np.uint8)
COLOR_BACKGROUND = np.array([0, 0, 0], dtype=np.uint8)


#loading split file
def load_split(path: Path):
    #opening split file
    with path.open("r", encoding="utf-8") as file:
        #loading json
        return json.load(file)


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

    #returning loaded model and processor
    return model, processor


#loading two-stage models
def load_two_stage_models(device):
    #loading vegetation model
    vegetation_model, vegetation_processor = load_segformer_model(VEGETATION_MODEL_DIR, device)

    #loading cropweed model
    cropweed_model, cropweed_processor = load_segformer_model(CROPWEED_MODEL_DIR, device)

    #returning models
    return {
        "vegetation_model": vegetation_model,
        "vegetation_processor": vegetation_processor,
        "cropweed_model": cropweed_model,
        "cropweed_processor": cropweed_processor,
    }


#running one segformer prediction
def predict_stage_mask(model, processor, image_path, device, return_probs=False):
    #opening image
    image = Image.open(image_path).convert("RGB")

    #reading original size
    original_width, original_height = image.size

    #resizing image to training size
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

    #upsampling logits to training image size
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

    #resizing prediction back to original size
    pred_original = cv2.resize(
        pred_small,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    #returning prediction only if probabilities not needed
    if not return_probs:
        return pred_original

    #getting probability map
    prob_small = probs[0].detach().cpu().numpy().astype(np.float32)

    #resizing each probability channel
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

        #computing crop/weed ratios
        crop_ratio = crop_count / total
        weed_ratio = weed_count / total

        #assigning component to crop if crop clearly dominates
        if crop_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = CROP_ID

        #assigning component to weed if weed clearly dominates
        elif weed_ratio >= COMPONENT_MAJORITY_THRESHOLD:
            cleaned[component_pixels] = WEED_ID

        #keeping mixed uncertain components unchanged
        else:
            cleaned[component_pixels] = mask[component_pixels]

    #returning cleaned mask
    return cleaned


#predicting final two-stage crop/weed/background mask
def predict_image(models, image_path, device):
    #predicting vegetation mask and probabilities
    vegetation_mask, vegetation_probs = predict_stage_mask(
        model=models["vegetation_model"],
        processor=models["vegetation_processor"],
        image_path=image_path,
        device=device,
        return_probs=True,
    )

    #predicting cropweed mask
    cropweed_mask = predict_stage_mask(
        model=models["cropweed_model"],
        processor=models["cropweed_processor"],
        image_path=image_path,
        device=device,
    )

    #creating final mask as all background
    final_mask = np.full_like(vegetation_mask, fill_value=BACKGROUND_ID, dtype=np.uint8)

    #creating permissive vegetation gate
    vegetation_pixels = vegetation_probs[VEG_VEGETATION_ID] >= VEGETATION_PROB_THRESHOLD

    #copying cropweed predictions only inside vegetation
    final_mask[vegetation_pixels & (cropweed_mask == CROP_ID)] = CROP_ID
    final_mask[vegetation_pixels & (cropweed_mask == WEED_ID)] = WEED_ID

    #cleaning component-level crop/weed speckling
    final_mask = clean_mask_by_components(final_mask)

    #returning final and stage masks
    return final_mask, vegetation_mask, cropweed_mask


#colorizing predicted or gt mask
def colorize_mask(mask):
    #creating color image
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    #coloring crop
    color[mask == CROP_ID] = COLOR_CROP

    #coloring weed
    color[mask == WEED_ID] = COLOR_WEED

    #returning color mask
    return color


#making overlay image
def make_overlay(image_bgr, mask):
    #colorizing mask
    color_mask = colorize_mask(mask)

    #creating foreground mask
    foreground = mask < BACKGROUND_ID

    #copying image
    overlay = image_bgr.copy()

    #returning original image if no foreground was predicted
    if foreground.sum() == 0:
        return overlay

    #blending foreground pixels manually
    blended_pixels = (
        image_bgr[foreground].astype(np.float32) * 0.55
        + color_mask[foreground].astype(np.float32) * 0.45
    )

    #writing blended pixels
    overlay[foreground] = np.clip(blended_pixels, 0, 255).astype(np.uint8)

    #returning overlay
    return overlay


#drawing legend on image
def draw_legend(image, image_id, split_name):
    #setting font
    font = cv2.FONT_HERSHEY_SIMPLEX

    #drawing background
    cv2.rectangle(image, (5, 5), (680, 82), (0, 0, 0), -1)

    #writing image id
    cv2.putText(
        image,
        f"{split_name} | {image_id} | two-stage cleaned",
        (12, 25),
        font,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    #drawing crop legend
    cv2.circle(image, (20, 52), 7, tuple(COLOR_CROP.tolist()), -1)
    cv2.putText(image, "Pred crop", (35, 57), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    #drawing weed legend
    cv2.circle(image, (145, 52), 7, tuple(COLOR_WEED.tolist()), -1)
    cv2.putText(image, "Pred weed", (160, 57), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)


#normalizing ground truth mask
def normalize_mask(mask):
    #copying mask
    clean = mask.copy()

    #mapping unknown classes to background
    clean[clean > BACKGROUND_ID] = BACKGROUND_ID

    #returning clean mask
    return clean


#computing metrics for one predicted mask
def compute_mask_metrics(pred_mask, gt_mask):
    #creating metrics
    metrics = {}

    #looping labels
    for class_id, class_name in ID2LABEL.items():
        #creating predicted class mask
        pred = pred_mask == class_id

        #creating gt class mask
        gt = gt_mask == class_id

        #computing intersection
        intersection = np.logical_and(pred, gt).sum()

        #computing union
        union = np.logical_or(pred, gt).sum()

        #computing gt pixels
        gt_pixels = gt.sum()

        #computing pred pixels
        pred_pixels = pred.sum()

        #computing iou
        iou = float(intersection / union) if union > 0 else None

        #computing recall
        recall = float(intersection / gt_pixels) if gt_pixels > 0 else None

        #computing precision
        precision = float(intersection / pred_pixels) if pred_pixels > 0 else None

        #storing metrics
        metrics[f"{class_name}_iou"] = iou
        metrics[f"{class_name}_recall"] = recall
        metrics[f"{class_name}_precision"] = precision
        metrics[f"{class_name}_gt_pixels"] = int(gt_pixels)
        metrics[f"{class_name}_pred_pixels"] = int(pred_pixels)

    #creating valid ious
    valid_ious = [
        value
        for key, value in metrics.items()
        if key.endswith("_iou") and value is not None
    ]

    #computing mean iou
    metrics["mean_iou"] = float(np.mean(valid_ious)) if valid_ious else 0.0

    #returning metrics
    return metrics


#accumulating metrics
def update_metric_totals(metric_totals, metric_counts, metrics):
    #looping metrics
    for key, value in metrics.items():
        #skipping none values
        if value is None:
            continue

        #adding metric
        metric_totals[key] = metric_totals.get(key, 0.0) + float(value)

        #counting metric
        metric_counts[key] = metric_counts.get(key, 0) + 1


#averaging metrics
def average_metrics(metric_totals, metric_counts):
    #creating averaged metrics
    averaged = {}

    #looping metric totals
    for key, total in metric_totals.items():
        #averaging
        averaged[key] = total / max(metric_counts.get(key, 1), 1)

    #returning averaged metrics
    return averaged


#processing one split
def process_split(split_name, items, models, device):
    #creating output dirs
    split_output_dir = OUTPUT_DIR / split_name
    mask_dir = split_output_dir / "masks"
    vegetation_mask_dir = split_output_dir / "vegetation_masks"
    cropweed_stage_dir = split_output_dir / "cropweed_stage_masks"
    overlay_dir = split_output_dir / "overlays"
    side_by_side_dir = split_output_dir / "side_by_side"

    #making dirs
    mask_dir.mkdir(parents=True, exist_ok=True)
    vegetation_mask_dir.mkdir(parents=True, exist_ok=True)
    cropweed_stage_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    side_by_side_dir.mkdir(parents=True, exist_ok=True)

    #creating results
    results = []

    #creating metric accumulators
    metric_totals = {}
    metric_counts = {}

    #processing items
    for item in tqdm(items, desc=f"predicting {split_name}"):
        #reading ids and paths
        image_id = item["image_id"]
        image_path = Path(item["image_path"])
        mask_path = Path(item["mask_path"])

        #loading image bgr
        image_bgr = cv2.imread(str(image_path))

        #loading gt mask
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        #skipping bad item
        if image_bgr is None or gt_mask is None:
            continue

        #normalizing gt
        gt_mask = normalize_mask(gt_mask)

        #predicting final mask and stage masks
        pred_mask, vegetation_mask, cropweed_stage_mask = predict_image(models, image_path, device)

        #resizing gt if needed
        if gt_mask.shape[:2] != pred_mask.shape[:2]:
            gt_mask = cv2.resize(
                gt_mask,
                (pred_mask.shape[1], pred_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        #computing metrics
        metrics = compute_mask_metrics(pred_mask, gt_mask)

        #updating totals
        update_metric_totals(metric_totals, metric_counts, metrics)

        #saving predicted mask
        pred_mask_path = mask_dir / f"{image_id}.png"
        cv2.imwrite(str(pred_mask_path), pred_mask)

        #saving stage masks for debugging
        vegetation_mask_path = vegetation_mask_dir / f"{image_id}.png"
        cv2.imwrite(str(vegetation_mask_path), vegetation_mask)

        cropweed_stage_path = cropweed_stage_dir / f"{image_id}.png"
        cv2.imwrite(str(cropweed_stage_path), cropweed_stage_mask)

        #creating overlay
        overlay = make_overlay(image_bgr, pred_mask)

        #drawing legend
        draw_legend(overlay, image_id, split_name)

        #saving overlay
        overlay_path = overlay_dir / f"{image_id}.jpg"
        cv2.imwrite(str(overlay_path), overlay)

        #creating gt overlay
        gt_overlay = make_overlay(image_bgr, gt_mask)
        draw_legend(gt_overlay, f"{image_id} GT", split_name)

        #creating side by side
        side_by_side = cv2.hconcat([overlay, gt_overlay])

        #saving side by side
        side_by_side_path = side_by_side_dir / f"{image_id}.jpg"
        cv2.imwrite(str(side_by_side_path), side_by_side)

        #creating result record
        result = {
            "image_id": image_id,
            "image_path": str(image_path).replace("\\", "/"),
            "gt_mask_path": str(mask_path).replace("\\", "/"),
            "pred_mask_path": str(pred_mask_path).replace("\\", "/"),
            "vegetation_mask_path": str(vegetation_mask_path).replace("\\", "/"),
            "cropweed_stage_mask_path": str(cropweed_stage_path).replace("\\", "/"),
            "overlay_path": str(overlay_path).replace("\\", "/"),
            "side_by_side_path": str(side_by_side_path).replace("\\", "/"),
            "metrics": metrics,
        }

        #adding result
        results.append(result)

    #averaging metrics
    split_metrics = average_metrics(metric_totals, metric_counts)

    #writing split results
    results_path = split_output_dir / "prediction_results.json"
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "split": split_name,
                "num_images": len(results),
                "metrics": split_metrics,
                "component_cleanup": {
                    "enabled": USE_COMPONENT_CLEANUP,
                    "min_foreground_component_area_px": MIN_FOREGROUND_COMPONENT_AREA_PX,
                    "component_majority_threshold": COMPONENT_MAJORITY_THRESHOLD,
                },
                "results": results,
            },
            file,
            indent=2,
        )

    #returning summary
    return {
        "split": split_name,
        "num_images": len(results),
        "metrics": split_metrics,
        "results_path": str(results_path).replace("\\", "/"),
    }


#main prediction function
def predict_all():
    #creating output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #choosing device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #printing device
    print(f"using device: {device}")
    print("using two-stage prediction with component cleanup")
    print(f"vegetation model: {VEGETATION_MODEL_DIR}")
    print(f"cropweed model: {CROPWEED_MODEL_DIR}")
    print(f"vegetation threshold: {VEGETATION_PROB_THRESHOLD}")
    print(f"component cleanup: {USE_COMPONENT_CLEANUP}")

    #loading split
    split_data = load_split(SPLIT_PATH)

    #loading two-stage models
    models = load_two_stage_models(device)

    #creating summaries
    summaries = []

    #processing val and test
    for split_name in ["val", "test"]:
        #reading split items
        items = split_data["splits"][split_name]

        #processing split
        summary = process_split(
            split_name=split_name,
            items=items,
            models=models,
            device=device,
        )

        #storing summary
        summaries.append(summary)

    #writing overall summary
    summary_path = OUTPUT_DIR / "prediction_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "project": "AgriVLA",
                "version": "two_stage_v0_7_component_cleaned",
                "vegetation_model_dir": str(VEGETATION_MODEL_DIR).replace("\\", "/"),
                "cropweed_model_dir": str(CROPWEED_MODEL_DIR).replace("\\", "/"),
                "image_size": IMAGE_SIZE,
                "vegetation_prob_threshold": VEGETATION_PROB_THRESHOLD,
                "component_cleanup": {
                    "enabled": USE_COMPONENT_CLEANUP,
                    "min_foreground_component_area_px": MIN_FOREGROUND_COMPONENT_AREA_PX,
                    "component_majority_threshold": COMPONENT_MAJORITY_THRESHOLD,
                },
                "splits": summaries,
            },
            file,
            indent=2,
        )

    #printing summary
    print()
    print("prediction complete")
    print(f"output: {OUTPUT_DIR}")
    print(f"summary: {summary_path}")

    #printing split metrics
    for summary in summaries:
        print()
        print(summary["split"])
        print(f"  images: {summary['num_images']}")
        print(f"  mean iou: {summary['metrics'].get('mean_iou')}")
        print(f"  crop iou: {summary['metrics'].get('crop_iou')}")
        print(f"  crop recall: {summary['metrics'].get('crop_recall')}")
        print(f"  weed iou: {summary['metrics'].get('weed_iou')}")
        print(f"  weed recall: {summary['metrics'].get('weed_recall')}")
        print(f"  background iou: {summary['metrics'].get('background_iou')}")


#if running directly
if __name__ == "__main__":
    #running prediction
    predict_all()
