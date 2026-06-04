#importing os handling
import os

#setting huggingface warning flag
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

#importing argument parsing
import argparse

#importing json handling
import json

#importing random utilities
import random

#importing time handling
import time

#importing path handling
from pathlib import Path

#importing image tools
from PIL import Image, ImageEnhance, ImageFilter

#importing array handling
import numpy as np

#importing torch
import torch

#importing torch modules
import torch.nn as nn

#importing torch functional tools
import torch.nn.functional as F

#importing dataset and dataloader
from torch.utils.data import Dataset, DataLoader

#importing optimizer
from torch.optim import AdamW

#importing progress bar
from tqdm import tqdm

#importing transformers
from transformers import AutoImageProcessor
from transformers import SegformerForSemanticSegmentation


#setting paths
SPLIT_PATH = Path("data/processed/agrivla/splits/croporweed2_session_split.json")
REPORT_DIR = Path("data/processed/agrivla/reports")
BASE_MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"

#setting raw label ids from CropOrWeed2 masks
RAW_CROP_ID = 0
RAW_WEED_ID = 1
RAW_BACKGROUND_ID = 2

#setting ignore index
IGNORE_INDEX = 255

#setting reproducibility
RANDOM_SEED = 42

#setting default training config
DEFAULT_IMAGE_SIZE = 712
DEFAULT_BATCH_SIZE = 4
DEFAULT_EPOCHS = 8
DEFAULT_LR = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01
NUM_WORKERS = 0

#setting crop sampling config
FOREGROUND_CROP_PROB = 0.75
RANDOM_CROP_PROB = 0.25
MIN_FOREGROUND_PIXELS_FOR_CENTER = 10

#setting augmentation config
FLIP_PROB = 0.50
VERTICAL_FLIP_PROB = 0.15
ROTATE_PROB = 0.25
COLOR_AUG_PROB = 0.55
BLUR_PROB = 0.12
NOISE_PROB = 0.12

#setting dice epsilon
DICE_EPS = 1e-6


#setting random seeds
def set_seed(seed: int):
    #setting python seed
    random.seed(seed)

    #setting numpy seed
    np.random.seed(seed)

    #setting torch seed
    torch.manual_seed(seed)

    #setting cuda seed
    torch.cuda.manual_seed_all(seed)


#loading split file
def load_split(path: Path):
    #opening json file
    with path.open("r", encoding="utf-8") as file:
        #loading json data
        return json.load(file)


#checking checkpoint exists
def checkpoint_exists(path: Path):
    #checking config
    has_config = (path / "config.json").exists()

    #checking model weights
    has_model = (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()

    #returning status
    return has_config and has_model


#creating output dir for stage
def get_output_dir(stage: str):
    #returning vegetation model dir
    if stage == "vegetation":
        return Path("models/checkpoints/vegetation_b0")

    #returning cropweed model dir
    if stage == "cropweed":
        return Path("models/checkpoints/cropweed_b0")

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#creating report path for stage
def get_report_path(stage: str):
    #returning report path
    return REPORT_DIR / f"training_{stage}.json"


#getting stage labels
def get_stage_labels(stage: str):
    #handling vegetation model
    if stage == "vegetation":
        id2label = {
            0: "background",
            1: "vegetation",
        }

        label2id = {
            "background": 0,
            "vegetation": 1,
        }

        return 2, id2label, label2id

    #handling cropweed model
    if stage == "cropweed":
        id2label = {
            0: "crop",
            1: "weed",
        }

        label2id = {
            "crop": 0,
            "weed": 1,
        }

        return 2, id2label, label2id

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#creating target mask for stage
def convert_mask_for_stage(raw_mask, stage: str):
    #mapping unknown values to background
    raw_mask = raw_mask.copy()
    raw_mask[raw_mask > RAW_BACKGROUND_ID] = RAW_BACKGROUND_ID

    #creating vegetation target
    if stage == "vegetation":
        target = np.zeros_like(raw_mask, dtype=np.int64)
        target[raw_mask == RAW_CROP_ID] = 1
        target[raw_mask == RAW_WEED_ID] = 1
        target[raw_mask == RAW_BACKGROUND_ID] = 0
        return target

    #creating cropweed target with background ignored
    if stage == "cropweed":
        target = np.full_like(raw_mask, fill_value=IGNORE_INDEX, dtype=np.int64)
        target[raw_mask == RAW_CROP_ID] = 0
        target[raw_mask == RAW_WEED_ID] = 1
        return target

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#finding foreground pixels for crop sampling
def get_foreground_mask(raw_mask, stage: str):
    #using crop or weed pixels for vegetation stage
    if stage == "vegetation":
        return raw_mask < RAW_BACKGROUND_ID

    #using crop or weed pixels for cropweed stage
    if stage == "cropweed":
        return raw_mask < RAW_BACKGROUND_ID

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#cropping image and mask around a selected center
def crop_around_center(image, mask, center_x, center_y, crop_size):
    #reading image size
    width, height = image.size

    #clamping crop size
    crop_w = min(crop_size, width)
    crop_h = min(crop_size, height)

    #computing crop origin
    left = int(center_x - crop_w // 2)
    top = int(center_y - crop_h // 2)

    #clamping crop origin
    left = max(0, min(left, width - crop_w))
    top = max(0, min(top, height - crop_h))

    #computing crop bounds
    right = left + crop_w
    bottom = top + crop_h

    #cropping image
    image_crop = image.crop((left, top, right, bottom))

    #cropping mask
    mask_crop = mask.crop((left, top, right, bottom))

    #returning crops
    return image_crop, mask_crop


#applying foreground-biased crop
def foreground_biased_crop(image, mask, raw_mask_array, stage, crop_size):
    #getting foreground mask
    foreground = get_foreground_mask(raw_mask_array, stage)

    #getting foreground coordinates
    ys, xs = np.where(foreground)

    #checking enough foreground pixels
    if len(xs) >= MIN_FOREGROUND_PIXELS_FOR_CENTER and random.random() < FOREGROUND_CROP_PROB:
        #choosing foreground point
        index = random.randint(0, len(xs) - 1)

        #reading center
        center_x = int(xs[index])
        center_y = int(ys[index])

        #returning crop around foreground
        return crop_around_center(image, mask, center_x, center_y, crop_size)

    #doing random crop if image is larger than crop size
    if random.random() < RANDOM_CROP_PROB:
        #reading image size
        width, height = image.size

        #checking if crop possible
        if width > crop_size and height > crop_size:
            #choosing random origin
            left = random.randint(0, width - crop_size)
            top = random.randint(0, height - crop_size)

            #returning random crop
            return image.crop((left, top, left + crop_size, top + crop_size)), mask.crop((left, top, left + crop_size, top + crop_size))

    #returning original image and mask
    return image, mask


#applying geometric augmentations
def augment_geometry(image, mask):
    #random horizontal flip
    if random.random() < FLIP_PROB:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

    #random vertical flip
    if random.random() < VERTICAL_FLIP_PROB:
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
        mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

    #random small rotation
    if random.random() < ROTATE_PROB:
        angle = random.uniform(-12.0, 12.0)
        image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        mask = mask.rotate(angle, resample=Image.NEAREST, fillcolor=RAW_BACKGROUND_ID)

    #returning augmented pair
    return image, mask


#adding gaussian-like noise
def add_noise(image):
    #converting image to numpy
    arr = np.array(image).astype(np.float32)

    #creating noise
    noise = np.random.normal(loc=0.0, scale=random.uniform(2.0, 8.0), size=arr.shape)

    #adding noise
    arr = arr + noise

    #clipping values
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    #returning image
    return Image.fromarray(arr)


#applying color augmentations
def augment_color(image):
    #random brightness contrast saturation
    if random.random() < COLOR_AUG_PROB:
        brightness = random.uniform(0.75, 1.25)
        contrast = random.uniform(0.75, 1.25)
        color = random.uniform(0.80, 1.20)

        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        image = ImageEnhance.Color(image).enhance(color)

    #random blur
    if random.random() < BLUR_PROB:
        radius = random.uniform(0.2, 1.0)
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))

    #random noise
    if random.random() < NOISE_PROB:
        image = add_noise(image)

    #returning image
    return image


#creating dataset class
class TwoStageCropWeedDataset(Dataset):
    #initializing dataset
    def __init__(self, items, image_processor, stage, image_size, augment=False):
        #storing items
        self.items = items

        #storing image processor
        self.image_processor = image_processor

        #storing stage
        self.stage = stage

        #storing image size
        self.image_size = image_size

        #storing augmentation flag
        self.augment = augment

    #returning dataset length
    def __len__(self):
        #returning item count
        return len(self.items)

    #getting one item
    def __getitem__(self, idx):
        #reading item
        item = self.items[idx]

        #reading paths
        image_path = Path(item["image_path"])
        mask_path = Path(item["mask_path"])

        #opening image
        image = Image.open(image_path).convert("RGB")

        #opening raw mask
        raw_mask_image = Image.open(mask_path)

        #loading raw mask array before crop
        raw_mask_array = np.array(raw_mask_image, dtype=np.int64)
        raw_mask_array[raw_mask_array > RAW_BACKGROUND_ID] = RAW_BACKGROUND_ID

        #applying foreground-biased crop during training
        if self.augment:
            image, raw_mask_image = foreground_biased_crop(
                image=image,
                mask=raw_mask_image,
                raw_mask_array=raw_mask_array,
                stage=self.stage,
                crop_size=self.image_size,
            )

            #applying geometry augmentation
            image, raw_mask_image = augment_geometry(image, raw_mask_image)

            #applying color augmentation
            image = augment_color(image)

        #resizing image
        image = image.resize((self.image_size, self.image_size), resample=Image.BILINEAR)

        #resizing mask
        raw_mask_image = raw_mask_image.resize((self.image_size, self.image_size), resample=Image.NEAREST)

        #converting mask to array
        raw_mask = np.array(raw_mask_image, dtype=np.int64)
        raw_mask[raw_mask > RAW_BACKGROUND_ID] = RAW_BACKGROUND_ID

        #converting raw mask to target mask
        target_mask = convert_mask_for_stage(raw_mask, self.stage)

        #processing image
        encoded = self.image_processor(
            images=image,
            return_tensors="pt",
        )

        #removing batch dimension
        pixel_values = encoded["pixel_values"].squeeze(0)

        #creating label tensor
        labels = torch.tensor(target_mask, dtype=torch.long)

        #returning sample
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "image_id": item["image_id"],
        }


#creating weighted CE plus Dice loss
class WeightedCEDiceLoss(nn.Module):
    #initializing loss
    def __init__(self, class_weights, dice_classes, ce_weight, dice_weight, ignore_index=None):
        #initializing parent
        super().__init__()

        #registering class weights
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

        #storing dice classes
        self.dice_classes = dice_classes

        #storing ce weight
        self.ce_weight = ce_weight

        #storing dice weight
        self.dice_weight = dice_weight

        #storing ignore index
        self.ignore_index = ignore_index

    #computing dice loss
    def dice_loss(self, logits, labels):
        #computing probabilities
        probs = torch.softmax(logits, dim=1)

        #creating valid mask
        if self.ignore_index is not None:
            valid = labels != self.ignore_index
        else:
            valid = torch.ones_like(labels, dtype=torch.bool)

        #creating dice losses
        dice_losses = []

        #looping target classes
        for class_id in self.dice_classes:
            #getting predicted probabilities
            pred = probs[:, class_id, :, :]

            #creating target mask
            target = (labels == class_id).float()

            #masking invalid pixels
            pred = pred * valid.float()
            target = target * valid.float()

            #computing intersection
            intersection = (pred * target).sum(dim=(1, 2))

            #computing denominator
            denominator = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))

            #computing dice
            dice = (2.0 * intersection + DICE_EPS) / (denominator + DICE_EPS)

            #adding dice loss
            dice_losses.append(1.0 - dice)

        #returning mean dice loss
        return torch.stack(dice_losses, dim=0).mean()

    #forward pass
    def forward(self, logits, labels):
        #upsampling logits
        logits = F.interpolate(
            logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        #computing cross entropy
        ce = F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights.to(logits.device),
            ignore_index=self.ignore_index if self.ignore_index is not None else -100,
        )

        #computing dice
        dice = self.dice_loss(logits, labels)

        #combining loss
        loss = self.ce_weight * ce + self.dice_weight * dice

        #returning loss values
        return loss, ce.detach(), dice.detach()


#computing metrics
def compute_metrics_from_logits(logits, labels, id2label, ignore_index=None):
    #upsampling logits
    logits = F.interpolate(
        logits,
        size=labels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    #getting predictions
    preds = torch.argmax(logits, dim=1)

    #moving to cpu
    preds_np = preds.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    #creating metrics
    metrics = {}

    #creating class metric lists
    ious = []
    recalls = []
    precisions = []

    #looping classes
    for class_id, class_name in id2label.items():
        #creating valid mask
        if ignore_index is not None:
            valid_mask = labels_np != ignore_index
        else:
            valid_mask = np.ones_like(labels_np, dtype=bool)

        #creating pred and target masks
        pred_mask = (preds_np == class_id) & valid_mask
        target_mask = (labels_np == class_id) & valid_mask

        #computing intersection
        intersection = np.logical_and(pred_mask, target_mask).sum()

        #computing union
        union = np.logical_or(pred_mask, target_mask).sum()

        #computing target pixels
        target_pixels = target_mask.sum()

        #computing predicted pixels
        pred_pixels = pred_mask.sum()

        #computing iou
        iou = float(intersection / union) if union > 0 else None

        #computing recall
        recall = float(intersection / target_pixels) if target_pixels > 0 else None

        #computing precision
        precision = float(intersection / pred_pixels) if pred_pixels > 0 else None

        #saving metrics
        metrics[f"{class_name}_iou"] = iou
        metrics[f"{class_name}_recall"] = recall
        metrics[f"{class_name}_precision"] = precision
        metrics[f"{class_name}_target_pixels"] = int(target_pixels)
        metrics[f"{class_name}_pred_pixels"] = int(pred_pixels)

        #adding valid values
        if iou is not None:
            ious.append(iou)
        if recall is not None:
            recalls.append(recall)
        if precision is not None:
            precisions.append(precision)

    #saving mean metrics
    metrics["mean_iou"] = float(np.mean(ious)) if ious else 0.0
    metrics["mean_recall"] = float(np.mean(recalls)) if recalls else 0.0
    metrics["mean_precision"] = float(np.mean(precisions)) if precisions else 0.0

    #returning metrics
    return metrics


#updating metric totals
def update_metric_totals(metric_totals, metric_counts, batch_metrics):
    #looping metrics
    for key, value in batch_metrics.items():
        #skipping none
        if value is None:
            continue

        #adding value
        metric_totals[key] = metric_totals.get(key, 0.0) + float(value)

        #adding count
        metric_counts[key] = metric_counts.get(key, 0) + 1


#averaging metric totals
def average_metric_totals(metric_totals, metric_counts):
    #creating average dict
    averaged = {}

    #looping totals
    for key, total in metric_totals.items():
        #computing average
        averaged[key] = total / max(metric_counts.get(key, 1), 1)

    #returning averaged metrics
    return averaged


#training one epoch
def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    #setting train mode
    model.train()

    #initializing totals
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    steps = 0

    #looping batches
    for batch in tqdm(dataloader, desc="training"):
        #moving pixels
        pixel_values = batch["pixel_values"].to(device)

        #moving labels
        labels = batch["labels"].to(device)

        #zeroing gradients
        optimizer.zero_grad(set_to_none=True)

        #running model
        outputs = model(pixel_values=pixel_values)

        #computing loss
        loss, ce_loss, dice_loss = loss_fn(outputs.logits, labels)

        #backpropagating
        loss.backward()

        #clipping gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        #stepping optimizer
        optimizer.step()

        #updating totals
        total_loss += float(loss.item())
        total_ce += float(ce_loss.item())
        total_dice += float(dice_loss.item())
        steps += 1

    #returning losses
    return {
        "loss": total_loss / max(steps, 1),
        "ce_loss": total_ce / max(steps, 1),
        "dice_loss": total_dice / max(steps, 1),
    }


#evaluating model
def evaluate(model, dataloader, loss_fn, device, id2label, ignore_index):
    #setting eval mode
    model.eval()

    #initializing totals
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    steps = 0

    #creating metric accumulators
    metric_totals = {}
    metric_counts = {}

    #disabling gradients
    with torch.inference_mode():
        #looping batches
        for batch in tqdm(dataloader, desc="validating"):
            #moving pixels
            pixel_values = batch["pixel_values"].to(device)

            #moving labels
            labels = batch["labels"].to(device)

            #running model
            outputs = model(pixel_values=pixel_values)

            #computing loss
            loss, ce_loss, dice_loss = loss_fn(outputs.logits, labels)

            #updating losses
            total_loss += float(loss.item())
            total_ce += float(ce_loss.item())
            total_dice += float(dice_loss.item())
            steps += 1

            #computing metrics
            batch_metrics = compute_metrics_from_logits(
                logits=outputs.logits,
                labels=labels,
                id2label=id2label,
                ignore_index=ignore_index,
            )

            #updating metric totals
            update_metric_totals(metric_totals, metric_counts, batch_metrics)

    #averaging metrics
    metrics = average_metric_totals(metric_totals, metric_counts)

    #adding losses
    metrics["loss"] = total_loss / max(steps, 1)
    metrics["ce_loss"] = total_ce / max(steps, 1)
    metrics["dice_loss"] = total_dice / max(steps, 1)

    #returning metrics
    return metrics


#loading model and processor
def load_model_and_processor(output_dir, num_classes, id2label, label2id, resume):
    #choosing source
    if resume and checkpoint_exists(output_dir):
        model_source = str(output_dir)
        print(f"loading existing checkpoint: {model_source}")
    else:
        model_source = BASE_MODEL_NAME
        print(f"loading base model: {model_source}")

    #loading processor
    image_processor = AutoImageProcessor.from_pretrained(
        model_source,
        do_reduce_labels=False,
        use_fast=False,
    )

    #loading model
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_source,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    #returning model processor source
    return model, image_processor, model_source


#creating loss for stage
def build_loss(stage, device):
    #creating vegetation loss
    if stage == "vegetation":
        loss_fn = WeightedCEDiceLoss(
            class_weights=[0.75, 4.0],
            dice_classes=[1],
            ce_weight=0.65,
            dice_weight=0.35,
            ignore_index=None,
        ).to(device)

        return loss_fn

    #creating cropweed loss
    if stage == "cropweed":
        loss_fn = WeightedCEDiceLoss(
            class_weights=[6.0, 7.0],
            dice_classes=[0, 1],
            ce_weight=0.70,
            dice_weight=0.30,
            ignore_index=IGNORE_INDEX,
        ).to(device)

        return loss_fn

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#computing selection score
def compute_selection_score(stage, metrics):
    #selection for vegetation model
    if stage == "vegetation":
        vegetation_iou = float(metrics.get("vegetation_iou", 0.0))
        vegetation_recall = float(metrics.get("vegetation_recall", 0.0))
        vegetation_precision = float(metrics.get("vegetation_precision", 0.0))

        return (0.45 * vegetation_iou) + (0.35 * vegetation_recall) + (0.20 * vegetation_precision)

    #selection for cropweed model
    if stage == "cropweed":
        crop_iou = float(metrics.get("crop_iou", 0.0))
        crop_recall = float(metrics.get("crop_recall", 0.0))
        weed_iou = float(metrics.get("weed_iou", 0.0))
        weed_recall = float(metrics.get("weed_recall", 0.0))

        return (0.25 * crop_iou) + (0.25 * crop_recall) + (0.25 * weed_iou) + (0.25 * weed_recall)

    #raising invalid stage
    raise ValueError(f"unknown stage: {stage}")


#printing key metrics
def print_key_metrics(stage, train_losses, val_metrics, selection_score):
    #printing common losses
    print(f"train loss: {train_losses['loss']:.4f}")
    print(f"train ce loss: {train_losses['ce_loss']:.4f}")
    print(f"train dice loss: {train_losses['dice_loss']:.4f}")
    print(f"val loss: {val_metrics['loss']:.4f}")
    print(f"val mean iou: {val_metrics.get('mean_iou', 0.0):.4f}")

    #printing vegetation metrics
    if stage == "vegetation":
        print(f"val vegetation iou: {val_metrics.get('vegetation_iou')}")
        print(f"val vegetation recall: {val_metrics.get('vegetation_recall')}")
        print(f"val vegetation precision: {val_metrics.get('vegetation_precision')}")
        print(f"val background iou: {val_metrics.get('background_iou')}")

    #printing cropweed metrics
    if stage == "cropweed":
        print(f"val crop iou: {val_metrics.get('crop_iou')}")
        print(f"val crop recall: {val_metrics.get('crop_recall')}")
        print(f"val crop precision: {val_metrics.get('crop_precision')}")
        print(f"val weed iou: {val_metrics.get('weed_iou')}")
        print(f"val weed recall: {val_metrics.get('weed_recall')}")
        print(f"val weed precision: {val_metrics.get('weed_precision')}")

    #printing selection score
    print(f"selection score: {selection_score:.4f}")


#training selected stage
def train_stage(args):
    #setting seed
    set_seed(RANDOM_SEED)

    #getting labels
    num_classes, id2label, label2id = get_stage_labels(args.stage)

    #getting paths
    output_dir = get_output_dir(args.stage)
    report_path = get_report_path(args.stage)

    #creating folders
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    #choosing device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #printing device
    print(f"using device: {device}")
    print(f"stage: {args.stage}")

    #loading split
    split_data = load_split(SPLIT_PATH)

    #reading train and val
    train_items = split_data["splits"]["train"]
    val_items = split_data["splits"]["val"]

    #printing split sizes
    print(f"train images: {len(train_items)}")
    print(f"val images: {len(val_items)}")

    #loading model and processor
    model, image_processor, model_source = load_model_and_processor(
        output_dir=output_dir,
        num_classes=num_classes,
        id2label=id2label,
        label2id=label2id,
        resume=args.resume,
    )

    #moving model to device
    model.to(device)

    #creating datasets
    train_dataset = TwoStageCropWeedDataset(
        items=train_items,
        image_processor=image_processor,
        stage=args.stage,
        image_size=args.image_size,
        augment=True,
    )

    val_dataset = TwoStageCropWeedDataset(
        items=val_items,
        image_processor=image_processor,
        stage=args.stage,
        image_size=args.image_size,
        augment=False,
    )

    #creating dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    #creating optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    #creating loss function
    loss_fn = build_loss(args.stage, device)

    #setting ignore index
    ignore_index = IGNORE_INDEX if args.stage == "cropweed" else None

    #creating history
    history = {
        "project": "AgriVLA",
        "training_version": "two_stage_v0_7",
        "stage": args.stage,
        "model": "SegFormer-B0",
        "model_source": model_source,
        "output_dir": str(output_dir).replace("\\", "/"),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "random_seed": RANDOM_SEED,
        "train_images": len(train_items),
        "val_images": len(val_items),
        "foreground_crop_prob": FOREGROUND_CROP_PROB,
        "augmentations": {
            "horizontal_flip": FLIP_PROB,
            "vertical_flip": VERTICAL_FLIP_PROB,
            "small_rotation": ROTATE_PROB,
            "brightness_contrast_color": COLOR_AUG_PROB,
            "blur": BLUR_PROB,
            "noise": NOISE_PROB,
        },
        "id2label": id2label,
        "epochs_history": [],
    }

    #setting best tracking
    best_score = -1.0
    best_epoch = None
    start_time = time.time()

    #looping epochs
    for epoch in range(1, args.epochs + 1):
        #printing epoch header
        print()
        print(f"epoch {epoch}/{args.epochs}")

        #training one epoch
        train_losses = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )

        #validating
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            id2label=id2label,
            ignore_index=ignore_index,
        )

        #computing selection score
        selection_score = compute_selection_score(args.stage, val_metrics)

        #printing key metrics
        print_key_metrics(
            stage=args.stage,
            train_losses=train_losses,
            val_metrics=val_metrics,
            selection_score=selection_score,
        )

        #creating epoch record
        epoch_record = {
            "epoch": epoch,
            "train": train_losses,
            "val": val_metrics,
            "selection_score": selection_score,
        }

        #adding to history
        history["epochs_history"].append(epoch_record)

        #saving best model
        if selection_score > best_score:
            #updating best
            best_score = selection_score
            best_epoch = epoch

            #printing save message
            print("saving best model")

            #saving model and processor
            model.save_pretrained(output_dir)
            image_processor.save_pretrained(output_dir)

            #updating history
            history["best_epoch"] = best_epoch
            history["best_selection_score"] = best_score
            history["best_metrics"] = val_metrics

        #writing report after epoch
        with report_path.open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

    #adding final fields
    history["training_time_sec"] = time.time() - start_time
    history["best_epoch"] = best_epoch
    history["best_selection_score"] = best_score

    #writing final report
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    #printing complete
    print()
    print("training complete")
    print(f"stage: {args.stage}")
    print(f"best epoch: {best_epoch}")
    print(f"best selection score: {best_score:.4f}")
    print(f"model saved to: {output_dir}")
    print(f"report saved to: {report_path}")


#parsing arguments
def parse_args():
    #creating parser
    parser = argparse.ArgumentParser(description="Train AgriVLA two-stage SegFormer models.")

    #adding stage argument
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["vegetation", "cropweed"],
        help="Training stage: vegetation or cropweed.",
    )

    #adding epochs argument
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs.",
    )

    #adding image size argument
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Training image size.",
    )

    #adding batch size argument
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size.",
    )

    #adding learning rate argument
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="Learning rate.",
    )

    #adding weight decay argument
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help="Weight decay.",
    )

    #adding resume flag
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint for this stage.",
    )

    #returning parsed args
    return parser.parse_args()


#main function
def main():
    #parsing args
    args = parse_args()

    #training stage
    train_stage(args)


#if running directly
if __name__ == "__main__":
    #running main
    main()