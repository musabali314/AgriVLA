# AgriVLA

**AgriVLA** is a vision-language-action style precision weeding system for agriculture. It turns crop-field images into **crop-safe robot action maps**: where to act, what to avoid, and why.

The project is not just crop/weed segmentation. The main goal is to move from visual perception to **action-ready outputs** for robotic or assisted precision agriculture.

---

## Core Idea

A farmer, researcher, or robot operator provides a field image or a folder of field images and gives an instruction such as:

```text
Remove weeds while protecting crop plants.
```

AgriVLA outputs:

```text
crop protection zones
weed action targets
safe / caution / blocked actions
risk-aware action points
mask overlays
action-map overlays
structured JSON action plans
```

The planned final system is:

```text
React/Vite frontend
→ FastAPI backend
→ local/GPU SegFormer inference
→ crop-safe action-map JSON
→ visual action overlay
```

The web frontend can be deployed on Vercel, while the model backend can run locally, on a lab GPU machine, or on a GPU cloud server.

---

## Why This Project Exists

Most computer vision demos stop at:

```text
bounding boxes
segmentation masks
class labels
```

AgriVLA goes further:

```text
image
→ crop/weed perception
→ crop protection logic
→ weed intervention points
→ safe/caution/blocked action map
→ robot/farmer-readable output
```

This makes it closer to a practical **vision-language-action** system than a generic crop/weed classifier.

---

## Current Status

### Completed

- Selected **CropAndWeed** as the main dataset.
- Downloaded a usable 2,000-image subset.
- Organized raw images, bounding boxes, semantic masks, and mapped label variants.
- Mapped original CropAndWeed labels into:
  - `CropOrWeed2`
  - `CropsOrWeed9`
- Created a session-level train/validation/test split to reduce leakage.
- Built dataset inspection and visualization utilities.
- Built ground-truth action maps from CropOrWeed2 annotations.
- Built a learned SegFormer-B0 crop/weed/background segmentation baseline.
- Diagnosed class imbalance and prediction failure modes.
- Trained multiple loss-weighting strategies.
- Selected the current best SegFormer-B0 model based on downstream action-map performance.
- Built predicted action maps from model outputs.
- Built action-level evaluation against ground-truth crop/weed action targets.
- Built a first demo inference entry point through `src/app/infer.py`.
- Cleaned and simplified the project script names.

---

## Current Best Model

The current best model is a **SegFormer-B0** segmentation model trained with a softer weighted CE + Dice objective.

Current checkpoint:

```text
models/checkpoints/segformer_b0/
```

Training objective:

```text
weighted cross entropy + foreground dice loss
```

Current balanced weights:

```text
crop weight:       4.0
weed weight:       8.0
background weight: 0.5

CE loss weight:    0.60
Dice loss weight:  0.40
```

The goal of this model was to keep the high weed recall of the aggressive weighted model while reducing false positives.

---

## Current Best Action-Level Result

The best result so far is from the softer weighted SegFormer-B0 model using direct connected-component action generation.

Test-set action evaluation:

```text
action precision: 49.79%
action recall:    66.46%
action F1:        56.93%
type accuracy:    93.63%
mean distance:    11.38 px
```

Interpretation:

```text
The model still produces false positives, but it recovers many more actionable weed points than the original CE-only baseline.
When a predicted action matches a ground-truth action, the safe/caution/blocked type is usually correct.
Matched action points are localized closely to ground-truth weed action points.
```

---

## Dataset

Main dataset:

```text
CropAndWeed
```

Used variants:

```text
CropAndWeed    original fine-grained labels
CropOrWeed2    crop / weed mapping
CropsOrWeed9   major crop groups + weed mapping
```

Current subset:

```text
images: 2000
usable CropOrWeed2 records: 1737
train images: 1259
validation images: 227
test images: 251
sessions: 176
```

Split strategy:

```text
session-level split
```

Reason:

```text
Images from the same recording session can be visually similar.
Splitting by session reduces near-duplicate leakage between train, validation, and test.
```

---

## Dataset Diagnostics

A major finding is that the dataset is extremely imbalanced.

Typical ground-truth pixel distribution:

```text
background / soil: ~99%
crop pixels:       often <1%
weed pixels:       often <0.1%
```

Diagnostics from validation/test showed:

```text
validation median weed pixels: ~0.124%
test median weed pixels:       ~0.071%

validation median background pixels: ~99.00%
test median background pixels:       ~98.86%
```

This explains why the model can easily learn background and why weed/crop recall needs explicit handling.

---

## Model History

### Original CE SegFormer-B0

Initial model:

```text
SegFormer-B0
3 classes: crop / weed / background
standard cross entropy
384 px training size
```

Behavior:

```text
good background segmentation
reasonable crop detection
weak weed recall
conservative action maps
```

Approximate best validation performance:

```text
mean IoU: ~0.5927
crop IoU: ~0.4055
weed IoU: ~0.3266
background IoU: ~0.9901
```

Action-level behavior:

```text
higher precision
lower recall
missed many weed action points
```

---

### Aggressive Weighted CE + Dice

Changed loss to emphasize weed recall heavily:

```text
crop weight:       4.0
weed weight:       12.0
background weight: 0.35
```

Behavior:

```text
very high weed recall
too many weed false positives
some crop/weed confusion
some crop areas classified as weed
```

Action-level test result:

```text
precision: 45.89%
recall:    66.22%
F1:        54.21%
type acc:  93.86%
distance:  11.76 px
```

Conclusion:

```text
Better than the original CE model for action recall, but too aggressive visually and too noisy.
```

---

### Softer Weighted CE + Dice

Current best model.

Changed loss to balance recall and precision:

```text
crop weight:       4.0
weed weight:       8.0
background weight: 0.5

CE loss weight:    0.60
Dice loss weight:  0.40
```

Behavior:

```text
keeps high action recall
improves precision over aggressive weighted model
slightly improves action F1
still has some crop/background and crop/weed confusion
```

Current best action-level test result:

```text
precision: 49.79%
recall:    66.46%
F1:        56.93%
type acc:  93.63%
distance:  11.38 px
```

Conclusion:

```text
This is the current best checkpoint and should be frozen before moving to the next research upgrade.
```

---

## Why SegFormer?

SegFormer is used because:

```text
it is a modern semantic segmentation architecture
it directly uses pixel-level ground truth
it is lightweight enough for local GPU training
it has pretrained weights
it works well with limited data compared to training a CNN from scratch
it produces dense masks needed for action-map generation
```

YOLO-style object detection is not the main path because:

```text
the dataset provides pixel-level masks
bounding boxes would discard useful annotation detail
the project needs action geometry, not just detection
```

A custom CNN from scratch is not the next best step because:

```text
it would require more architecture experimentation
it would likely need more compute and longer training
it may be weaker than pretrained modern segmentation baselines
```

---

## Known Limitation of Current Single-Stage Model

The current SegFormer model solves everything in one step:

```text
soil/background vs plant
crop vs weed
tiny weed recall
crop protection
```

This creates failure modes:

```text
crop classified as background
crop classified as weed
weed over-detection
small weeds missed
noisy plant boundaries
```

The model can recover many action points, but the crop protection zones are not always visually reliable enough for a polished product demo.

---

## Next Research Direction: Two-Stage Plant-First Pipeline

The next serious model improvement is a **two-stage system**.

### Stage 1 — Vegetation vs Background

Train a binary SegFormer model:

```text
classes:
  vegetation
  background / soil
```

Derived labels:

```text
crop or weed pixels → vegetation
background pixels   → background
```

Goal:

```text
find all plant pixels reliably
reduce crop disappearing into background
create a strong plant mask
```

### Stage 2 — Crop vs Weed Inside Vegetation

Train a second model or second head:

```text
classes:
  crop
  weed
```

Input:

```text
image
vegetation-heavy crops
or masked vegetation regions
```

Goal:

```text
classify plant pixels without making the model fight 99% background
reduce crop/weed confusion
improve crop protection zones
```

### Combined Output

Final prediction:

```text
vegetation mask
∩ crop/weed classifier output
→ crop mask
→ weed mask
→ crop protection zones
→ weed action points
→ safe/caution/blocked action map
```

Why this is better:

```text
the first model learns plant-vs-soil robustly
the second model focuses only on crop-vs-weed distinction
background imbalance becomes much less destructive
crop protection should improve
```

---

## Augmentation Plan

The next training improvements should not only be loss weights. The most important improvement is **foreground-biased sampling**.

Planned augmentations:

```text
random crop / zoom
foreground-biased crops around plant pixels
brightness and contrast jitter
shadow / exposure simulation
horizontal and vertical flips
small rotations
mild blur/noise
class-balanced sampling
```

Important change:

```text
Do not always resize the full image to 384.
Sometimes crop around vegetation so crop/weed pixels occupy more of the training image.
```

Expected benefit:

```text
better crop recall
better weed recall
less background dominance
cleaner vegetation boundaries
```

---

## Version Plan

### v0.1 — Dataset Setup and Ground-Truth Action Maps

**Status:** Complete

Goal:

```text
turn dataset annotations into ideal crop-safe action maps
```

Completed:

```text
downloaded CropAndWeed subset
mapped labels into CropOrWeed2 and CropsOrWeed9
created manifest
created session-level split
generated ground-truth action plans
generated crop protection zones from GT crop stems
generated weed action points from GT weed stems
created safe/caution/blocked labels
```

Core idea:

```text
GT bboxes and stem points define the ideal action map.
This gives us a benchmark for later predicted action maps.
```

---

### v0.2 — Single-Stage SegFormer Segmentation

**Status:** Complete

Goal:

```text
train a model that predicts crop/weed/background masks without using GT at inference time
```

Completed:

```text
trained SegFormer-B0
ran prediction on validation and test sets
generated predicted masks
generated mask overlays
ran diagnostics on class imbalance
tested CE-only, aggressive weighted, and softer weighted loss variants
selected current best model
```

Current best checkpoint:

```text
models/checkpoints/segformer_b0/
```

Current best strategy:

```text
soft weighted CE + foreground Dice
```

---

### v0.3 — Predicted Action Maps

**Status:** Complete

Goal:

```text
turn predicted masks into crop-safe action maps
```

Completed:

```text
converted predicted crop/weed masks into connected components
created predicted crop protection zones
created predicted weed action points
classified actions as safe/caution/blocked
saved predicted action-map JSON files
saved action-map overlays
evaluated predicted action maps against GT action targets
```

Current best test result:

```text
precision: 49.79%
recall:    66.46%
F1:        56.93%
type acc:  93.63%
distance:  11.38 px
```

---

### v0.4 — Demo Inference Pipeline

**Status:** In progress

Goal:

```text
run AgriVLA on a single image or folder without dataset labels
```

Current script:

```text
src/app/infer.py
```

Planned/implemented output format:

```text
outputs/demo/
├── masks/
├── mask_overlays/
├── action_maps/
├── action_overlays/
└── session_summary.json
```

Purpose:

```text
make the model usable outside the training/evaluation scripts
prepare logic for FastAPI integration
prepare artifacts for React/Vite frontend
```

---

### v0.5 — FastAPI Backend

**Status:** Planned

Goal:

```text
wrap inference into a backend service
```

Planned endpoints:

```text
GET  /health
POST /predict/image
POST /predict/batch
GET  /outputs/{file}
```

Backend responsibilities:

```text
accept uploaded image
run model inference
generate mask
generate action map
return JSON action plan
return overlay image path
serve generated files
```

Expected backend output:

```json
{
  "image_id": "example",
  "summary": {
    "num_crop_components": 4,
    "num_weed_components": 12,
    "num_safe_actions": 9,
    "num_caution_actions": 2,
    "num_blocked_actions": 1
  },
  "outputs": {
    "mask_overlay": "...",
    "action_overlay": "...",
    "action_json": "..."
  }
}
```

---

### v0.6 — React/Vite Frontend

**Status:** Planned

Goal:

```text
make AgriVLA usable as a clean web demo
```

Frontend features:

```text
image upload
batch upload
model status card
mask overlay viewer
action-map overlay viewer
safe/caution/blocked action counts
JSON action-plan viewer
download report button
toggle crop zones / safe / caution / blocked
```

Deployment:

```text
frontend: Vercel
backend: local GPU / lab GPU / cloud GPU
```

---

### v0.7 — Two-Stage Plant-First Model

**Status:** Planned research upgrade

Goal:

```text
improve crop protection reliability and reduce crop-background/crop-weed confusion
```

Architecture:

```text
Stage 1:
  vegetation vs background SegFormer

Stage 2:
  crop vs weed SegFormer or crop/weed classifier inside vegetation

Final:
  combine outputs into crop/weed masks
  generate action maps
  compare against current best single-stage model
```

Expected improvement:

```text
higher crop recall
cleaner crop protection zones
less crop classified as weed
better product demo quality
```

---

### v0.8 — Foundation Model Baselines

**Status:** Planned

Goal:

```text
compare specialized trained model against foundation-model pipelines
```

Candidate models:

```text
SAM / SAM2
GroundingDINO
Florence-2
CLIP-style image-text filtering
```

Purpose:

```text
test whether foundation models can produce crop-safe action maps without task-specific training
evaluate segmentation quality and action-map quality
compare zero-shot/few-shot approach against trained SegFormer
```

Expected result:

```text
foundation models may help with interactive masks or prompting
but are unlikely to beat a specialized crop/weed model without task-specific adaptation
```

---

### v0.9 — RGB-D / Multisensor Extension

**Status:** Planned

Goal:

```text
move from pixel-level diagnosis to geometry-aware action planning
```

Possible dataset:

```text
WE3DS or another RGB-D agricultural dataset
```

Planned outputs:

```text
depth-aware crop protection zones
3D action points
reachability-aware weed targets
occlusion-aware action filtering
```

This stage is where camera projection, depth, calibration, and 3D points become relevant.

---

### v1.0 — Product-Ready AgriVLA Demo

**Status:** Planned

Goal:

```text
complete polished portfolio-ready system
```

Final system:

```text
trained segmentation model
action-map generator
FastAPI backend
React/Vite frontend
downloadable reports
clean README
screenshots
demo video
Docker setup
```

Portfolio positioning:

```text
multimodal agriculture perception
semantic segmentation
action-oriented computer vision
robot-safe decision support
VLA-style image-to-action pipeline
```

---

## Current Project Directory

Current high-level structure:

```text
AgriVLA/
├── configs/
├── data/
├── models/
├── notebooks/
├── outputs/
└── src/
```

Current data structure:

```text
data/
├── raw/
│   └── cropandweed/
│       ├── archives/
│       ├── images/
│       ├── bboxes/
│       │   ├── CropAndWeed/
│       │   ├── CropOrWeed2/
│       │   ├── CropOrWeed2Eval/
│       │   ├── CropsOrWeed9/
│       │   └── CropsOrWeed9Eval/
│       ├── labelIds/
│       │   ├── CropAndWeed/
│       │   ├── CropOrWeed2/
│       │   └── CropsOrWeed9/
│       ├── params/
│       └── visualizations/
│           ├── CropAndWeed/
│           ├── CropOrWeed2/
│           └── CropsOrWeed9/
│
└── processed/
    └── agrivla/
        ├── action_maps/
        │   └── pred_segformer_b0_v0_2/
        │       ├── val/
        │       └── test/
        ├── instructions/
        ├── manifests/
        ├── predictions/
        │   └── segformer_b0_cropweed_v0_2/
        │       ├── val/
        │       │   ├── masks/
        │       │   ├── overlays/
        │       │   └── side_by_side/
        │       └── test/
        │           ├── masks/
        │           ├── overlays/
        │           └── side_by_side/
        ├── reports/
        ├── splits/
        └── visualizations/
            └── pred_action_map_overlays_v0_2/
                ├── val/
                └── test/
```

Current model structure:

```text
models/
└── checkpoints/
    ├── sample/
    └── segformer_b0/
```

Current output structure:

```text
outputs/
├── debug/
├── demo/
│   └── mask_overlays/
└── figures/
```

Current source structure:

```text
src/
├── action/
│   ├── generate_gt.py
│   └── generate_pred.py
│
├── app/
│   ├── api.py
│   ├── infer.py
│   └── dashboard/
│
├── data/
│   ├── download.py
│   ├── inspect.py
│   ├── map_labels.py
│   ├── split.py
│   └── visualize.py
│
├── eval/
│   ├── analyze.py
│   ├── evaluate.py
│   └── evaluate_action_maps.py
│
└── perception/
    ├── predict.py
    └── train.py
```

---

## Main Scripts

### Data

```text
src/data/download.py
```

Downloads the CropAndWeed subset.

```text
src/data/map_labels.py
```

Maps original labels into simplified variants such as CropOrWeed2 and CropsOrWeed9.

```text
src/data/inspect.py
```

Builds/validates dataset manifests and checks image/annotation availability.

```text
src/data/split.py
```

Creates the session-level train/validation/test split.

```text
src/data/visualize.py
```

Creates sanity-check visualizations for split samples.

---

### Perception

```text
src/perception/train.py
```

Trains SegFormer-B0 for crop/weed/background segmentation.

Current best training direction:

```text
soft weighted cross entropy + foreground Dice loss
```

```text
src/perception/predict.py
```

Runs model prediction on validation/test split and saves:

```text
predicted masks
prediction overlays
side-by-side GT vs prediction images
prediction summary JSON
```

---

### Action

```text
src/action/generate_gt.py
```

Generates ground-truth action maps from CropOrWeed2 annotations.

```text
src/action/generate_pred.py
```

Generates predicted crop-safe action maps from model-predicted masks.

Outputs:

```text
safe actions
caution actions
blocked actions
crop protection zones
action-map JSON files
action overlays
```

---

### Evaluation

```text
src/eval/analyze.py
```

Runs dataset and prediction diagnostics.

Used to analyze:

```text
class imbalance
weed/crop pixel ratios
component sizes
prediction precision/recall
failure modes
```

```text
src/eval/evaluate.py
```

Evaluates predicted action maps against ground-truth action points.

Key metrics:

```text
action precision
action recall
action F1
action type accuracy
mean matched action-point distance
false positives
false negatives
```

```text
src/eval/evaluate_action_maps.py
```

Older/alternate action-map evaluation script.

---

### App

```text
src/app/infer.py
```

Runs product-style inference on a single image or folder.

Expected usage:

```powershell
py -3.11 src/app/infer.py `
  --input path/to/image_or_folder `
  --output outputs/demo
```

Expected outputs:

```text
masks/
mask_overlays/
action_maps/
action_overlays/
session_summary.json
```

```text
src/app/api.py
```

Placeholder for the future FastAPI backend.

---

## Current Best Command Sequence

Train:

```powershell
py -3.11 src/perception/train.py
```

Predict:

```powershell
py -3.11 src/perception/predict.py
```

Generate predicted action maps:

```powershell
py -3.11 src/action/generate_pred.py
```

Evaluate action maps:

```powershell
py -3.11 src/eval/evaluate.py
```

Run demo inference:

```powershell
py -3.11 src/app/infer.py `
  --input data/raw/cropandweed/images/ave-0000-0001.jpg `
  --output outputs/demo
```

---

## Current Best Result to Report

```text
AgriVLA single-stage SegFormer-B0 action-map evaluation on test set:

action precision: 49.79%
action recall:    66.46%
action F1:        56.93%
type accuracy:    93.63%
mean distance:    11.38 px
```

Suggested one-line description:

```text
AgriVLA converts crop-field images into crop-safe precision-weeding action maps using a SegFormer-based crop/weed segmentation model and a rule-based action planner, achieving 66.46% action recall and 93.63% action-type accuracy on the test split.
```

---

## Immediate Next Steps

### 1. Stabilize demo inference

Fix and finalize:

```text
src/app/infer.py
```

Required:

```text
single image inference
folder inference
clean output folders
mask overlay
action overlay
action JSON
session summary
no dataset labels required
```

### 2. Build FastAPI wrapper

Implement:

```text
src/app/api.py
```

Required endpoints:

```text
GET  /health
POST /predict/image
POST /predict/batch
GET  /outputs/{file_path}
```

### 3. Build React/Vite frontend

Required pages/components:

```text
upload panel
prediction result card
mask overlay viewer
action overlay viewer
action summary
JSON action plan viewer
download button
toggle layers
```

### 4. Start two-stage plant-first model research

Implement:

```text
vegetation vs background model
crop vs weed inside vegetation model
combined action-map generation
comparison against current single-stage baseline
```

---

## Long-Term Direction

AgriVLA should become a portfolio-ready, research-style project showing:

```text
computer vision
semantic segmentation
agricultural robotics
image-to-action decision support
VLA-style system design
FastAPI backend
React/Vite frontend
Dockerization
model evaluation beyond IoU
```

The strongest part of the project is not just the model. It is the full pipeline:

```text
dataset → segmentation → action reasoning → evaluation → demo product
```
