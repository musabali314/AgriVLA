# AgriVLA

**AgriVLA** is a full-stack precision-weeding system that converts crop-field images into **crop-safe action maps**. It does not stop at crop/weed segmentation. The project moves from perception to decision support:

```text
field image
→ crop/weed segmentation
→ crop protection zones
→ weed action targets
→ safe / caution / blocked actions
→ visual overlay + structured JSON action plan
→ web demo
```

<img width="1920" height="1088" alt="image" src="https://github.com/user-attachments/assets/94b6bdca-742c-4b6c-ae09-ff14cb98db4a" />
<img width="1920" height="1088" alt="image" src="https://github.com/user-attachments/assets/c0019248-5091-4ee7-936b-e937dd2894eb" />


The current system uses a two-stage SegFormer pipeline, a rule-based crop-safe action planner, a FastAPI backend, and a React/Vite frontend.

---

## One-Line Repo Description

```text
Crop-safe precision weeding with SegFormer, FastAPI, and React/Vite.
```

Longer description:

```text
AgriVLA converts crop-field images into crop-safe precision-weeding action maps using a two-stage SegFormer perception pipeline, a crop-protection action planner, a FastAPI backend, and a React/Vite frontend.
```

---

## Why This Project Exists

Most agricultural computer-vision demos stop at:

```text
bounding boxes
semantic masks
class labels
```

AgriVLA goes further by asking:

```text
Given this field image, where should a weeding system act, what should it avoid, and why?
```

The goal is to make a system that is closer to a practical **vision-language-action style pipeline**:

```text
image
→ perception
→ action reasoning
→ safe intervention points
→ farmer / robot readable output
```

This makes the project more useful than a plain segmentation notebook. The strongest part of the project is the full pipeline:

```text
dataset → segmentation → action-map generation → action-level evaluation → backend → frontend → deployment
```

---

## Current System Overview

Current deployed architecture:

```text
React/Vite frontend
→ public FastAPI backend on Hugging Face Spaces
→ two-stage SegFormer inference
→ component-level cleanup
→ crop-safe action-map generator
→ output overlays + JSON action plan
```

Main backend endpoint:

```text
POST /predict/image
```

Expected API response:

```json
{
  "ok": true,
  "image_id": "input",
  "summary": {
    "num_crop_components": 0,
    "num_weed_components": 15,
    "num_safe_actions": 15,
    "num_caution_actions": 0,
    "num_blocked_actions": 0,
    "num_total_actions": 15
  },
  "outputs": {
    "input_url": "/outputs/results/<session>/input.jpg",
    "mask_overlay_url": "/outputs/results/<session>/mask_overlay.jpg",
    "action_overlay_url": "/outputs/results/<session>/action_overlay.jpg",
    "action_plan_url": "/outputs/results/<session>/action_plan.json"
  }
}
```

---

## Current Status

### Completed

```text
Dataset and preprocessing
✓ selected CropAndWeed as the main dataset
✓ downloaded and organized a 2,000-image working subset
✓ inspected CropAndWeed, CropOrWeed2, CropsOrWeed9, and Fine24 variants
✓ mapped original labels into simplified crop/weed formats
✓ built dataset manifests
✓ created session-level train/validation/test split
✓ generated ground-truth action maps from annotations

Modeling
✓ trained single-stage SegFormer-B0 crop/weed/background baseline
✓ diagnosed class imbalance and failure modes
✓ trained weighted CE + Dice variants
✓ trained two-stage plant-first SegFormer pipeline
✓ tuned vegetation probability gate
✓ added component-level mask cleanup for visual/demo stability

Action map generation
✓ generated predicted crop-safe action maps
✓ created safe / caution / blocked action labels
✓ evaluated action maps against ground-truth action targets
✓ compared single-stage and two-stage results

Application layer
✓ created demo inference script
✓ created FastAPI backend
✓ created React/Vite frontend
✓ tested backend locally
✓ deployed backend to Hugging Face Docker Space
✓ prepared frontend for Vercel deployment

Repository cleanup
✓ simplified script names
✓ separated GitHub code repo from large data/model artifacts
✓ created deployment folder for Hugging Face Space
```

---

## Dataset

Main dataset:

```text
CropAndWeed
```

The full CropAndWeed dataset contains:

```text
annotated images:     8,034
annotated instances:  111,953
plant classes:        74 total
crop species:         16
weed species:         58
annotations:          semantic masks, bounding boxes, stem positions, metadata
```

The paper reports recorded and annotated data from experimental cultivation plots and conventional agricultural application sites. It reports 8,034 annotated images and 111,953 annotated instances in total.

Current AgriVLA working subset:

```text
images used:                  2,000
usable CropOrWeed2 records:   1,737
sessions:                     176

train images:                 1,259
validation images:            227
test images:                  251
split type:                   session-level
random seed:                  42
ratios:                       70 / 15 / 15
```

The session-level split is important because images from the same recording session can be visually similar. Splitting by session reduces near-duplicate leakage between train, validation, and test.

---

## Dataset Variants Used

The CropAndWeed dataset contains multiple label mappings. AgriVLA primarily uses the following:

```text
CropAndWeed
  original fine-grained labels

CropOrWeed2
  crop / weed / background mapping
  main label variant for AgriVLA

CropsOrWeed9
  major crop groups + weed mapping
  inspected but not used as the main training target

Fine24
  fine-grained crop/weed grouping from the paper
  inspected conceptually, not used as the current training target
```

Important note:

```text
The model output and the AgriVLA visualizer assume:
0 = crop
1 = weed
2 = background
```

Therefore, visual GT comparisons must use the mapped `CropOrWeed2` masks. The original `CropAndWeed` masks cannot be directly visualized as crop/weed/background without remapping.

---

## Dataset Diagnostics

The dataset is extremely imbalanced at the pixel level.

Typical ground-truth pixel distribution:

```text
background / soil: ~99%
crop pixels:       often <1%
weed pixels:       often <0.1%
```

Diagnostics from the AgriVLA validation/test split:

```text
validation median weed pixels:       ~0.124%
test median weed pixels:             ~0.071%

validation median crop pixels:       ~0.156%
test median crop pixels:             ~0.640%

validation median background pixels: ~99.005%
test median background pixels:       ~98.857%
```

Component-level diagnostics:

```text
validation median GT weed component area: 754 px
test median GT weed component area:       521 px

validation predicted weed component area: 465 px
test predicted weed component area:       210 px
```

This explains why a model can obtain excellent background IoU while still struggling on crop/weed semantics. Weed pixels are sparse and visually small, while crop/weed leaves can look extremely similar.

---

## Ground-Truth Action Maps

AgriVLA first generated ideal action maps from ground-truth annotations.

The rule is:

```text
crop instances → crop protection zones
weed instances → candidate weed action points
weed point near crop → caution or blocked
weed point far from crop → safe
```

Ground-truth action-map generation summary:

```text
records seen:              2,000
action maps created:       1,165
total crop instances:      3,382
total weed instances:      14,655
total safe actions:        14,626
total blocked actions:     29

tool radius:               18 px
crop protection radius:    40 px
```

These ground-truth action maps are not the final product. They are the benchmark used to compare model-generated action maps.

---

## Model Development History

## 1. Single-Stage SegFormer-B0 Baseline

Initial model:

```text
architecture: SegFormer-B0
base checkpoint: nvidia/segformer-b0-finetuned-ade-512-512
classes: crop / weed / background
training size: 384 px
task: full-image semantic segmentation
```

The pretrained ADE classifier head was replaced with a 3-class head:

```text
ADE classes:     150
AgriVLA classes: 3
```

This causes the normal warning that the classifier head is newly initialized. The backbone remains pretrained and the new head is trained downstream.

### CE-only / early baseline behavior

```text
good background segmentation
reasonable crop segmentation
weak weed recall
conservative action maps
missed many weed action targets
```

A representative validation result:

```text
mean IoU:       0.5927
crop IoU:       0.4055
weed IoU:       0.3266
background IoU: 0.9901
```

### First complete single-stage prediction result

Validation:

```text
images:         227
mean IoU:       0.6109
crop IoU:       0.4031
weed IoU:       0.2765
background IoU: 0.9898
```

Test:

```text
images:         251
mean IoU:       0.6486
crop IoU:       0.5835
weed IoU:       0.1646
background IoU: 0.9944
```

Interpretation:

```text
background is easy
crop is acceptable on test
weed remains the hardest class
```

---

## 2. Aggressive Weighted CE + Dice

To address weed sparsity, AgriVLA tested aggressive class weighting:

```text
crop weight:       4.0
weed weight:       12.0
background weight: 0.35

loss:
  weighted cross entropy
  + foreground Dice
```

Behavior:

```text
higher weed recall
too many weed false positives
crop pixels sometimes classified as weed
visually noisy action maps
```

Action evaluation example:

```text
validation:
  precision: 41.76%
  recall:    59.80%
  F1:        49.17%
  type acc:  92.99%
  distance:  12.00 px

test:
  precision: 45.89%
  recall:    66.22%
  F1:        54.21%
  type acc:  93.86%
  distance:  11.76 px
```

Conclusion:

```text
Useful for recall, but too aggressive for a safe visual product.
```

---

## 3. Softer Weighted CE + Dice

The next version softened the class weights:

```text
crop weight:       4.0
weed weight:       8.0
background weight: 0.5

CE loss weight:    0.60
Dice loss weight:  0.40
```

Training trend:

```text
epoch 1:
  mean IoU:    0.4441
  crop IoU:    0.2191
  weed IoU:    0.1279
  weed recall: 0.6045
  selection:   0.3130

epoch 8:
  mean IoU:    0.5811
  crop IoU:    0.4386
  weed IoU:    0.2974
  weed recall: 0.7555
  selection:   0.4860
```

Single-stage softer-weight action evaluation:

```text
validation:
  precision: 44.72%
  recall:    59.17%
  F1:        50.94%
  type acc:  92.06%
  distance:  12.03 px

test:
  precision: 49.79%
  recall:    66.46%
  F1:        56.93%
  type acc:  93.63%
  distance:  11.38 px
```

This became the best single-stage checkpoint.

---

## Why Move Beyond Single-Stage?

The single-stage model had to solve all of these at once:

```text
soil vs vegetation
crop vs weed
tiny weed recovery
crop protection reliability
background dominance
```

Observed failure modes:

```text
crop classified as background
crop classified as weed
weed false positives
tiny weeds missed
same leaf split into crop and weed regions
noisy plant boundaries
```

This led to the two-stage plant-first strategy.

---

# Current Best Perception Pipeline: Two-Stage SegFormer

The current AgriVLA perception pipeline is:

```text
Stage 1: vegetation vs background
Stage 2: crop vs weed
Final: combine both into crop / weed / background
```

## Stage 1 — Vegetation Model

Training target:

```text
crop pixels → vegetation
weed pixels → vegetation
background pixels → background
```

Architecture:

```text
SegFormer-B0
2 classes: vegetation / background
```

Training command:

```powershell
py -3.11 src/perception/train.py `
  --stage vegetation `
  --epochs 8 `
  --image-size 384 `
  --batch-size 4
```

Then resumed for 4 more epochs:

```powershell
py -3.11 src/perception/train.py `
  --stage vegetation `
  --epochs 4 `
  --image-size 384 `
  --batch-size 4 `
  --resume
```

Best vegetation model result:

```text
best selection score: 0.7124
vegetation IoU:      0.6161
vegetation recall:   0.8545
vegetation precision:0.6802
background IoU:      0.9871
```

Current checkpoint:

```text
models/checkpoints/vegetation_b0/
```

---

## Stage 2 — Crop vs Weed Model

Training target:

```text
crop pixels → crop
weed pixels → weed
background pixels → ignored
```

Important distinction:

```text
Stage 2 training uses GT vegetation/crop/weed pixels.
Stage 1 is not used during Stage 2 training.
Stage 1 is used at inference time because GT is unavailable in real deployment.
```

Architecture:

```text
SegFormer-B0
2 classes: crop / weed
background ignored in loss
```

Training command:

```powershell
py -3.11 src/perception/train.py `
  --stage cropweed `
  --epochs 8 `
  --image-size 384 `
  --batch-size 4
```

Best Stage 2 result:

```text
best epoch:       7
selection score:  0.6973

crop IoU:         0.5471
crop recall:      0.6437
crop precision:   0.7706

weed IoU:         0.6940
weed recall:      0.9043
weed precision:   0.7501
```

Current checkpoint:

```text
models/checkpoints/cropweed_b0/
```

Important note:

```text
Stage 2 weed IoU is not directly comparable to full-image paper weed IoU, because Stage 2 ignores background and only learns crop-vs-weed over plant pixels.
```

---

## Two-Stage Inference Logic

Final full-image inference:

```text
image
→ Stage 1 predicts P(vegetation)
→ Stage 2 predicts crop/weed
→ vegetation gate = P(vegetation) >= threshold
→ final mask = Stage 2 crop/weed only inside vegetation gate
→ all other pixels = background
```

Current gate:

```text
vegetation probability threshold: 0.35
```

Why threshold instead of argmax?

```text
Argmax vegetation gating was too strict.
It removed some real weed pixels before Stage 2 could classify them.
A 0.35 vegetation probability threshold is more permissive and improved final action F1.
```

---

## Component-Level Cleanup

After two-stage prediction, the model sometimes split parts of the same plant/leaf into both crop and weed. To reduce this visual failure mode, AgriVLA added component-level cleanup:

```text
final crop/weed mask
→ connected foreground components
→ tiny components removed
→ if one class dominates a component, assign the whole component to that class
→ uncertain mixed components kept as-is
```

Current cleanup settings:

```text
USE_COMPONENT_CLEANUP = True
MIN_FOREGROUND_COMPONENT_AREA_PX = 20
COMPONENT_MAJORITY_THRESHOLD = 0.60
```

Purpose:

```text
reduce crop/weed speckling
make demo overlays cleaner
reduce random tiny fragments
make action overlays more understandable
```

Caveat:

```text
Component cleanup may improve visual quality but can sometimes hurt strict pixel-level metrics.
```

---

# Two-Stage Results

## Two-Stage Argmax Gate

Test result before probability thresholding:

```text
segmentation:
  mean IoU:       0.6533
  crop IoU:       0.6152
  crop recall:    0.7847
  weed IoU:       0.2297
  weed recall:    0.4829
  background IoU: 0.9933

action evaluation:
  precision: 54.87%
  recall:    58.04%
  F1:        56.41%
  type acc:  94.63%
  distance:  11.23 px
```

Interpretation:

```text
more precise and safer than single-stage
slightly lower action F1 than the best single-stage model
recall dropped because Stage 1 gate was too strict
```

## Two-Stage Probability Gate at 0.35

This became the best end-to-end action-map result.

Segmentation:

```text
validation:
  images:         227
  mean IoU:       0.6196
  crop IoU:       0.4469
  crop recall:    0.6487
  weed IoU:       0.2841
  weed recall:    0.5903
  background IoU: 0.9848

test:
  images:         251
  mean IoU:       0.6422
  crop IoU:       0.6031
  crop recall:    0.8041
  weed IoU:       0.2245
  weed recall:    0.5278
  background IoU: 0.9922
```

Action evaluation:

```text
validation:
  evaluated images: 213
  GT actions:       1,766
  pred actions:     1,857
  matched actions:  957
  false positives:  900
  false negatives:  809
  precision:        51.53%
  recall:           54.19%
  F1:               52.83%
  type accuracy:    91.75%
  mean distance:    12.97 px

test:
  evaluated images: 234
  GT actions:       1,797
  pred actions:     1,911
  matched actions:  1,063
  false positives:  848
  false negatives:  734
  precision:        55.63%
  recall:           59.15%
  F1:               57.34%
  type accuracy:    94.64%
  mean distance:    10.75 px
```

This is the current best end-to-end result.

---

# Current Best Result to Report

```text
AgriVLA two-stage SegFormer with vegetation probability gate 0.35:

test action precision: 55.63%
test action recall:    59.15%
test action F1:        57.34%
type accuracy:         94.64%
mean distance:         10.75 px
```

Recommended one-line result:

```text
AgriVLA converts crop-field images into crop-safe action maps using a two-stage SegFormer perception pipeline and crop-protection action planner, achieving 57.34% action F1, 94.64% action-type accuracy, and 10.75 px mean matched action-point distance on the test split.
```

---

# Comparison With Original CropAndWeed Paper

The original CropAndWeed paper reports semantic segmentation results for selected dataset variants using a DLA-34-style model. For `CropOrWeed2`, the paper reports:

```text
CropOrWeed2 semantic segmentation:
  crop IoU:       70.0%
  weed IoU:       27.1%
  soil IoU:       99.5%
  overall mIoU:   65.5%
```

The paper also reports that segmentation experiments used an efficient DLA-34 model trained from scratch with crop size 672, batch size 4, learning rate 0.001, and best model selection after 30 epochs.

## Important Comparison Caveat

This comparison is **not perfectly apples-to-apples**.

Original paper setup:

```text
full CropAndWeed benchmark
official/random split
DLA-34-style model
crop size 672 px
full dataset scale
semantic segmentation metric
```

AgriVLA setup:

```text
2,000-image working subset
session-level split
SegFormer-B0 pretrained backbone
384 px training size
two-stage plant-first model
action-map metric added
frontend/backend deployment added
```

## Segmentation-Level Comparison

| System | Crop IoU | Weed IoU | Background/Soil IoU | mIoU |
|---|---:|---:|---:|---:|
| CropAndWeed paper, CropOrWeed2 | 70.0% | 27.1% | 99.5% | 65.5% |
| AgriVLA single-stage baseline | 58.35% | 16.46% | 99.44% | 64.86% |
| AgriVLA two-stage threshold 0.35 | 60.31% | 22.45% | 99.22% | 64.22% |

Interpretation:

```text
The original paper remains stronger on crop IoU and overall mIoU.
AgriVLA is closer than expected on mIoU despite using a smaller subset and lower 384 px resolution.
AgriVLA's weed IoU improved from the single-stage result but remains below the paper's 27.1% full-image weed IoU.
AgriVLA's Stage 2 crop-vs-weed weed IoU is much higher, but that metric ignores background and should not be directly compared to the paper.
```

## Stage 2 Crop/Weed Comparison Caveat

AgriVLA Stage 2 achieved:

```text
Stage 2 weed IoU: 69.40%
Stage 2 crop IoU: 54.71%
```

However:

```text
This is crop-vs-weed evaluation with background ignored.
The paper's 27.1% weed IoU is full-image crop/weed/soil semantic segmentation.
```

Therefore:

```text
Stage 2 shows strong crop-vs-weed separation once vegetation is isolated,
but the fair comparison is the combined two-stage full-image inference result.
```

## Action-Level Comparison

The original CropAndWeed paper reports segmentation, detection, and stem-localization benchmarks. AgriVLA adds an additional downstream metric:

```text
crop-safe action-map evaluation
```

AgriVLA evaluates:

```text
action precision
action recall
action F1
safe/caution/blocked type accuracy
mean matched action-point distance
```

This is the main project novelty.

The paper's benchmark answers:

```text
How good are the masks / detections / stem localizations?
```

AgriVLA additionally asks:

```text
Are the resulting weed intervention points useful and crop-safe?
```

---

# Why SegFormer?

AgriVLA uses SegFormer because:

```text
it is a modern semantic segmentation architecture
it uses pixel-level ground truth directly
it has pretrained weights
it is lightweight enough for local GPU training
it works better than training a custom CNN from scratch under limited data
it produces dense masks needed for action-map generation
```

YOLO-style object detection is not the main path because:

```text
the dataset provides pixel-level semantic masks
bounding boxes discard useful shape information
the final system needs action geometry, not only object detection
crop-safe intervention depends on mask/component geometry
```

A custom CNN from scratch was not the first choice because:

```text
more architecture experimentation would be required
training would be slower and less stable
pretrained SegFormer offers a stronger baseline
the project is already novel at the action-map/system level
```

---

# Known Failure Modes

Current visual limitations:

```text
same leaf/plant can be split into crop and weed regions
tiny weeds are sometimes missed
crop leaves can sometimes become weed false positives
some crop regions become background
component cleanup can oversimplify mixed regions
GT annotations are themselves sometimes imperfect for tiny weeds
```

Why this happens:

```text
crop and weed leaves are visually similar
the dataset is extremely background-heavy
weed pixels are tiny and sparse
model is trained at 384 px while original images are high resolution
Stage 1 and Stage 2 errors can accumulate
pixel-level classification does not inherently know object consistency
```

Current mitigation:

```text
two-stage plant-first pipeline
vegetation probability thresholding
component-level cleanup
action-level safety filtering
```

---

# Application Layer

## FastAPI Backend

Current backend file:

```text
src/app/api.py
```

Deployment copy:

```text
deploy/hf_space/app.py
```

Main endpoints:

```text
GET  /health
POST /predict/image
GET  /outputs/{file_path}
```

Backend responsibilities:

```text
load vegetation_b0 and cropweed_b0 once at startup
accept uploaded image
run two-stage segmentation
apply component cleanup
generate mask overlay
generate crop-safe action overlay
write action_plan.json
return summary + output URLs
serve generated files
```

Local backend run:

```powershell
py -3.11 -m uvicorn src.app.api:app --reload --host 127.0.0.1 --port 8000
```

Hugging Face Space backend run:

```text
uvicorn app:app --host 0.0.0.0 --port 7860
```

Backend deployment platform:

```text
Hugging Face Spaces, Docker SDK
```

The Hugging Face Docker Space required:

```text
app.py
requirements.txt
Dockerfile
README.md
models/checkpoints/vegetation_b0/
models/checkpoints/cropweed_b0/
```

Important deployment fix:

```text
torchvision must be included in requirements.txt because AutoImageProcessor requires it.
```

Deployment requirements:

```text
fastapi
uvicorn[standard]
python-multipart
torch
torchvision
transformers
opencv-python-headless
pillow
numpy
safetensors
```

---

## React/Vite Frontend

Current frontend folder:

```text
src/frontend/
```

Main files:

```text
src/frontend/package.json
src/frontend/index.html
src/frontend/vite.config.ts
src/frontend/tsconfig.json
src/frontend/src/main.tsx
src/frontend/src/styles.css
```

Frontend responsibilities:

```text
show backend/model status
upload a field image
send image to POST /predict/image
show input image
show mask overlay
show action overlay
show crop/weed/action summary cards
show action-plan preview table
link to generated JSON and overlays
```

Local frontend run:

```powershell
cd src/frontend
npm install
npm run dev
```

Local URL:

```text
http://127.0.0.1:5173
```

Frontend environment variable:

```text
VITE_API_BASE_URL=https://<backend-space>.hf.space
```

For local backend testing:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Planned frontend deployment:

```text
Vercel
```

---

# Deployment Plan

## Route A — Current Chosen Route

```text
Frontend: Vercel
Backend + PyTorch models: Hugging Face Docker Space
```

Why this route was chosen:

```text
keeps existing Python/FastAPI pipeline
avoids ONNX conversion problems
avoids browser WebGPU/WASM instability
avoids porting OpenCV post-processing to TypeScript
easier for public demo testing
more reliable than fully client-side inference
```

## Route B — Optional Future Route

```text
fully client-side ONNX Runtime Web demo
```

What was prepared:

```text
src/deploy/export_onnx.py
src/deploy/verify_onnx.py
requirements_onnx.txt
ONNX_README.md
```

Planned ONNX outputs:

```text
models/onnx/vegetation_b0_probs.onnx
models/onnx/cropweed_b0_probs.onnx
```

Why not the current main route:

```text
two SegFormer models are heavy for browser inference
ONNX export/browser compatibility needs testing
post-processing would need TypeScript rewrite
user hardware/browser performance is variable
```

---

# Version History

## v0.1 — Dataset Setup and Ground-Truth Action Maps

**Status:** Complete

Goal:

```text
turn dataset annotations into ideal crop-safe action maps
```

Completed:

```text
downloaded CropAndWeed working subset
inspected CropAndWeed / CropOrWeed2 / CropsOrWeed9 / Fine24
mapped labels into CropOrWeed2 and CropsOrWeed9
created manifest
created session-level split
generated ground-truth crop protection zones
generated ground-truth weed action points
classified GT actions as safe/caution/blocked
generated GT visual review outputs
```

---

## v0.2 — Single-Stage SegFormer Segmentation

**Status:** Complete

Goal:

```text
train a learned model that predicts crop/weed/background masks without using GT at inference time
```

Completed:

```text
trained SegFormer-B0 single-stage model
ran validation/test prediction
generated masks, overlays, side-by-side comparisons
diagnosed class imbalance
tested CE-only, aggressive weighted, and softer weighted losses
selected best single-stage model based on downstream action-map performance
```

Best single-stage test result:

```text
action precision: 49.79%
action recall:    66.46%
action F1:        56.93%
type accuracy:    93.63%
mean distance:    11.38 px
```

---

## v0.3 — Predicted Action Maps

**Status:** Complete

Goal:

```text
convert predicted crop/weed masks into crop-safe action maps
```

Completed:

```text
connected-component extraction from predicted masks
crop protection zones from predicted crop components
weed action targets from predicted weed components
safe/caution/blocked action classification
JSON action-map generation
action overlay generation
action-level evaluation against GT action targets
```

---

## v0.4 — Demo Inference Pipeline

**Status:** Complete

Goal:

```text
run AgriVLA on a single image or folder without training/evaluation code
```

Current script:

```text
src/app/infer.py
```

Implemented:

```text
single-image inference
folder inference
two-stage model loading
component-level cleanup
mask overlay generation
action overlay generation
optional GT comparison for dataset images
session summary JSON
clean visual output folders
```

---

## v0.5 — Two-Stage Plant-First Model

**Status:** Complete

Goal:

```text
improve crop protection and crop/weed separation
```

Completed:

```text
trained vegetation_b0
trained cropweed_b0
implemented two-stage prediction
tested argmax vegetation gate
implemented probability vegetation gate
selected threshold 0.35
compared against single-stage baseline
added component-level cleanup
```

Best two-stage test result:

```text
action precision: 55.63%
action recall:    59.15%
action F1:        57.34%
type accuracy:    94.64%
mean distance:    10.75 px
```

---

## v0.6 — FastAPI Backend

**Status:** Complete

Goal:

```text
serve AgriVLA inference through an API
```

Completed:

```text
implemented src/app/api.py
added /health endpoint
added /predict/image endpoint
added /outputs/{file_path} endpoint
tested locally on 127.0.0.1
created deploy/hf_space app copy
created Dockerfile
created Hugging Face Space deployment
fixed deployment dependency issues
deployed backend publicly
```

---

## v0.7 — React/Vite Frontend

**Status:** Complete / ready for public deployment

Goal:

```text
make AgriVLA usable through a clean web interface
```

Completed:

```text
created src/frontend
built upload UI
built backend status card
built input/mask/action viewer
built summary cards
built action-plan preview table
added links to output JSON and overlays
configured VITE_API_BASE_URL
prepared Vercel deployment path
```

---

## v0.8 — ONNX / Browser-Only Inference

**Status:** Optional future work

Goal:

```text
run AgriVLA fully client-side in the browser
```

Prepared:

```text
ONNX export script
ONNX verification script
ONNX requirements
initial ONNX deployment notes
```

Not current route because:

```text
Route A is easier and more reliable for public testing.
```

---

## v0.9 — Geometry / RGB-D Extension

**Status:** Planned

Goal:

```text
move from pixel-level action points to geometry-aware action planning
```

Possible additions:

```text
RGB-D dataset
depth-aware crop protection zones
camera projection matrix
3D target points
reachability-aware action filtering
occlusion-aware action filtering
robot-frame coordinate conversion
```

Current system remains pixel/frame-level by design:

```text
image pixel → action point in image coordinates
```

This is acceptable for the current web demo, but 3D action planning would require depth, calibration, and robot-specific geometry.

---

## v1.0 — Product-Ready Portfolio Demo

**Status:** Planned

Goal:

```text
complete polished public project
```

Final deliverables:

```text
public GitHub repo
public backend Space
public Vercel frontend
clean README
screenshots
demo video
architecture diagram
sample outputs
limitations section
future work section
```

---

# Current Project Directory

The full local working directory contains large datasets and outputs, but the GitHub repo should include only code and lightweight metadata.

## Local Working Directory

```text
AgriVLA/
├── configs/
├── data/
│   ├── raw/                         # not committed
│   └── processed/
│       └── agrivla/
│           ├── manifests/
│           ├── splits/
│           ├── reports/
│           ├── predictions/          # not committed
│           ├── action_maps/          # not committed
│           └── visualizations/       # not committed
├── deploy/
│   ├── hf_space/
│   └── hf_space_repo/                # not committed
├── models/
│   └── checkpoints/                  # not committed to GitHub repo
├── outputs/                          # not committed
└── src/
    ├── action/
    ├── app/
    ├── data/
    ├── eval/
    ├── frontend/
    ├── perception/
    └── utils/
```

## Clean GitHub Repo Structure

```text
AgriVLA/
├── README.md
├── .gitignore
├── requirements_api.txt
├── requirements_onnx.txt
├── run_api_backend.ps1
├── configs/
├── data/
│   └── processed/
│       └── agrivla/
│           ├── manifests/
│           ├── splits/
│           └── reports/
├── deploy/
│   └── hf_space/
│       ├── app.py
│       ├── requirements.txt
│       ├── Dockerfile
│       └── README.md
└── src/
    ├── action/
    │   ├── generate_gt.py
    │   └── generate_pred.py
    ├── app/
    │   ├── api.py
    │   ├── infer.py
    │   └── dashboard/
    ├── data/
    │   ├── download.py
    │   ├── inspect.py
    │   ├── map_labels.py
    │   ├── split.py
    │   └── visualize.py
    ├── eval/
    │   ├── analyze.py
    │   ├── evaluate.py
    │   └── evaluate_action_maps.py
    ├── frontend/
    │   ├── package.json
    │   ├── index.html
    │   ├── vite.config.ts
    │   ├── tsconfig.json
    │   └── src/
    │       ├── main.tsx
    │       └── styles.css
    ├── perception/
    │   ├── predict.py
    │   └── train.py
    └── utils/
```

---

# Main Scripts

## Data

```text
src/data/download.py
```

Downloads the CropAndWeed working subset.

```text
src/data/map_labels.py
```

Maps original label variants into simplified variants such as CropOrWeed2 and CropsOrWeed9.

```text
src/data/inspect.py
```

Builds and validates dataset manifests.

```text
src/data/split.py
```

Creates session-level train/validation/test split.

```text
src/data/visualize.py
```

Creates sanity-check visualizations.

---

## Perception

```text
src/perception/train.py
```

Trains:

```text
single-stage crop/weed/background SegFormer
Stage 1 vegetation/background SegFormer
Stage 2 crop/weed SegFormer
```

Important arguments:

```powershell
--stage vegetation
--stage cropweed
--epochs
--image-size
--batch-size
--resume
```

```text
src/perception/predict.py
```

Runs validation/test prediction and saves:

```text
predicted masks
vegetation masks
cropweed stage masks
mask overlays
side-by-side GT comparisons
prediction summary JSON
```

---

## Action

```text
src/action/generate_gt.py
```

Generates ground-truth action maps from CropOrWeed2 annotations.

```text
src/action/generate_pred.py
```

Generates predicted crop-safe action maps from predicted masks.

Outputs:

```text
safe actions
caution actions
blocked actions
crop protection zones
action-map JSON files
action overlays
summary report
```

---

## Evaluation

```text
src/eval/analyze.py
```

Runs dataset and prediction diagnostics:

```text
class imbalance
weed/crop pixel ratios
component sizes
weed precision/recall
failure modes
```

```text
src/eval/evaluate.py
```

Evaluates predicted action maps against GT action targets.

Metrics:

```text
action precision
action recall
action F1
false positives
false negatives
type accuracy
mean matched action-point distance
```

---

## App

```text
src/app/infer.py
```

Runs product-style inference on a local image/folder.

```text
src/app/api.py
```

FastAPI backend for uploaded images.

```text
src/frontend/
```

React/Vite frontend for image upload and visual action-map inspection.

---

# Main Commands

## Train vegetation model

```powershell
py -3.11 src/perception/train.py `
  --stage vegetation `
  --epochs 8 `
  --image-size 384 `
  --batch-size 4
```

## Resume vegetation model

```powershell
py -3.11 src/perception/train.py `
  --stage vegetation `
  --epochs 4 `
  --image-size 384 `
  --batch-size 4 `
  --resume
```

## Train crop/weed model

```powershell
py -3.11 src/perception/train.py `
  --stage cropweed `
  --epochs 8 `
  --image-size 384 `
  --batch-size 4
```

## Predict validation/test masks

```powershell
py -3.11 src/perception/predict.py
```

## Generate predicted action maps

```powershell
py -3.11 src/action/generate_pred.py
```

## Evaluate action maps

```powershell
py -3.11 src/eval/evaluate.py
```

## Run local visual inference

```powershell
py -3.11 src/app/infer.py `
  --input data/raw/cropandweed/images/ave-0000-0001.jpg `
  --output outputs/demo `
  --clear-output
```

## Run local FastAPI backend

```powershell
py -3.11 -m uvicorn src.app.api:app --reload --host 127.0.0.1 --port 8000
```

## Run frontend

```powershell
cd src/frontend
npm install
npm run dev
```

---

# GitHub / Deployment Notes

Large files should not be committed to the main GitHub code repo:

```text
data/raw/
outputs/
models/
node_modules/
data/processed/agrivla/predictions/
data/processed/agrivla/action_maps/
data/processed/agrivla/visualizations/
deploy/hf_space_repo/
```

Model checkpoints are needed for the deployed backend, but should be handled through the Hugging Face Space repo or Git LFS.

Recommended `.gitignore`:

```text
__pycache__/
*.pyc
.venv/
venv/
env/

node_modules/
dist/
.vite/
.vite-temp/

data/raw/
data/processed/agrivla/predictions/
data/processed/agrivla/action_maps/
data/processed/agrivla/visualizations/
outputs/

models/
deploy/hf_space/models/
deploy/hf_space/outputs/
deploy/hf_space_repo/

.env
.env.local
src/frontend/.env.local

.DS_Store
Thumbs.db
```

---

# Limitations

Current limitations:

```text
The model is trained on a 2,000-image subset, not the full 8,034-image dataset.
Inference is pixel/frame-level, not 3D robot-coordinate-level.
Crop/weed confusion still appears on some leaves.
Stage 1 and Stage 2 errors accumulate at inference.
Component cleanup improves demo clarity but is heuristic.
No true robot control is implemented yet.
Public CPU inference may be slow on Hugging Face Spaces.
```

---

# Future Work

Near-term:

```text
finish Vercel frontend deployment
add screenshots and demo video
add sample images/results to README
improve CORS/environment handling
add batch upload support
add public demo instructions
```

Model improvements:

```text
train on larger/full dataset
test SegFormer-B1 or stronger backbone
try 512 px Stage 2 training
add boundary/edge auxiliary loss
add object/component consistency loss
add crop-safety-aware loss
compare against DLA-34-style paper baseline more rigorously
```

System improvements:

```text
Dockerize local full-stack setup
add Hugging Face Space status handling
add output cleanup for old sessions
add queue/progress handling for slow inference
add report export
```

Research extensions:

```text
foundation-model baselines with SAM/SAM2
GroundingDINO / Florence-2 experiments
ONNX browser-only prototype
RGB-D / depth-aware action planning
camera projection and 3D target points
robot-frame action planning
```

---

# References

```text
Steininger, D., Trondl, A., Croonen, G., Simon, J., & Widhalm, V. (2023).
The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation.
WACV 2023.
```

Dataset/project pages:

```text
https://github.com/cropandweed/cropandweed-dataset
https://openaccess.thecvf.com/content/WACV2023/html/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.html
https://publications.ait.ac.at/en/datasets/cropandweed-dataset/
```
