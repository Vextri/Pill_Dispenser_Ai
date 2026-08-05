# Pill Detector — Computer Vision Prototype

A laptop-friendly pill classification system built with Python, OpenCV, and
TensorFlow.  Given a live webcam feed or a static image it detects a pill,
classifies it into one of three known types (or "Unknown"), and prints the
result.  All you need to run the demo is a laptop with a webcam.

---

## Chosen pill classes

| Class | Shape | Colour | Why chosen |
|---|---|---|---|
| `capsule_red` | Capsule | Red / maroon | Capsule silhouette is unmistakable |
| `oval_orange` | Oval | Orange / peach | Warm hue + elongated shape = easy contrast |
| `round_white` | Round | White | The most common OTC tablet appearance |
| `unknown` | Mixed | Mixed | Negative class — anything that isn't one of the above |

These three were chosen because **shape and colour are independently
separable**: a capsule vs. an oval vs. a circle, and red vs. orange vs.
white.  That combination makes the classification task easy enough that
a small training set (120–200 images per class in demo mode) is sufficient
to produce a working prototype.

---

## Project structure

```
pill-detector/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/                       # populated by prepare_dataset.py
│   ├── capsule_red/
│   ├── oval_orange/
│   ├── round_white/
│   └── unknown/
│
├── src/
│   ├── config.py               # all tunable constants in one place
│   ├── prepare_dataset.py      # download / organise NIH PIR dataset
│   ├── preprocess.py           # resize, colour-convert, optional BG subtraction
│   ├── train.py                # fine-tune MobileNetV3-Large → .h5 + .tflite
│   ├── infer_webcam.py         # live webcam demo
│   ├── infer_image.py          # single-image classification
│   └── db.py                   # optional SQLite prediction logging
│
├── models/                     # trained models saved here (git-ignored)
│   ├── pill_classifier.h5
│   └── pill_classifier.tflite
│
└── tests/
    └── test_preprocess.py
```

---

## Prerequisites

- Python 3.10 or 3.11
- A webcam (built-in laptop camera is fine)
- ~2 GB free disk space (TensorFlow + model weights)
- No GPU required — CPU inference is fast enough for this prototype

---

## Quick start

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd pill-detector

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate synthetic training data (no download needed)
python src/prepare_dataset.py --demo

# 5. Train the model  (~5-15 min on CPU depending on machine)
python src/train.py

# 6. Test a single image
python src/infer_image.py data/oval_orange/oval_orange_0001.jpg

# 7. Run the live webcam demo
python src/infer_webcam.py
```

---

## Dataset options

### Option A — Demo mode (recommended for first run)

Generates synthetic PIL images that are good enough to smoke-test the entire
pipeline end-to-end without downloading anything:

```bash
python src/prepare_dataset.py --demo
```

This creates 120 images per known class + 240 for "unknown".

### Option B — NIH NLM Pill Image Recognition (PIR) dataset

The real training data source.  Free and public.

1. Visit https://pir.nlm.nih.gov/challenge/submission.html
2. Accept the Data Use Agreement and download the **Reference Set** ZIPs
   (studio-quality images — better than the consumer set for small training counts)
3. Unzip to `pill-detector/raw/`
4. Run:

```bash
python src/prepare_dataset.py --from-raw raw
```

The script parses the metadata CSV (shape + colour columns) to automatically
assign images to the correct class folders.

```bash
# Print full instructions including expected folder layout:
python src/prepare_dataset.py --instructions
```

### Option C — Online-only manufacturer-shift experiment (no manual photos)

Use only public C3PI URLs and treat C3PI `Disc` groups as manufacturer/domain proxies.

1. Build JSON manifest from the tracked URL list:

```bash
python build_top10_manifest.py
```

2. Download consumer-grade images into class folders:

```bash
python download_consumer_grade.py --manifest top10_target_urls.json
```

This also writes `download_consumer_grade_index.csv` for traceability.

3. Create experiment splits (example holdout discs `11` and `57`):

```bash
python src/make_manufacturer_shift_splits.py --holdout-discs 11 57 --overwrite
```

Generated folders:
- `experiments/manufacturer_shift/baseline_train`
- `experiments/manufacturer_shift/ood_eval`
- `experiments/manufacturer_shift/improved_train`

4. Train baseline model (without holdout-disc images):

```bash
python src/train.py \
   --data-dir experiments/manufacturer_shift/baseline_train \
   --keras-out models/v3_baseline.keras \
   --tflite-out models/v3_baseline.tflite
```

5. Train improved model (with holdout-disc images included):

```bash
python src/train.py \
   --data-dir experiments/manufacturer_shift/improved_train \
   --keras-out models/v3_improved.keras \
   --tflite-out models/v3_improved.tflite
```

6. Evaluate both on the same unseen-manufacturer split:

```bash
python src/evaluate_dataset.py --data-dir experiments/manufacturer_shift/ood_eval --model models/v3_baseline.tflite
python src/evaluate_dataset.py --data-dir experiments/manufacturer_shift/ood_eval --model models/v3_improved.tflite
```

This gives the exact reportable story: baseline drops on unseen manufacturer, then improves after adding that manufacturer domain.

One-command alternative (runs steps 1-6 and prints a baseline vs improved OOD comparison table):

```bash
python run_manufacturer_shift_experiment.py --holdout-discs 11 57 --overwrite-splits
```

7. Run a paired statistical comparison on the same OOD images:

```bash
python src/compare_models_on_dataset.py \
   --data-dir experiments/manufacturer_shift/ood_eval \
   --model-a models/v3_baseline.tflite \
   --model-b models/v3_improved.tflite \
   --name-a baseline --name-b improved \
   --bootstrap-iters 10000 \
   --json-out experiments/manufacturer_shift/reports/paired_compare_ood.json \
   --csv-out experiments/manufacturer_shift/reports/paired_predictions_ood.csv
```

This adds paired-image evidence (discordant pairs + exact McNemar p-value) and
a bootstrap 95% CI for accuracy delta.

8. Build visual case-study boards (seen vs unseen manufacturer images):

```bash
python src/build_case_study_boards.py
```

Outputs include:
- `experiments/manufacturer_shift/reports/image_comparisons/*_seen_vs_unseen_explained.png`
- `experiments/manufacturer_shift/reports/image_comparisons/ALL_CLASSES_seen_vs_unseen_explained_gallery.png`

9. Run a communication-focused case study that keeps a strong known-image
   baseline while constructing a harder unknown-manufacturer stress set:

```bash
python src/run_case_study_hard_unknown.py
```

Outputs include:
- `experiments/manufacturer_shift/case_study/reports/known_vs_hard_unknown_case_study.json`
- `experiments/manufacturer_shift/case_study/reports/known_vs_hard_unknown_case_study.md`

This view is intentionally harder on unknown images (selected by lowest
baseline true-class confidence) and is designed for clear storytelling.
Use the full OOD report for unbiased headline metrics.

---

## Training

```bash
python src/train.py
```

**Two-phase training strategy:**

| Phase | Backbone | Learning rate | Purpose |
|---|---|---|---|
| 1 (head only) | Frozen | 1e-3 | Quickly train the new dense head without disturbing pretrained features |
| 2 (fine-tune) | Top 30 layers unfrozen | 1e-5 | Gently adapt high-level backbone features to pill images |

**Unknown class strategy (hybrid):**

The "unknown" class is handled using two complementary mechanisms:
1. **Explicit class** — the `unknown/` folder contains diverse negative examples from the NIH dataset (various other pill shapes and colours).  Training on them teaches the network what "unknown" looks like, regularising the probability space so foreign inputs receive low, spread-out confidence scores.
2. **Confidence threshold** — even if the model's top-1 prediction is a known class, if its softmax probability is below `CONFIDENCE_THRESHOLD` (default 0.70) the result is overridden to "unknown / flagged for review".

This hybrid approach is more robust than either strategy alone.

**Outputs saved to `models/`:**

| File | Format | Notes |
|---|---|---|
| `pill_classifier.h5` | Keras HDF5 | Full model; use for further fine-tuning |
| `pill_classifier.tflite` | TFLite flatbuffer | Dynamic-range quantized; ~4× smaller; used by inference scripts |

---

## Running inference

### Live webcam

```bash
python src/infer_webcam.py
# Change webcam if needed:
python src/infer_webcam.py --cam 1
# Disable logging for this run:
python src/infer_webcam.py --no-log
```

**Keyboard controls:**

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save annotated frame to `frame_<timestamp>.jpg` |
| `r` | Capture the current frame as the background reference image |

### Single image

```bash
python src/infer_image.py <path/to/image.jpg>
python src/infer_image.py data/capsule_red/capsule_red_0010.jpg
```

---

## Adding a new pill class

1. Create `data/<new_class_name>/` and drop at least 50 images into it
   (JPEG or PNG, any size — they are resized to 224×224 automatically).
2. Open `src/config.py` and add `"<new_class_name>"` to `CLASS_LABELS`.
3. Retrain:
   ```bash
   python src/train.py
   ```

No other code changes are needed.

---

## Configuration

All tunable values live in `src/config.py`.  Common things to change:

| Setting | Default | Purpose |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | `0.70` | Below this → flagged as unknown |
| `EPOCHS_HEAD_ONLY` | `15` | Phase 1 training epochs |
| `EPOCHS_FINE_TUNE` | `15` | Phase 2 fine-tune epochs |
| `ENABLE_BG_SUBTRACTION` | `False` | Toggle background subtraction |
| `ENABLE_LOGGING` | `True` | Toggle SQLite logging |
| `WEBCAM_INDEX` | `0` | Which camera to use |

---

## Background subtraction

When `ENABLE_BG_SUBTRACTION = True` in `config.py`, the preprocessing pipeline
computes the absolute pixel-level difference between the current frame and a
stored reference ("empty tray") image, then masks out pixels that match the
background.

To capture a reference:
1. Point the camera at the empty tray (no pill present).
2. Press `r` in the webcam window — the image is saved to `reference_bg.jpg`.
3. Set `ENABLE_BG_SUBTRACTION = True` in `config.py`.

> **Hardware note:** In a full deployment, the reference image would be
> re-captured automatically by the system immediately before each dispense
> event (triggered by the IR break-beam sensor), ensuring the background model
> always matches current lighting.

---

## Prediction logging

Every classified frame is optionally logged to `predictions.db` (SQLite):

```
id | timestamp              | predicted_class | confidence | pass_fail
---|------------------------|-----------------|------------|----------
 1 | 2024-03-15T14:22:01Z   | round_white     | 0.9312     | PASS
 2 | 2024-03-15T14:22:02Z   | unknown/flagged | 0.4521     | FAIL
```

Read the log from Python:

```python
from src.db import get_recent_predictions, get_prediction_stats

rows  = get_recent_predictions("predictions.db", limit=20)
stats = get_prediction_stats("predictions.db")
print(stats)
# {'total': 42, 'pass_count': 38, 'fail_count': 4, 'avg_confidence': 0.8714}
```

Disable logging globally by setting `ENABLE_LOGGING = False` in `config.py`,
or per-run with `--no-log`.

---

## Running the tests

```bash
python -m pytest tests/ -v
# or without pytest:
python tests/test_preprocess.py
```

The tests cover the full preprocessing pipeline (resize, colour conversion,
background subtraction, file loading, edge cases) without requiring a trained
model or TensorFlow.

---

## Hardware deployment notes

This prototype runs entirely on a laptop webcam.  A production dispenser would
replace the software capture loop with:

| Laptop prototype | Production deployment |
|---|---|
| Continuous `while True` frame loop | IR break-beam sensor interrupt |
| Keypress `q` to exit | Watchdog / systemd service |
| `WEBCAM_INDEX` USB camera | Fixed-mount industrial camera |
| Keyboard `r` to capture background | Auto-capture on startup + before each dispense |
| Print to console | Serial/UART to ESP32 dispenser MCU |

The hardware-specific code (GPIO, stepper motors, ESP32 serial) is out of
scope for this stage.  The `# NOTE: In a real deployment …` comments in
`infer_webcam.py` mark the exact lines where the IR sensor trigger would plug in.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `tensorflow` | 2.15.0 | MobileNetV3 training + TFLite export |
| `opencv-python` | 4.9.0.80 | Frame capture, drawing, image I/O |
| `numpy` | 1.26.4 | Array operations |
| `Pillow` | 10.3.0 | Synthetic image generation |
| `tqdm` | 4.66.2 | Progress bars |
| `requests` | 2.31.0 | HTTP download helper |

No Raspberry Pi libraries, GPIO drivers, or hardware-specific dependencies.

---

## License

For course / educational use.  The NIH PIR dataset is subject to the NLM data
use agreement; see https://pir.nlm.nih.gov/ for terms.
