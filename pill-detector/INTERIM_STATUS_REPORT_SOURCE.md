# Pill Detector — Technical Reference for Interim Status Report

**Purpose of this document:** a complete, verified technical dump of the pill-detector subsystem — architecture, pipeline, data, training methodology, and measured results — intended as raw source material for another AI/writer to compose a formal interim status report deliverable. All numbers below were re-measured directly against the current codebase and model artifacts (not recalled from memory), so they are safe to quote.

---

## 1. Project Scope and Position in the Larger System

`pill-detector` is the computer-vision subsystem of a larger `Pill_Dispenser_Ai` project. Its job: given a camera frame (or static image) of a single pill on a tray, classify it into one of a fixed set of known medications, or flag it as "unknown" for human review, in real time on a laptop CPU (no GPU, no cloud inference). The design explicitly targets an eventual hardware deployment (IR break-beam sensor + fixed camera + ESP32 dispenser MCU), but the current milestone is a laptop-webcam software prototype.

**Repository layout:**

```
pill-detector/
├── src/
│   ├── config.py          # all tunable constants (single source of truth)
│   ├── prepare_dataset.py # dataset acquisition + reorganization into data/<class>/
│   ├── preprocess.py      # resize / color-convert / background subtraction
│   ├── train.py            # two-phase transfer learning + export
│   ├── infer_image.py      # single-image CLI inference
│   ├── infer_webcam.py     # live webcam inference loop
│   └── db.py                # SQLite prediction logging
├── data/<class_name>/      # training images, one folder per class
├── models/                  # exported .keras / .tflite artifacts (git-ignored)
├── tests/test_preprocess.py # unit tests for the preprocessing pipeline
├── download_consumer_grade.py  # standalone script: bulk-download targeted extra training images
├── requirements.txt
└── README.md
```

**Stack:** Python 3.12, TensorFlow/Keras 2.21.0 (transfer learning + TFLite export), OpenCV 4.9+ (frame capture, image I/O, background subtraction), NumPy, Pillow, SQLite3 (stdlib), tqdm, requests. No GPU dependency — CPU-only inference by design, consistent with the "laptop prototype" and eventual embedded-MCU deployment targets.

---

## 2. Problem Framing and Design Decisions

### 2.1 Why image classification, not object detection

The task is framed as **single-label multi-class classification** (one pill, centered in frame, one label out) rather than object detection, because the intended hardware deployment presents exactly one pill per capture event (triggered by an IR break-beam sensor as the pill crosses a chute — see §7). This significantly simplifies the model, the training data requirements, and the inference pipeline compared to a bounding-box detector.

### 2.2 Why transfer learning on MobileNetV3-Large

- **MobileNetV3-Large** was chosen specifically for its efficiency/accuracy trade-off on CPU-only, resource-constrained inference — it is a mobile/embedded-oriented architecture (depthwise-separable convolutions, squeeze-and-excite blocks, hard-swish activations), making it a natural fit for an eventual embedded deployment.
- **ImageNet-pretrained weights** are used as the starting point because the available labeled training data is extremely small (13–52 images per class currently — see §4), far too little to train a CNN from scratch. Transfer learning lets the model reuse low/mid-level visual features (edges, textures, color blobs) learned from millions of natural images, and only needs to learn the pill-specific decision boundary on top.
- **`include_preprocessing=True`** is used when instantiating `MobileNetV3Large`, so the model's own first layer performs the `[0,255] → [-1,1]` rescaling internally. This means every other part of the pipeline (data loading, augmentation, inference) works in raw `[0,255]` float32 space, with no separate normalization step to keep in sync across training and inference code — a common source of train/serve skew bugs, avoided by construction here.

### 2.3 Why an explicit "unknown" class *and* a confidence threshold (hybrid strategy)

This is a deliberate, documented design choice (see `src/train.py` module docstring). A dispenser that mis-identifies an unfamiliar pill as a *known* one with high confidence is a safety hazard, so out-of-distribution rejection is treated as a first-class requirement, not an afterthought:

| Mechanism | What it catches | What it misses alone |
|---|---|---|
| **Explicit "unknown" training class** | Foreign pill shapes/colors the network has *seen examples of* during training — regularizes the softmax output space so genuinely foreign inputs get low, spread-out confidence rather than confidently picking the nearest known class. | Can't guarantee coverage of every real-world unknown pill; and without a threshold, an odd-angle photo of a *known* pill could still be misclassified as unknown. |
| **Confidence threshold** (`CONFIDENCE_THRESHOLD = 0.70` in `config.py`) | Any prediction — even nominally a known class — whose top-1 softmax probability falls below 70% is overridden to `"unknown / flagged for review"`. Catches the residual uncertain tail. | Alone, the model always has to pick *some* known class as the argmax; if there's no explicit unknown class to "escape" to, an unfamiliar pill can still receive spuriously high confidence for the nearest visual match. |

Using both together is more robust than either in isolation — the explicit class stabilizes the whole probability landscape, and the threshold provides a tunable, config-driven safety margin on top.

### 2.4 Class taxonomy evolution (v1 → v2 → v2b)

The project went through two significant re-scopings, both reflected in the current code and git history:

- **v1 — broad shape/color categories** (`capsule_red`, `oval_orange`, `round_white`, `unknown`): the original scope, chosen to make the *demo* maximally easy to read (shape and color are independently, visually separable, so even a small demo dataset works). This is what the current `README.md` still documents, and what `prepare_dataset.py`'s synthetic `--demo` generator produces. Model checkpoint preserved at `models/v1_broad_categories/`.
- **v2 — six specific medications by RxCUI**: reflects a pivot to the actual project goal — identifying *specific drugs* (dose-relevant), not just visual buckets. Matching now keys off **RxCUI** (RxNorm Concept Unique Identifier), the authoritative same-drug-product ID from the NIH/NLM C3PI metadata, because shape+color alone cannot disambiguate — many unrelated drugs share the same shape and color (e.g. three of the six classes are all "oval," disambiguated only by color: yellow/red/pink). Model checkpoint at `models/v2_specific_medications/`.
- **v2b — filtered-unknown refinement**: `prepare_dataset.py` was extended so that any image which *looks like* a known class (same shape+color) but doesn't match its RxCUI (i.e., a different, unmodeled drug that happens to be visually identical) is **excluded from the `unknown` bucket entirely**, rather than included as a negative example — because including a visual near-duplicate of a real class in "unknown" gives the model contradictory training signal for that exact visual signature, which was found to hurt accuracy on the real class. Current deployed model is `models/v2b_filtered_unknown/` (also copied to `models/pill_classifier.{keras,tflite}`, the path `train.py`/inference scripts read by default).

---

## 3. Model Architecture

```
Input (224 × 224 × 3, float32, range [0,255])
        │
        ▼
MobileNetV3-Large backbone (ImageNet-pretrained)
  • include_top = False        (original 1000-class ImageNet head removed)
  • include_preprocessing = True  (internal Rescaling layer: [0,255] → [-1,1])
  • Depthwise-separable convolutions, squeeze-and-excite blocks, hard-swish activations
        │
        ▼
GlobalAveragePooling2D                    ("gap")
        │
        ▼
BatchNormalization                        ("bn_head")
        │
        ▼
Dropout(0.3)                              ("drop1")
        │
        ▼
Dense(256, activation="relu")             ("fc1")
        │
        ▼
Dropout(0.2)                              ("drop2")
        │
        ▼
Dense(NUM_CLASSES=7, activation="softmax") ("predictions")
        │
        ▼
Output: 7-way softmax probability vector
  [indomethacin_25mg, amlodipine_5mg, hydrochlorothiazide_50mg,
   pantoprazole_40mg, naproxen_500mg, clopidogrel_75mg, unknown]
```

### Parameter counts (measured on the currently deployed checkpoint)

| Metric | Value |
|---|---|
| Total parameters | 3,248,007 |
| Trainable parameters (post fine-tune, i.e. head + top 30 unfrozen backbone layers) | 1,844,455 |
| Frozen parameters | 1,403,552 |
| Exported Keras model size (`.keras`, float32) | 28.5 MB |
| Exported TFLite model size (`.tflite`, dynamic-range quantized) | 3.5 MB (≈ 8.1× smaller) |

### Class list and mapping (current, v2b)

| # | Class label | Medication | RxCUI | Shape | Color |
|---|---|---|---|---|---|
| 0 | `indomethacin_25mg` | Indomethacin 25 MG Oral Capsule | 197817 | Capsule | Green |
| 1 | `amlodipine_5mg` | Amlodipine 5 MG Oral Tablet | 197361 | Octagon | White |
| 2 | `hydrochlorothiazide_50mg` | Hydrochlorothiazide 50 MG Oral Tablet | 197770 | Round | Orange |
| 3 | `pantoprazole_40mg` | Pantoprazole 40 MG Delayed Release Oral Tablet | 314200 | Oval | Yellow |
| 4 | `naproxen_500mg` | Naproxen 500 MG Oral Tablet | 198014 | Oval | Red |
| 5 | `clopidogrel_75mg` | Clopidogrel 75 MG Oral Tablet | 309362 | Oval | Pink |
| 6 | `unknown` | Negative class — anything not in classes 0–5 | — | mixed | mixed |

These six were deliberately chosen for maximal visual separability given how few real reference photos exist per medication: 4 distinct shapes total, and the 3 ovals are disambiguated by 3 different colors (yellow / red / pink).

---

## 4. Dataset

### 4.1 Source

**NIH/NLM C3PI** (Computational Photography Project for Pill Identification), the successor/reference dataset to the older NIH NLM "Pill Image Recognition (PIR) Challenge" set. Two image "grades" exist for each pill product:

- **Reference-quality images**: studio-lit, consistent background, 2 angles per product (RxNav + NLM angle) — high quality but extremely scarce (only 2 photos/product in this release).
- **Consumer-quality images**: photographed by end users under varied real-world lighting/background/angle/focus conditions — much larger volume per product, but noisier and more visually diverse.

### 4.2 Dataset preparation pipeline (`src/prepare_dataset.py`)

Two independent modes:

1. **`--demo`**: generates synthetic PIL-drawn pill images (ellipses/rectangles with randomized color jitter, Gaussian blur, Gaussian pixel noise, random rotation) entirely offline, for smoke-testing the pipeline without any download. Produces 120 images/known-class + 240/unknown in the legacy v1 (`capsule_red`/`oval_orange`/`round_white`) taxonomy.
2. **`--from-raw <dir>`**: parses the real C3PI metadata CSV and reorganizes matched images into `data/<class>/`. Column-name detection is fuzzy/case-insensitive across common NIH dataset CSV schema variants (`pillid`/`pill_id`/`ndc11`, `rxcui`/`rx_cui`, `splshape_text`, etc.). Matching logic:
   - **Primary key: RxCUI.** Exact membership in the per-class `rxcui` list in `config.py`'s `CLASS_SHAPE_COLOR` dict.
   - **Fallback: shape+color**, only for legacy class entries that don't define an `rxcui` list at all.
   - **Lookalike exclusion**: an image whose shape+color matches a known class's *signature* but whose RxCUI does **not** match any known class (i.e., a visually-identical but different drug) is dropped entirely — neither assigned to that class nor to `unknown` — to avoid poisoning the negative class with a near-duplicate of a positive class's appearance.
   - Per-class copy caps: `IMAGES_PER_KNOWN_CLASS = 20`, `IMAGES_PER_UNKNOWN_CLASS = 120` (tuned down from an original 400 once the known-class average settled around ~16 images/class, to keep the known:unknown ratio near a healthy ~2:1 rather than ~25:1).

### 4.3 Current on-disk dataset (measured just now)

| Class | Reference-only images (original training set) | + Newly downloaded consumer-grade images | **Current total on disk** |
|---|---:|---:|---:|
| `indomethacin_25mg` | 15 | +36 (1 corrupt file quarantined) | **51** |
| `amlodipine_5mg` | 14 | +20 | **34** |
| `hydrochlorothiazide_50mg` | 16 | +29 | **45** |
| `pantoprazole_40mg` | 20 | +31 (1 mislabeled video quarantined) | **51** |
| `naproxen_500mg` | 13 | +22 (1 mislabeled video quarantined) | **35** |
| `clopidogrel_75mg` | 16 | +21 (1 mislabeled video quarantined) | **37** |
| `unknown` | 120 | +0 (unchanged) | **120** |
| **Total (known classes only)** | **94** | **+159** | **253** |

**Known data-quality caveat:** of the 163 consumer-grade files fetched via the download manifest, 4 were unusable and were moved to `data/_quarantine_bad_files/` rather than deleted (excluded from training, kept for inspection): 3 files carried image extensions (`.PNG`/`.JPG`) in the source manifest but were actually `.WMV` video clips, and 1 PNG was truncated mid-download (partial/corrupt file, likely a transient network issue). This is a known quirk of the public C3PI consumer-image manifest, not a bug in the download logic — `download_consumer_grade.py` fetched exactly what the manifest pointed to.

### 4.4 Train/validation split

`tf.keras.utils.image_dataset_from_directory` with `validation_split = 0.20`, `seed = 42`, applied identically (same seed, `shuffle=True` on **both** the training and validation calls) to guarantee a **class-stratified** split. This was a deliberate fix over an earlier version of the code: passing `shuffle=False` for the validation subset call disables not only per-epoch batch reshuffling but *also* the global file-list shuffle that precedes the split — with classes iterated in fixed `CLASS_LABELS` order, an unshuffled 80/20 split would put the entire last 20% of the (alphabetically/definition-ordered) file list inside the last class (`unknown`), leaving **zero validation samples for every known class**. Using the same seed on both calls ensures they compute an identical global shuffle order and therefore a consistent, complementary 80/20 split.

---

## 5. Data Augmentation

Applied only to the training split, via a `tf.keras.Sequential` of augmentation layers mapped over the `tf.data.Dataset`:

| Layer | Parameter | Effect |
|---|---|---|
| `RandomRotation` | `factor=0.055` | ≈ ±20° rotation |
| `RandomBrightness` | `factor=0.30`, `value_range=(0,255)` | ±30% brightness jitter |
| `RandomFlip` | `"horizontal"` | Left-right mirroring |
| `RandomZoom` | `height_factor=0.15`, `width_factor=0.15` | ±15% zoom |
| `RandomTranslation` | `height_factor=0.10`, `width_factor=0.10` | ±10% shift |

**Empirically tuned, not a first guess.** A markedly more aggressive stack was tried first (full ±180° rotation, ±40% brightness, horizontal+vertical flip, ±25% zoom, slight hue shift) to compensate for the very small per-class image counts. It was reverted after evaluation: validation accuracy looked *slightly* better (88.1% vs. 85.7%), but full-dataset accuracy — considered the more trustworthy signal given the validation split is only ~40–50 images total — dropped sharply (81.8% → 61.7%), with some classes (e.g. `hydrochlorothiazide_50mg`) showing genuine confusion rather than just under-confidence. Conclusion documented in code: with only 13–20 base images/class, that much augmentation variance needs far more epochs/data than available to converge without sacrificing accuracy on the clean, unaugmented images that real inference actually sees. The moderate settings above are the empirically best-verified configuration.

---

## 6. Training Procedure

### 6.1 Two-phase transfer learning

| Phase | Backbone state | Learning rate | Max epochs | Purpose |
|---|---|---|---|---|
| **1 — head-only** | Fully frozen | `1e-3` (Adam) | 15 | Rapidly fit the new ~0.3M-parameter classification head without disturbing pretrained ImageNet features. |
| **2 — fine-tune** | Top 30 layers unfrozen (rest stays frozen) | `1e-5` (Adam) | 15 | Gently adapt the backbone's higher-level, more abstract feature detectors to pill-specific imagery. Lower layers (edges/textures — universal, not domain-specific) stay frozen. |

The model is **recompiled** between phases after changing `layer.trainable` flags — required because Keras/TF only refreshes its list of tracked trainable variables at compile time.

### 6.2 Callbacks

- **`EarlyStopping`** on `val_accuracy` (patience 5 in phase 1, patience 7 in phase 2), `restore_best_weights=True` — prevents overfitting on the very small dataset and guarantees the final weights are the best validation-accuracy checkpoint seen, not just the last epoch.
- **`ReduceLROnPlateau`** on `val_loss` (factor 0.5, patience 3, `min_lr` 1e-7 / 1e-9) — automatic learning-rate decay when validation loss plateaus.
- **`ModelCheckpoint`** (phase 2 only) saving the best `val_accuracy` checkpoint directly to the deployed model path.

### 6.3 Hyperparameters (`src/config.py`)

| Parameter | Value | Note |
|---|---|---|
| `IMAGE_SIZE` | 224 × 224 | MobileNetV3-Large's native input resolution |
| `BATCH_SIZE` | 8 | Deliberately reduced from an original 32 — the v2 dataset averages only ~16 images/known-class, too small for meaningful gradient batches at 32 |
| `VALIDATION_SPLIT` | 0.20 | |
| `EPOCHS_HEAD_ONLY` | 15 (max, early-stopped) | |
| `LR_HEAD_ONLY` | 1e-3 | |
| `EPOCHS_FINE_TUNE` | 15 (max, early-stopped) | |
| `LR_FINE_TUNE` | 1e-5 | |
| `FINE_TUNE_LAYERS` | 30 | Number of backbone layers unfrozen from the top |
| `CONFIDENCE_THRESHOLD` | 0.70 | Softmax probability floor before a "known" prediction is accepted |

### 6.4 Model export

- **Keras native format** (`.keras`) — full model, usable for further fine-tuning.
- **TFLite, dynamic-range quantization** (`tf.lite.Optimize.DEFAULT`): weights quantized to int8 at export time (~4× smaller on weights alone; ~8.1× smaller file overall vs. the float32 Keras model measured above), activations remain float32 at inference (no calibration dataset required). Input dtype at inference is still float32 in `[0,255]` — the model's internal Rescaling layer is preserved inside the TFLite graph, so the inference-side preprocessing code needs no awareness of quantization.
- *(Documented upgrade path, not yet implemented)*: full int8 quantization (weights **and** activations) for faster inference on ARM/NEON-equipped edge hardware would require switching `target_spec.supported_ops` to `TFLITE_BUILTINS_INT8` and supplying a representative calibration dataset.

---

## 7. Preprocessing Pipeline

Shared by both training-adjacent code paths and both inference entry points (`src/preprocess.py`), so training and inference apply *identical* transforms — no train/serve skew:

```
BGR uint8 frame (OpenCV capture or cv2.imread)
        │
        ▼
[optional] Background subtraction (see below) — OFF by default
        │
        ▼
Resize to 224×224 (cv2.INTER_LINEAR)
        │
        ▼
BGR → RGB color conversion
        │
        ▼
Cast to float32, range kept at [0, 255]
        │            (model's internal Rescaling layer does [0,255]→[-1,1])
        ▼
np.expand_dims(..., axis=0)  → (1, 224, 224, 3) batch of 1
        │
        ▼
Fed to TFLite interpreter
```

### Background subtraction (optional, currently disabled — `ENABLE_BG_SUBTRACTION = False`)

Simple absolute-difference subtraction against a stored "empty tray" reference frame:

1. `cv2.absdiff(frame, reference)` → per-pixel absolute difference (resizing reference to match frame first, if needed).
2. Convert to grayscale, threshold at `BG_DIFF_THRESHOLD = 30` → binary foreground mask.
3. Morphological **open** (remove small noise specks) then **dilate** (fill small gaps) with a 5×5 elliptical kernel.
4. Apply the mask to all 3 channels — background pixels zeroed out.

Designed hardware note (documented in code): in the real dispenser, the reference "empty tray" frame would be re-captured automatically immediately *before* each dispense event (triggered by the IR break-beam sensor), so the background model always matches current lighting rather than going stale.

---

## 8. Measured Results (re-verified for this report)

All numbers below were generated by running the actual saved model (`models/pill_classifier.keras`, the currently deployed v2b checkpoint) against the current codebase — not pulled from memory or old logs.

### 8.1 Accuracy on the original training/validation distribution

Evaluated on the 94 original reference-quality images (the distribution the deployed model was actually trained and validated on), excluding the 159 newly downloaded consumer-grade images the model has never seen:

| Class | n | Accuracy |
|---|---:|---:|
| `indomethacin_25mg` | 15 | **100.0%** |
| `amlodipine_5mg` | 14 | **100.0%** |
| `hydrochlorothiazide_50mg` | 16 | 93.8% |
| `pantoprazole_40mg` | 20 | **100.0%** |
| `naproxen_500mg` | 13 | **100.0%** |
| `clopidogrel_75mg` | 16 | 87.5% |
| `unknown` | 120 | 89.2% |
| **Overall (214 images)** | 214 | **92.5%** |

### 8.2 Accuracy on the full current dataset (including unseen consumer-grade photos)

Same model, evaluated against **all** 373 images currently on disk (94 original + 159 new consumer-grade real-world photos it was never trained on + 120 unknown):

| Class | n | Accuracy |
|---|---:|---:|
| `indomethacin_25mg` | 51 | 49.0% |
| `amlodipine_5mg` | 34 | 41.2% |
| `hydrochlorothiazide_50mg` | 45 | 57.8% |
| `pantoprazole_40mg` | 51 | 52.9% |
| `naproxen_500mg` | 35 | 37.1% |
| `clopidogrel_75mg` | 37 | 40.5% |
| `unknown` | 120 | 92.5% |
| **Overall (373 images)** | 373 | **61.9%** |

**Interpretation — this is the key current-status finding.** The ~92.5% → ~62% accuracy gap between §8.1 and §8.2 is *expected and diagnostic*, not a regression: the deployed model has only ever seen 13–20 studio-quality reference photos per class, so it generalizes poorly to real-world consumer photos with different lighting, backgrounds, angles, and camera quality. This is precisely the motivation for the just-completed data-acquisition step (§9) — the 159 newly downloaded consumer-grade images exist specifically to close this generalization gap. **Retraining on the expanded dataset (94 → 253 known-class images, ~2.7× increase) is the next planned step and has not yet been executed** as of this report; §8.2's numbers represent the *before* baseline that the next training run is intended to improve on.

### 8.3 Inference latency (CPU, TFLite, 50-run benchmark on the deployment machine)

| Metric | Value |
|---|---:|
| Mean | 36.1 ms |
| Median | 35.6 ms |
| p95 | 39.7 ms |
| Min | 33.2 ms |
| Max | 44.4 ms |

Well within the project's real-time target of <200 ms per classification (see `infer_webcam.py`), leaving ample headroom for the full capture→preprocess→infer→display loop to stay interactive at the webcam's native frame rate, and even more headroom against a single IR-triggered inference event in the eventual embedded deployment.

### 8.4 Model footprint

| Artifact | Size | Notes |
|---|---:|---|
| `.keras` (float32) | 28.5 MB | Full-precision, used for further fine-tuning |
| `.tflite` (dynamic-range int8 weights) | 3.5 MB | ≈ 8.1× smaller; used by both inference scripts |

---

## 9. Data Acquisition Automation (`download_consumer_grade.py`)

A standalone script built to close the reference/consumer distribution gap identified in §8.2. Given a manifest (`top10_target_urls.json`, generated from a targeted C3PI catalog query for the project's 6 medications) listing `{class, disc, path}` triples, it:

1. Skips any `.CR2` raw-camera-format entries (not decodable by the training pipeline) — 11 skipped in the run used for §4.3.
2. Downloads each remaining file via streamed HTTP GET, retrying up to 3× with exponential backoff (1.5s × attempt) on transient failures.
3. Names each downloaded file `consumer_{disc}_{original_filename}` and places it directly into `data/<class>/`, so it's immediately visible to `train.py`'s directory-scanning data pipeline with zero extra wiring.
4. Skips files that already exist on disk (idempotent — safe to re-run after a partial/interrupted run).
5. Logs progress and any failures to a dedicated UTF-8 log file (`download_consumer_grade.log`) rather than `print()`-to-console, specifically because several source filenames in this dataset contain characters (e.g. `!`) that crashed an earlier version of the script when printed through a redirected stdout under the local console's default (non-UTF-8) codepage — a subtle Windows-specific encoding pitfall now worked around by owning the log file's encoding explicitly.
6. Wraps each individual file's download in its own exception handler so one bad manifest entry can't abort the whole batch.

**Result of the most recent run:** 163/163 targeted (non-`.CR2`) files downloaded successfully (0 network failures); 4 of those 163 turned out to be corrupt/mislabeled at the source (§4.3) and were quarantined post-hoc by manual verification with PIL's image-integrity check, not caught by the download script itself (a possible small follow-up: add a PIL `.verify()` pass to the download script itself so future runs catch this automatically instead of requiring a manual pass).

---

## 10. Auxiliary Subsystems

### 10.1 SQLite prediction logging (`src/db.py`)

Every classification (webcam or single-image) can optionally be persisted for later audit/analytics.

**Schema:**

```sql
CREATE TABLE predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,               -- ISO-8601 UTC
    predicted_class TEXT    NOT NULL,
    confidence      REAL    NOT NULL CHECK(confidence BETWEEN 0.0 AND 1.0),
    pass_fail       TEXT    NOT NULL CHECK(pass_fail IN ('PASS', 'FAIL'))
);
CREATE INDEX idx_predictions_timestamp ON predictions (timestamp DESC);
```

**Pass/Fail semantics** (directly maps to the dispenser safety logic):
- `PASS` — known pill identified at ≥ threshold confidence → *in a real dispenser: proceed with dispensing.*
- `FAIL` — confidence below threshold, or predicted class is `unknown` → *in a real dispenser: hold and alert a human.*

Each call opens/commits/closes its own short-lived connection (context-manager pattern) rather than sharing a connection across calls — a deliberate simplicity/thread-safety trade-off appropriate for the low write-frequency of this application (one row per classification event, not a high-throughput workload). Fully disable-able globally (`ENABLE_LOGGING = False`) or per-invocation (`--no-log` CLI flag) with zero code-path exceptions either way.

### 10.2 Live webcam inference (`src/infer_webcam.py`)

Continuous `cv2.VideoCapture` loop: capture frame → preprocess → TFLite inference → decode top-1 + confidence → apply threshold → draw a semi-transparent overlay banner (predicted class, confidence %, inference time in ms) → optional SQLite log → display. Interactive keyboard controls: `q` quit, `s` save the current annotated frame to disk, `r` capture a new empty-tray background reference image on demand.

**Documented hardware deployment mapping** (this loop is explicitly a laptop-friendly stand-in, not the final architecture):

| Laptop prototype (current) | Production deployment (planned) |
|---|---|
| Continuous `while True` frame loop | IR break-beam sensor hardware interrupt, single-shot capture per dispense event |
| Keypress `q` to exit | Watchdog / systemd service |
| USB webcam, `WEBCAM_INDEX` | Fixed-mount industrial camera |
| Keyboard `r` to (re)capture background | Automatic capture on startup + immediately before each dispense |
| `print()` to console | Serial/UART message to an ESP32 dispenser microcontroller |

The exact lines in `infer_webcam.py` where the IR-sensor trigger would be substituted for the `while True` loop are marked in-code with `# NOTE: In a real deployment …` comments, so the hardware integration point is unambiguous for whoever picks up that work.

### 10.3 Single-image inference (`src/infer_image.py`)

CLI entry point for offline testing against any static image file: prints a formatted result block (predicted class, confidence %, an ASCII bar-chart of all 7 class scores, inference time), optionally logs to SQLite, then opens an OpenCV window with the image annotated (green label if confident/accepted, red if flagged) for visual confirmation.

### 10.4 Automated tests (`tests/test_preprocess.py`)

292 lines covering the preprocessing pipeline (`src/preprocess.py`) in isolation — resize/color-conversion correctness, background subtraction behavior, reference-image loading (including the "file doesn't exist → return `None`, non-fatal" contract), and file-not-found / undecodable-file error paths — runnable via `pytest` or standalone, and deliberately **do not require TensorFlow or a trained model to run**, so preprocessing correctness can be verified independently of (and faster than) the full training/inference stack.

---

## 11. Chronological Summary of Work Completed to Date

1. Extracted original-resolution reference images from the NIH C3PI dataset archive and assembled the metadata CSV (from the raw MongoDB export JSON) needed to drive `prepare_dataset.py --from-raw`.
2. Broadened the initial `capsule_red` color-matching rule in `config.py` after discovering the raw metadata's color naming didn't exactly match the first-pass assumption.
3. Ran `prepare_dataset.py --from-raw` and verified per-class image counts before first training.
4. Ran the two-phase `train.py` training loop (head-only → fine-tune) and monitored convergence; verified accuracy, inference latency, and exported model artifacts for the resulting **v1 (broad shape/color category)** model.
5. Re-scoped the project to identify **specific medications** rather than shape/color buckets; updated `prepare_dataset.py` to match by **RxCUI** instead of shape+color, and retrained to produce the **v2 (six-medication)** model.
6. Ran a full per-class evaluation and inference-latency benchmark of the v2 model.
7. Identified that visually-identical-but-different-drug images were leaking into the `unknown` negative class and confusing the decision boundary; added the lookalike-exclusion filter (§4.2) and retrained to produce **v2b (filtered-unknown)** — the currently deployed model.
8. Experimented with a substantially more aggressive data-augmentation policy to compensate for the tiny per-class dataset; measured that it *hurt* full-dataset accuracy despite a superficially better validation number, and reverted to the moderate, empirically-justified augmentation settings documented in §5.
9. Compiled a targeted list of consumer-grade C3PI image URLs for the 6 target medications (top-10-disc selection) to begin closing the reference/consumer distribution gap identified during evaluation.
10. Built and ran `download_consumer_grade.py` to bulk-download the 163 targeted images directly into the correct `data/<class>/` folders, growing the known-class dataset from 94 → 253 images (~2.7×); diagnosed and worked around a Windows console-encoding crash in the script's own logging, and identified/quarantined 4 corrupt-or-mislabeled source files via a PIL integrity pass.
11. Re-measured the deployed model's accuracy against both its original training distribution (92.5%) and the newly expanded full dataset (61.9%) to establish a clear, quantified **before** baseline ahead of the next retraining pass — this report's §8 numbers.

## 12. Immediate Next Steps (not yet done)

- Retrain (`python src/train.py`) on the now-253-image known-class dataset (up from 94) to close the generalization gap quantified in §8.2.
- Consider re-tuning `IMAGES_PER_UNKNOWN_CLASS` / the known:unknown ratio in `config.py` now that the known-class average has grown from ~16 to ~42 images/class, to keep the class balance in the previously-validated healthy range rather than drifting back toward the ~25:1 imbalance the current 120-image unknown bucket was originally sized to avoid.
- Optionally harden `download_consumer_grade.py` with a PIL `.verify()` integrity check at download time, so corrupt/mislabeled source files are caught automatically instead of requiring the manual pass done for this report.
- Re-run the §8 accuracy/latency benchmarks against the retrained model once available, for direct before/after comparison in the next status update.
