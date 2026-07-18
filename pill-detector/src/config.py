"""
config.py
=========
Central configuration for the pill-detector pipeline.

Edit values here — no need to touch other source files for typical tuning.
All paths are resolved relative to the repo root so the project works
regardless of which directory you run the scripts from.
"""

import os

# ---------------------------------------------------------------------------
# Paths — resolved from the repo root (one level above this file's folder)
# ---------------------------------------------------------------------------
ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

KERAS_MODEL_PATH  = os.path.join(MODELS_DIR, "pill_classifier.keras")
TFLITE_MODEL_PATH = os.path.join(MODELS_DIR, "pill_classifier.tflite")
DB_PATH           = os.path.join(ROOT_DIR, "predictions.db")
REFERENCE_IMAGE_PATH = os.path.join(ROOT_DIR, "reference_bg.jpg")

# ---------------------------------------------------------------------------
# Class labels
# Must match the subfolder names under data/ exactly.
# "unknown" must remain the last entry; its index matches the model output.
# To add a new class: add a folder under data/, add the name here, retrain.
# ---------------------------------------------------------------------------
CLASS_LABELS  = ["capsule_red", "oval_orange", "round_white", "unknown"]
NUM_CLASSES   = len(CLASS_LABELS)
UNKNOWN_LABEL = "unknown"

# ---------------------------------------------------------------------------
# Image dimensions
# MobileNetV3-Large expects 224 × 224 × 3 RGB input.
# ---------------------------------------------------------------------------
IMAGE_SIZE   = (224, 224)   # (width, height) — equal, so also (H, W)
NUM_CHANNELS = 3

# ---------------------------------------------------------------------------
# Inference confidence threshold
# Predictions whose top-1 softmax probability is below this value are
# reported as "unknown / flagged for review" regardless of the top class.
# Raise to be more conservative; lower to allow more uncertain guesses through.
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.70

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE       = 32
VALIDATION_SPLIT = 0.20   # 20 % of each class held out for validation

# Phase 1 — train only the new classification head (backbone frozen)
EPOCHS_HEAD_ONLY = 15
LR_HEAD_ONLY     = 1e-3

# Phase 2 — fine-tune the top N backbone layers at a much lower learning rate
EPOCHS_FINE_TUNE = 15
LR_FINE_TUNE     = 1e-5
FINE_TUNE_LAYERS = 30     # number of layers from the top of the backbone to unfreeze

# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------
WEBCAM_INDEX    = 0    # 0 = default / first webcam; increment if you have multiple
FRAME_DELAY_MS  = 30   # milliseconds between display updates (~33 fps cap)

# ---------------------------------------------------------------------------
# SQLite prediction logging
# ---------------------------------------------------------------------------
ENABLE_LOGGING = True   # Set False to skip all DB writes globally

# ---------------------------------------------------------------------------
# Background subtraction (optional preprocessing step)
# ---------------------------------------------------------------------------
ENABLE_BG_SUBTRACTION = False   # Toggle True once you have a reference image
# REFERENCE_IMAGE_PATH is defined above under Paths.
BG_DIFF_THRESHOLD = 30          # per-pixel abs-difference threshold for foreground mask

# ---------------------------------------------------------------------------
# Dataset preparation targets (used by prepare_dataset.py)
# ---------------------------------------------------------------------------
IMAGES_PER_KNOWN_CLASS   = 200   # images to copy per known class from the NIH dataset
IMAGES_PER_UNKNOWN_CLASS = 400   # images to use for the "unknown" negative class

# NIH PIR metadata: shape + color combos used to assign each known class.
# Keys must match CLASS_LABELS (excluding "unknown").
# Values are lists so multiple synonyms in the metadata are accepted.
CLASS_SHAPE_COLOR = {
    # "RED, WHITE" (two-tone) is included alongside pure "RED" because the
    # real NIH/NLM dataset has very few pure-red capsules (~18 records) but
    # many more red/white two-tone capsules (~15 more) -- broadening the
    # match keeps capsule_red from being starved of training images.
    "capsule_red": {"shape": ["CAPSULE"],       "color": ["RED", "MAROON", "SCARLET", "RED, WHITE"]},
    "oval_orange": {"shape": ["OVAL"],           "color": ["ORANGE", "PEACH"]},
    "round_white": {"shape": ["ROUND", "CIRCLE"], "color": ["WHITE"]},
}
