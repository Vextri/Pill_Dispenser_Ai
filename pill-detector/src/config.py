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
#
# v2: switched from broad shape/color categories to specific medications
# (identified by RxCUI in the NIH/NLM C3PI reference set -- see
# CLASS_SHAPE_COLOR below). Chosen for maximum visual separability given how
# few real reference photos exist per medication (2 photos/product in this
# dataset release): 4 distinct shapes, and the 3 ovals are disambiguated by
# 3 different colors.
# ---------------------------------------------------------------------------
CLASS_LABELS  = [
    "indomethacin_25mg",
    "amlodipine_5mg",
    "hydrochlorothiazide_50mg",
    "pantoprazole_40mg",
    "naproxen_500mg",
    "clopidogrel_75mg",
    "tylenol_acetaminophen",
    "unknown",
]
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
BATCH_SIZE       = 8     # dropped from 32 -- v2 dataset averages ~15 images/known-class,
                          # too small for meaningful gradient batches at 32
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
#
# v2 note: the C3PI *Reference* set (this dataset release) ships only 2 real
# photos per medication (RxNav + NLM angle), so no single medication reaches
# more than 20 images -- IMAGES_PER_KNOWN_CLASS is set to take everything
# available per class rather than a large target. IMAGES_PER_UNKNOWN_CLASS
# was cut from 400 to 120 to match: with ~16 images/known-class average,
# keeping 400 "unknown" images would create a ~25:1 class imbalance instead
# of the previous, much healthier ~2:1.
# ---------------------------------------------------------------------------
IMAGES_PER_KNOWN_CLASS   = 20    # images to copy per known class (dataset max is ~20/class)
IMAGES_PER_UNKNOWN_CLASS = 120   # images to use for the "unknown" negative class

# NIH/NLM C3PI metadata used to assign each known class.
# Primary key is "rxcui" (RxNorm Concept Unique Identifier) -- the
# authoritative same-drug-product ID -- since shape/color alone cannot
# reliably identify a *specific* medication (many different drugs share the
# same shape+color). shape/color/name are kept for documentation and as a
# human-readable cross-check; prepare_dataset.py matches on rxcui.
# Keys must match CLASS_LABELS (excluding "unknown").
CLASS_SHAPE_COLOR = {
    "indomethacin_25mg": {
        "rxcui": ["197817"], "shape": ["CAPSULE"], "color": ["GREEN"],
        "name": "Indomethacin 25 MG Oral Capsule",
    },
    "amlodipine_5mg": {
        "rxcui": ["197361"], "shape": ["OCTAGON"], "color": ["WHITE"],
        "name": "Amlodipine 5 MG Oral Tablet",
    },
    "hydrochlorothiazide_50mg": {
        "rxcui": ["197770"], "shape": ["ROUND"], "color": ["ORANGE"],
        "name": "Hydrochlorothiazide 50 MG Oral Tablet",
    },
    "pantoprazole_40mg": {
        "rxcui": ["314200"], "shape": ["OVAL"], "color": ["YELLOW"],
        "name": "pantoprazole 40 MG Delayed Release Oral Tablet",
    },
    "naproxen_500mg": {
        "rxcui": ["198014"], "shape": ["OVAL"], "color": ["RED"],
        "name": "Naproxen 500 MG Oral Tablet",
    },
    "clopidogrel_75mg": {
        "rxcui": ["309362"], "shape": ["OVAL"], "color": ["PINK"],
        "name": "clopidogrel 75 MG Oral Tablet",
    },
}
