"""
preprocess.py
=============
Image preprocessing helpers shared by the training and inference pipelines.

Key design choice: the MobileNetV3-Large model is built with
  include_preprocessing=True
which means the model's first layer is a Rescaling layer that converts
pixel values from [0, 255] → [-1, 1] internally.  Therefore, all functions
here return float32 arrays with values in [0, 255] — no manual normalisation
is performed outside the model.

Public API
----------
  preprocess_frame(bgr_frame, reference_frame, enable_bg_subtraction)
      Main entry point for live webcam inference.

  preprocess_image_path(path, reference_frame, enable_bg_subtraction)
      Load an image from disk and apply the same pipeline.

  subtract_background(frame, reference, threshold)
      Optional: mask out pixels that match the empty-tray reference image.

  load_reference_background(path)
      Load a saved reference image, or return None if not found.
"""

import os
import sys
from typing import Optional

import cv2
import numpy as np

# ── allow running standalone or as part of the package ──────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import BG_DIFF_THRESHOLD, ENABLE_BG_SUBTRACTION, IMAGE_SIZE  # noqa: E402


# ===========================================================================
# Core resize + colour conversion
# ===========================================================================

def resize_and_convert(bgr: np.ndarray) -> np.ndarray:
    """
    Resize a BGR uint8 OpenCV image to IMAGE_SIZE and convert to RGB float32.

    Output range: [0, 255] float32.
    The model's internal Rescaling layer handles the final [-1, 1] conversion,
    so we deliberately stop at [0, 255] here.

    Parameters
    ----------
    bgr : np.ndarray
        BGR uint8 array of any spatial size, shape (H, W, 3).

    Returns
    -------
    np.ndarray
        RGB float32 array of shape (IMAGE_SIZE[1], IMAGE_SIZE[0], 3).
    """
    w, h = IMAGE_SIZE  # IMAGE_SIZE is (width, height)
    resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32)


# ===========================================================================
# Background subtraction (optional)
# ===========================================================================

def load_reference_background(path: str) -> Optional[np.ndarray]:
    """
    Load a reference 'empty tray' image from disk.

    Returns the BGR uint8 array, or None if the file does not exist
    (this is a non-fatal condition — callers should just skip BG subtraction).
    """
    if not os.path.exists(path):
        return None
    ref = cv2.imread(path)
    return ref  # may be None if OpenCV cannot decode the file


def subtract_background(
    frame: np.ndarray,
    reference: np.ndarray,
    threshold: int = BG_DIFF_THRESHOLD,
) -> np.ndarray:
    """
    Simple absolute-difference background subtraction.

    Computes the per-pixel absolute difference between frame and reference,
    thresholds it to produce a binary foreground mask, then zeros out all
    background pixels in frame.

    Parameters
    ----------
    frame     : BGR uint8 current frame.
    reference : BGR uint8 reference 'empty tray' image.
                Will be resized to match frame if sizes differ.
    threshold : Minimum per-pixel absolute difference (in intensity) to count
                a pixel as foreground.  Lower → more sensitive; higher → less.

    Returns
    -------
    np.ndarray
        BGR uint8 frame with background pixels set to 0 (black).

    Hardware note
    -------------
    In a real deployment, this function would be called once per dispense
    event, triggered by the IR break-beam sensor.  The reference image would
    be captured immediately *before* the pill is dispensed so the background
    model is always fresh and well-matched to current lighting conditions.
    """
    # Resize reference to match frame if necessary
    if frame.shape != reference.shape:
        reference = cv2.resize(reference, (frame.shape[1], frame.shape[0]))

    # Compute absolute difference and convert to greyscale
    diff      = cv2.absdiff(frame, reference)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Threshold to get a binary mask (255 = foreground, 0 = background)
    _, mask = cv2.threshold(gray_diff, threshold, 255, cv2.THRESH_BINARY)

    # Morphological cleanup: remove tiny noise spots and fill small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,   kernel)  # remove noise
    mask   = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)  # fill edges

    # Apply mask to all three channels
    mask_3ch = cv2.merge([mask, mask, mask])
    return cv2.bitwise_and(frame, mask_3ch)


# ===========================================================================
# Public preprocessing pipeline
# ===========================================================================

def preprocess_frame(
    bgr_frame: np.ndarray,
    reference_frame: Optional[np.ndarray] = None,
    enable_bg_subtraction: bool = ENABLE_BG_SUBTRACTION,
) -> np.ndarray:
    """
    Full preprocessing pipeline for a live BGR webcam frame.

    Pipeline
    --------
    1. (Optional) Background subtraction against a reference empty-tray image.
    2. Resize to IMAGE_SIZE (224 × 224).
    3. Convert BGR → RGB.
    4. Cast to float32, values in [0, 255].

    Parameters
    ----------
    bgr_frame             : BGR uint8 frame from cv2.VideoCapture.read().
    reference_frame       : BGR uint8 reference background (None = skip BG sub).
    enable_bg_subtraction : If False, step 1 is always skipped.

    Returns
    -------
    np.ndarray of shape (224, 224, 3) dtype float32, ready for model input.
    Wrap in np.expand_dims(result, axis=0) before feeding to the interpreter.
    """
    frame = bgr_frame.copy()  # avoid mutating caller's array

    # Step 1: optional background subtraction
    if enable_bg_subtraction and reference_frame is not None:
        frame = subtract_background(frame, reference_frame)

    # Steps 2–4: resize, colour-convert, cast
    return resize_and_convert(frame)


def preprocess_image_path(
    image_path: str,
    reference_frame: Optional[np.ndarray] = None,
    enable_bg_subtraction: bool = ENABLE_BG_SUBTRACTION,
) -> np.ndarray:
    """
    Load an image from disk and run the full preprocessing pipeline.

    Convenience wrapper around preprocess_frame() for static-image inference
    and for tests that need to load from a file path.

    Raises
    ------
    FileNotFoundError : if image_path does not exist on disk.
    ValueError        : if OpenCV cannot decode the file (corrupted / unsupported format).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(
            f"OpenCV could not read image: {image_path}\n"
            "Check that the file is a valid JPEG or PNG."
        )

    return preprocess_frame(bgr, reference_frame, enable_bg_subtraction)
