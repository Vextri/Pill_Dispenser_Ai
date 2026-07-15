"""
infer_webcam.py
===============
Live pill detection using the laptop webcam.

USAGE
-----
    python src/infer_webcam.py [--model PATH] [--cam INDEX] [--no-log]

Controls while the window is open
    q  —  quit
    s  —  save the current annotated frame to  frame_<timestamp>.jpg
    r  —  capture a new reference background for background subtraction

HOW IT WORKS
------------
Each camera frame is:
    1.  (Optional) background-subtracted against a stored reference image.
    2.  Resized to 224 × 224 and converted to RGB float32.
    3.  Fed to the TFLite interpreter.
    4.  Decoded: top class + confidence.  If confidence < CONFIDENCE_THRESHOLD
        the result is reported as "unknown / flagged for review".
    5.  Inference time is printed on-screen to confirm the <200 ms target.
    6.  (Optional) the prediction is logged to the SQLite database.

HARDWARE DEPLOYMENT NOTE
------------------------
In a full pill-dispenser deployment, the continuous 'while True' frame loop
below would be REPLACED by a hardware interrupt from an IR break-beam sensor
positioned above the pill tray.  When a pill crosses the beam (blocking the
IR signal), a single frame is captured and classified, and the result is
forwarded to the dispenser MCU (e.g. an ESP32) via serial/UART.
The keyboard-driven webcam loop is the laptop-friendly substitute for that
single-shot hardware trigger.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# ── allow running directly as  python src/infer_webcam.py  ──────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    CLASS_LABELS,
    CONFIDENCE_THRESHOLD,
    DB_PATH,
    ENABLE_BG_SUBTRACTION,
    ENABLE_LOGGING,
    FRAME_DELAY_MS,
    REFERENCE_IMAGE_PATH,
    TFLITE_MODEL_PATH,
    UNKNOWN_LABEL,
    WEBCAM_INDEX,
)
from src.db import log_prediction, setup_database  # noqa: E402
from src.preprocess import load_reference_background, preprocess_frame  # noqa: E402


# ===========================================================================
# TFLite model loading
# ===========================================================================

def load_tflite_model(model_path: str):
    """
    Load the TFLite flatbuffer, allocate tensors, and return the interpreter
    together with its input and output detail dicts.

    Raises FileNotFoundError with a clear message if the model has not been
    trained yet.
    """
    import tensorflow as tf

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"TFLite model not found: {model_path}\n\n"
            "Train the model first:\n"
            "    python src/prepare_dataset.py --demo\n"
            "    python src/train.py"
        )

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details()


# ===========================================================================
# Single-frame inference
# ===========================================================================

def run_inference(
    interpreter,
    input_details: list,
    output_details: list,
    preprocessed: np.ndarray,
) -> tuple:
    """
    Run a single inference pass on one preprocessed frame.

    Parameters
    ----------
    preprocessed : float32 ndarray of shape (224, 224, 3) in [0, 255].

    Returns
    -------
    (predicted_class : str, confidence : float, inference_ms : float)
    """
    # Add the batch dimension the model expects: (1, 224, 224, 3)
    input_data = np.expand_dims(preprocessed, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]["index"], input_data)

    t0 = time.perf_counter()
    interpreter.invoke()
    t1 = time.perf_counter()

    inference_ms = (t1 - t0) * 1000.0

    # Softmax output: shape (1, num_classes) → flatten to (num_classes,)
    output     = interpreter.get_tensor(output_details[0]["index"])[0]
    top_idx    = int(np.argmax(output))
    confidence = float(output[top_idx])

    # Apply confidence threshold (hybrid unknown strategy)
    if confidence < CONFIDENCE_THRESHOLD:
        predicted_class = f"{UNKNOWN_LABEL} / flagged for review"
    else:
        predicted_class = CLASS_LABELS[top_idx]

    return predicted_class, confidence, inference_ms


# ===========================================================================
# Overlay drawing
# ===========================================================================

# BGR colours for each class label used in the overlay text
_CLASS_COLORS = {
    "capsule_red":  (30,  30, 220),    # red
    "oval_orange":  (0,  140, 255),    # orange
    "round_white":  (210, 210, 210),   # light grey
    "unknown":      (0,  165, 255),    # amber / warning orange
}
_FLAGGED_COLOR = (0, 165, 255)  # amber for any "flagged" result


def draw_overlay(
    frame: np.ndarray,
    label: str,
    confidence: float,
    inference_ms: float,
) -> np.ndarray:
    """
    Draw the prediction result and timing info onto the frame.

    A semi-transparent dark banner at the top shows the predicted class and
    confidence.  Inference time appears top-right.  Control hints appear at
    the bottom.
    """
    h, w  = frame.shape[:2]
    color = _CLASS_COLORS.get(label, _FLAGGED_COLOR)

    # Semi-transparent banner at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 62), (0, 0, 0), thickness=-1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    # Prediction label + confidence
    label_text = f"{label}  ({confidence * 100:.1f}%)"
    cv2.putText(
        frame, label_text,
        (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA,
    )

    # Inference time (top-right corner)
    timing_text = f"{inference_ms:.1f} ms"
    cv2.putText(
        frame, timing_text,
        (w - 115, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (170, 170, 170), 1, cv2.LINE_AA,
    )

    # Controls hint (bottom)
    hint = "q=quit   s=save frame   r=capture background"
    cv2.putText(
        frame, hint,
        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 140, 140), 1, cv2.LINE_AA,
    )

    return frame


# ===========================================================================
# Main webcam loop
# ===========================================================================

def run_webcam(
    model_path: str = TFLITE_MODEL_PATH,
    cam_index: int = WEBCAM_INDEX,
    enable_logging: bool = ENABLE_LOGGING,
) -> None:
    """Open the webcam, run inference on every frame, and display results."""

    # ── Load the TFLite model ───────────────────────────────────────────────
    print(f"Loading TFLite model from {model_path} …")
    interpreter, input_details, output_details = load_tflite_model(model_path)
    print("  Model ready.")

    # ── Set up SQLite logging (if enabled) ──────────────────────────────────
    if enable_logging:
        setup_database(DB_PATH)
        print(f"  Logging predictions to: {DB_PATH}")

    # ── Load reference background (if available) ────────────────────────────
    ref_frame = load_reference_background(REFERENCE_IMAGE_PATH)
    if ref_frame is not None:
        print(f"  Reference background loaded from: {REFERENCE_IMAGE_PATH}")
    else:
        print("  No reference background found — background subtraction disabled.")
        print(f"  (Press 'r' in the window to capture one to {REFERENCE_IMAGE_PATH})")

    # ── Open the webcam ─────────────────────────────────────────────────────
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open webcam at index {cam_index}.\n"
            "Try --cam 1 (or 2) if you have multiple cameras, or check that\n"
            "no other application is holding the camera open."
        )

    print(f"\nWebcam opened (device index {cam_index}).")
    print("Press  q  to quit.\n")
    print(f"{'Class':<42} {'Conf':>6}  {'Time':>8}")
    print("─" * 62)

    # ── NOTE: In a real deployment, this loop is replaced by an interrupt ───
    # ── from the IR break-beam sensor (see module docstring).             ───
    while True:
        ret, frame = cap.read()
        if not ret:
            print("\nFailed to read frame — webcam disconnected?")
            break

        # Preprocess
        use_bg_sub = ENABLE_BG_SUBTRACTION and (ref_frame is not None)
        preprocessed = preprocess_frame(
            frame,
            reference_frame=ref_frame,
            enable_bg_subtraction=use_bg_sub,
        )

        # Classify
        label, confidence, inference_ms = run_inference(
            interpreter, input_details, output_details, preprocessed
        )

        # Console output (overwrite the same line)
        print(
            f"  {label:<40s}  {confidence*100:5.1f}%  {inference_ms:6.1f} ms",
            end="\r",
        )

        # Log to SQLite
        if enable_logging:
            flagged  = UNKNOWN_LABEL in label
            pass_fail = "FAIL" if flagged else "PASS"
            log_prediction(DB_PATH, label, confidence, pass_fail)

        # Draw and display
        annotated = draw_overlay(frame, label, confidence, inference_ms)
        cv2.imshow("Pill Detector — Live", annotated)

        # Keyboard controls
        key = cv2.waitKey(FRAME_DELAY_MS) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            ts       = time.strftime("%Y%m%d_%H%M%S")
            filename = f"frame_{ts}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"\n  Frame saved: {filename}")
        elif key == ord("r"):
            ref_frame = frame.copy()
            cv2.imwrite(REFERENCE_IMAGE_PATH, ref_frame)
            print(f"\n  Reference background captured: {REFERENCE_IMAGE_PATH}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n\nWebcam closed.")


# ===========================================================================
# CLI
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live pill detection via webcam.")
    p.add_argument(
        "--model",
        default=TFLITE_MODEL_PATH,
        help=f"Path to the .tflite model file (default: {TFLITE_MODEL_PATH}).",
    )
    p.add_argument(
        "--cam",
        type=int,
        default=WEBCAM_INDEX,
        help=f"Webcam device index (default: {WEBCAM_INDEX}).",
    )
    p.add_argument(
        "--no-log",
        action="store_true",
        help="Disable SQLite prediction logging for this run.",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()
    run_webcam(
        model_path=args.model,
        cam_index=args.cam,
        enable_logging=(not args.no_log),
    )


if __name__ == "__main__":
    main()
