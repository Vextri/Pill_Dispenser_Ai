"""
infer_image.py
==============
Classify a single image file using the trained TFLite model.

USAGE
-----
    python src/infer_image.py <image_path> [--model PATH] [--no-log]

Examples
--------
    python src/infer_image.py test_pill.jpg
    python src/infer_image.py data/round_white/round_white_0001.jpg
    python src/infer_image.py data/capsule_red/capsule_red_0042.jpg --no-log

OUTPUT
------
Prints a formatted result block showing:
  • Predicted class and confidence
  • A flagged-for-review warning if confidence is below the threshold
  • Score bar chart for all classes
  • Inference time

Then opens a cv2 window with the image annotated with the predicted label.
Press any key to close the window.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# ── allow running directly as  python src/infer_image.py  ───────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    CLASS_LABELS,
    CONFIDENCE_THRESHOLD,
    DB_PATH,
    ENABLE_BG_SUBTRACTION,
    ENABLE_LOGGING,
    REFERENCE_IMAGE_PATH,
    TFLITE_MODEL_PATH,
    UNKNOWN_LABEL,
)
from src.db import log_prediction, setup_database  # noqa: E402
from src.preprocess import load_reference_background, preprocess_image_path  # noqa: E402


# ===========================================================================
# TFLite model loading
# ===========================================================================

def load_tflite_model(model_path: str):
    """
    Load the TFLite model and allocate tensors.
    Raises FileNotFoundError with actionable instructions if the model is
    not found (i.e. training has not been run yet).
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
# Classification
# ===========================================================================

def classify_image(
    image_path: str,
    interpreter,
    input_details: list,
    output_details: list,
    ref_frame=None,
) -> dict:
    """
    Preprocess and classify a single image file.

    Returns
    -------
    dict with the following keys:
      predicted_class : str   — top label, or "unknown / flagged for review"
      confidence      : float — top-1 softmax probability (0.0 – 1.0)
      all_scores      : list of (class_name, score) sorted highest-first
      inference_ms    : float — model invocation time in milliseconds
      flagged         : bool  — True if confidence < CONFIDENCE_THRESHOLD
    """
    # Preprocess the image to (224, 224, 3) float32 [0, 255]
    preprocessed = preprocess_image_path(
        image_path,
        reference_frame=ref_frame,
        enable_bg_subtraction=(ENABLE_BG_SUBTRACTION and ref_frame is not None),
    )

    # Add batch dimension → (1, 224, 224, 3)
    input_data = np.expand_dims(preprocessed, axis=0).astype(np.float32)

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], input_data)
    t0 = time.perf_counter()
    interpreter.invoke()
    t1 = time.perf_counter()
    inference_ms = (t1 - t0) * 1000.0

    # Decode softmax output
    output     = interpreter.get_tensor(output_details[0]["index"])[0]
    top_idx    = int(np.argmax(output))
    confidence = float(output[top_idx])

    flagged = confidence < CONFIDENCE_THRESHOLD
    predicted_class = (
        f"{UNKNOWN_LABEL} / flagged for review" if flagged else CLASS_LABELS[top_idx]
    )

    all_scores = sorted(
        zip(CLASS_LABELS, output.tolist()),
        key=lambda pair: pair[1],
        reverse=True,
    )

    return {
        "predicted_class": predicted_class,
        "confidence":      confidence,
        "all_scores":      all_scores,
        "inference_ms":    inference_ms,
        "flagged":         flagged,
    }


# ===========================================================================
# Result display
# ===========================================================================

def print_result(result: dict, image_path: str) -> None:
    """Pretty-print the classification result to stdout."""
    width = 62
    bar_width = 28  # characters for the ASCII bar chart

    print("=" * width)
    print(f"  Image :  {os.path.basename(image_path)}")
    print("─" * width)
    print(f"  Result:  {result['predicted_class']}")
    print(f"  Confidence: {result['confidence'] * 100:.1f}%")
    if result["flagged"]:
        print(
            f"  ** Below threshold ({CONFIDENCE_THRESHOLD*100:.0f}%) — "
            "flagged for review **"
        )
    print("─" * width)
    print("  All class scores:")
    for cls, score in result["all_scores"]:
        filled  = int(score * bar_width)
        bar     = "█" * filled + "░" * (bar_width - filled)
        print(f"    {cls:<22s}  {bar}  {score * 100:5.1f}%")
    print("─" * width)
    print(f"  Inference time: {result['inference_ms']:.1f} ms")
    print("=" * width)


def show_annotated_image(image_path: str, result: dict) -> None:
    """Open a cv2 window showing the image with the predicted label overlaid."""
    img = cv2.imread(image_path)
    if img is None:
        print("  (Could not open image for display — skipping window.)")
        return

    label  = result["predicted_class"]
    conf   = result["confidence"]
    color  = (0, 60, 220) if result["flagged"] else (0, 200, 60)
    text   = f"{label}  ({conf * 100:.1f}%)"

    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA)
    cv2.imshow("Pill Classification Result", img)
    print("\nPress any key in the image window to close it …")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a single pill image using the trained TFLite model."
    )
    parser.add_argument("image", help="Path to the image file to classify.")
    parser.add_argument(
        "--model",
        default=TFLITE_MODEL_PATH,
        help=f"Path to .tflite model (default: {TFLITE_MODEL_PATH}).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable SQLite prediction logging for this run.",
    )
    args = parser.parse_args()

    # Load model
    interpreter, input_details, output_details = load_tflite_model(args.model)

    # Optional: reference background for BG subtraction
    ref_frame = load_reference_background(REFERENCE_IMAGE_PATH)

    # Optional: set up database
    enable_logging = ENABLE_LOGGING and (not args.no_log)
    if enable_logging:
        setup_database(DB_PATH)

    # Classify
    result = classify_image(
        args.image, interpreter, input_details, output_details, ref_frame
    )

    # Display result
    print_result(result, args.image)

    # Log
    if enable_logging:
        pass_fail = "FAIL" if result["flagged"] else "PASS"
        log_prediction(DB_PATH, result["predicted_class"], result["confidence"], pass_fail)
        print(f"  Prediction logged to: {DB_PATH}")

    # Show annotated image
    show_annotated_image(args.image, result)


if __name__ == "__main__":
    main()
