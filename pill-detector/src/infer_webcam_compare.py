"""
infer_webcam_compare.py
=======================
Live side-by-side webcam comparison for two TFLite pill models.

USAGE
-----
    python src/infer_webcam_compare.py \
        --baseline models/v3_baseline.tflite \
        --improved models/v3_improved.tflite

Controls
--------
    q  - quit
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    CLASS_LABELS,
    CONFIDENCE_THRESHOLD,
    UNKNOWN_LABEL,
    WEBCAM_INDEX,
)
from src.preprocess import preprocess_frame  # noqa: E402


def load_tflite(model_path: str):
    import tensorflow as tf

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def predict(interpreter, input_details, output_details, frame: np.ndarray):
    input_data = np.expand_dims(frame, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], input_data)

    t0 = time.perf_counter()
    interpreter.invoke()
    t1 = time.perf_counter()

    inference_ms = (t1 - t0) * 1000.0
    probs = interpreter.get_tensor(output_details[0]["index"])[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])

    if conf < CONFIDENCE_THRESHOLD:
        label = f"{UNKNOWN_LABEL}/flagged"
    else:
        label = CLASS_LABELS[idx]

    return label, conf, inference_ms


def draw_panel(frame: np.ndarray, title: str, label: str, conf: float, ms: float, color):
    panel = frame.copy()
    h, w = panel.shape[:2]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    panel = cv2.addWeighted(overlay, 0.55, panel, 0.45, 0)

    cv2.putText(panel, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    cv2.putText(panel, f"{label}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA)
    cv2.putText(panel, f"conf={conf*100:5.1f}%  time={ms:5.1f}ms", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
    return panel


def run_live_compare(baseline_path: str, improved_path: str, cam_index: int):
    print(f"Loading baseline model: {baseline_path}")
    b_it, b_in, b_out = load_tflite(baseline_path)
    print(f"Loading improved model: {improved_path}")
    i_it, i_in, i_out = load_tflite(improved_path)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {cam_index}")

    print("Live comparison running. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from webcam.")
            break

        preprocessed = preprocess_frame(frame, reference_frame=None, enable_bg_subtraction=False)

        b_label, b_conf, b_ms = predict(b_it, b_in, b_out, preprocessed)
        i_label, i_conf, i_ms = predict(i_it, i_in, i_out, preprocessed)

        left = draw_panel(frame, "Baseline", b_label, b_conf, b_ms, (0, 180, 255))
        right = draw_panel(frame, "Improved", i_label, i_conf, i_ms, (0, 255, 120))

        combined = np.hstack([left, right])
        cv2.putText(combined, "q=quit", (10, combined.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.imshow("Pill Models Live Compare (Baseline vs Improved)", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live webcam comparison of baseline vs improved TFLite models.")
    parser.add_argument("--baseline", default="models/v3_baseline.tflite", help="Path to baseline TFLite model")
    parser.add_argument("--improved", default="models/v3_improved.tflite", help="Path to improved TFLite model")
    parser.add_argument("--cam", type=int, default=WEBCAM_INDEX, help="Webcam index")
    return parser


def main():
    args = build_parser().parse_args()
    run_live_compare(args.baseline, args.improved, args.cam)


if __name__ == "__main__":
    main()
