"""
evaluate_dataset.py
===================
Evaluate a TFLite model on a class-folder dataset and print per-class metrics.

Usage:
python src/evaluate_dataset.py --data-dir experiments/manufacturer_shift/ood_eval
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import tensorflow as tf

# Allow direct execution: python src/evaluate_dataset.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS, TFLITE_MODEL_PATH, UNKNOWN_LABEL
from src.preprocess import preprocess_image_path

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate TFLite model on dataset folder.")
    parser.add_argument("--data-dir", required=True, help="Dataset root with subfolders per class.")
    parser.add_argument("--model", default=TFLITE_MODEL_PATH, help="Path to .tflite model.")
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to write machine-readable metrics JSON.",
    )
    parser.add_argument(
        "--include-unknown",
        action="store_true",
        help="Include unknown class in overall metrics if present.",
    )
    return parser


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _load_interpreter(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details()


def _predict_label(
    image_path: Path,
    interpreter,
    input_details,
    output_details,
    labels: List[str],
) -> str:
    x = preprocess_image_path(str(image_path))
    x = np.expand_dims(x, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]["index"])[0]

    idx = int(np.argmax(out))
    return labels[idx]


def _collect_images(data_dir: str, labels: List[str], include_unknown: bool) -> Dict[str, List[Path]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data-dir not found: {data_dir}")

    class_to_images: Dict[str, List[Path]] = {}
    for cls in labels:
        if cls == UNKNOWN_LABEL and not include_unknown:
            continue
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        images = [p for p in cls_dir.iterdir() if _is_image(p)]
        if images:
            class_to_images[cls] = images
    return class_to_images


def evaluate(data_dir: str, model_path: str, include_unknown: bool) -> Dict[str, Any]:
    labels = CLASS_LABELS
    interpreter, input_details, output_details = _load_interpreter(model_path)

    out_shape = output_details[0]["shape"]
    n_out = int(out_shape[-1])
    if n_out != len(labels):
        raise ValueError(
            "Model output classes do not match CLASS_LABELS. "
            f"model={n_out}, labels={len(labels)}. "
            "Use a model that matches current config labels before evaluating."
        )

    dataset = _collect_images(data_dir, labels, include_unknown)
    if not dataset:
        raise ValueError("No class folders with images found for evaluation.")

    total = 0
    correct = 0

    print(f"Evaluating model: {model_path}")
    print(f"Dataset: {data_dir}\n")

    per_class: Dict[str, Dict[str, float]] = {}

    for true_cls in sorted(dataset.keys()):
        imgs = dataset[true_cls]
        cls_total = len(imgs)
        cls_correct = 0

        for img in imgs:
            pred = _predict_label(img, interpreter, input_details, output_details, labels)
            if pred == true_cls:
                cls_correct += 1

        cls_acc = (cls_correct / cls_total) if cls_total else 0.0
        print(f"{true_cls:<30} {cls_correct:>4}/{cls_total:<4}  acc={cls_acc:.3f}")
        per_class[true_cls] = {
            "correct": float(cls_correct),
            "total": float(cls_total),
            "accuracy": float(cls_acc),
        }

        total += cls_total
        correct += cls_correct

    overall = (correct / total) if total else 0.0
    print("\n" + "-" * 52)
    print(f"overall{'':<23} {correct:>4}/{total:<4}  acc={overall:.3f}")

    return {
        "model": model_path,
        "data_dir": data_dir,
        "include_unknown": include_unknown,
        "overall": {
            "correct": float(correct),
            "total": float(total),
            "accuracy": float(overall),
        },
        "per_class": per_class,
    }


def main() -> None:
    args = _build_parser().parse_args()
    metrics = evaluate(args.data_dir, args.model, include_unknown=args.include_unknown)

    if args.json_out:
        out_dir = os.path.dirname(args.json_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"\nWrote metrics JSON: {args.json_out}")


if __name__ == "__main__":
    main()
