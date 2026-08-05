"""
compare_models_on_dataset.py
============================
Paired comparison of two TFLite models on the exact same image set.

Outputs:
- overall accuracy for model A and model B
- per-class accuracy deltas
- confusion matrices for both models
- exact McNemar test on discordant pairs
- per-image prediction table (optional CSV)

Example:
python src/compare_models_on_dataset.py \
  --data-dir experiments/manufacturer_shift/ood_eval \
  --model-a models/v3_baseline.tflite \
  --model-b models/v3_improved.tflite \
  --name-a baseline --name-b improved \
  --json-out experiments/manufacturer_shift/reports/paired_compare.json \
  --csv-out experiments/manufacturer_shift/reports/paired_predictions.csv
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS, UNKNOWN_LABEL
from src.preprocess import preprocess_image_path

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paired comparison for two TFLite models.")
    parser.add_argument("--data-dir", required=True, help="Dataset root with class subfolders.")
    parser.add_argument("--model-a", required=True, help="Path to first .tflite model.")
    parser.add_argument("--model-b", required=True, help="Path to second .tflite model.")
    parser.add_argument("--name-a", default="model_a", help="Display name for model A.")
    parser.add_argument("--name-b", default="model_b", help="Display name for model B.")
    parser.add_argument("--include-unknown", action="store_true", help="Include unknown class if present.")
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=5000,
        help="Number of paired bootstrap resamples for delta accuracy CI (default: 5000).",
    )
    parser.add_argument("--json-out", default="", help="Optional JSON output path.")
    parser.add_argument("--csv-out", default="", help="Optional per-image CSV output path.")
    return parser


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _load_interpreter(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details()


def _predict(
    image_path: Path,
    interpreter,
    input_details,
    output_details,
    labels: List[str],
) -> Tuple[str, float]:
    x = preprocess_image_path(str(image_path))
    x = np.expand_dims(x, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]["index"])[0]

    idx = int(np.argmax(out))
    return labels[idx], float(out[idx])


def _collect_dataset(data_dir: str, labels: List[str], include_unknown: bool) -> List[Tuple[str, Path]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data-dir not found: {data_dir}")

    rows: List[Tuple[str, Path]] = []
    for cls in labels:
        if cls == UNKNOWN_LABEL and not include_unknown:
            continue
        cls_dir = root / cls
        if not cls_dir.exists():
            continue
        for img in sorted(cls_dir.iterdir()):
            if _is_image(img):
                rows.append((cls, img))
    if not rows:
        raise ValueError("No images found in provided dataset.")
    return rows


def _confusion_init(labels: List[str]) -> Dict[str, Dict[str, int]]:
    return {true_cls: {pred_cls: 0 for pred_cls in labels} for true_cls in labels}


def _mcnemar_exact_pvalue(b_only_correct: int, a_only_correct: int) -> float:
    n = b_only_correct + a_only_correct
    if n == 0:
        return 1.0
    k = min(b_only_correct, a_only_correct)
    tail = 0.0
    for i in range(0, k + 1):
        tail += math.comb(n, i)
    p = min(1.0, 2.0 * tail * (0.5 ** n))
    return float(p)


def _bootstrap_delta_ci(
    a_correct_flags: List[int],
    b_correct_flags: List[int],
    iters: int,
    seed: int = 1337,
) -> Dict[str, float]:
    n = len(a_correct_flags)
    if n == 0:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    rng = np.random.default_rng(seed)
    a = np.asarray(a_correct_flags, dtype=np.float32)
    b = np.asarray(b_correct_flags, dtype=np.float32)

    deltas = np.zeros(iters, dtype=np.float32)
    for i in range(iters):
        idx = rng.integers(0, n, size=n)
        deltas[i] = float(b[idx].mean() - a[idx].mean())

    low = float(np.quantile(deltas, 0.025))
    high = float(np.quantile(deltas, 0.975))
    mean_delta = float(deltas.mean())
    return {"mean_delta": mean_delta, "ci95_low": low, "ci95_high": high}


def compare_models(
    data_dir: str,
    model_a_path: str,
    model_b_path: str,
    name_a: str,
    name_b: str,
    include_unknown: bool,
    bootstrap_iters: int,
) -> Dict[str, Any]:
    labels = CLASS_LABELS
    dataset = _collect_dataset(data_dir, labels, include_unknown)

    a_it, a_in, a_out = _load_interpreter(model_a_path)
    b_it, b_in, b_out = _load_interpreter(model_b_path)

    n_out_a = int(a_out[0]["shape"][-1])
    n_out_b = int(b_out[0]["shape"][-1])
    if n_out_a != len(labels) or n_out_b != len(labels):
        raise ValueError(
            "Model output size mismatch with CLASS_LABELS: "
            f"a={n_out_a}, b={n_out_b}, labels={len(labels)}"
        )

    conf_a = _confusion_init(labels)
    conf_b = _confusion_init(labels)

    total = 0
    a_correct = 0
    b_correct = 0
    a_only_correct = 0
    b_only_correct = 0

    per_image: List[Dict[str, Any]] = []
    a_flags: List[int] = []
    b_flags: List[int] = []

    for true_cls, image_path in dataset:
        pred_a, conf_a_prob = _predict(image_path, a_it, a_in, a_out, labels)
        pred_b, conf_b_prob = _predict(image_path, b_it, b_in, b_out, labels)

        is_a_correct = pred_a == true_cls
        is_b_correct = pred_b == true_cls

        if is_a_correct:
            a_correct += 1
            a_flags.append(1)
        else:
            a_flags.append(0)
        if is_b_correct:
            b_correct += 1
            b_flags.append(1)
        else:
            b_flags.append(0)

        if is_a_correct and not is_b_correct:
            a_only_correct += 1
        elif is_b_correct and not is_a_correct:
            b_only_correct += 1

        conf_a[true_cls][pred_a] += 1
        conf_b[true_cls][pred_b] += 1
        total += 1

        per_image.append(
            {
                "true_class": true_cls,
                "image": str(image_path.as_posix()),
                f"{name_a}_pred": pred_a,
                f"{name_a}_conf": conf_a_prob,
                f"{name_b}_pred": pred_b,
                f"{name_b}_conf": conf_b_prob,
                f"{name_a}_correct": is_a_correct,
                f"{name_b}_correct": is_b_correct,
            }
        )

    a_acc = (a_correct / total) if total else 0.0
    b_acc = (b_correct / total) if total else 0.0
    delta_bootstrap = _bootstrap_delta_ci(a_flags, b_flags, iters=max(1, bootstrap_iters))

    per_class: Dict[str, Dict[str, float]] = {}
    for cls in labels:
        cls_total = sum(conf_a[cls].values())
        if cls_total == 0:
            continue
        cls_a_correct = conf_a[cls][cls]
        cls_b_correct = conf_b[cls][cls]
        cls_a_acc = cls_a_correct / cls_total
        cls_b_acc = cls_b_correct / cls_total
        per_class[cls] = {
            f"{name_a}_correct": float(cls_a_correct),
            f"{name_a}_total": float(cls_total),
            f"{name_a}_accuracy": float(cls_a_acc),
            f"{name_b}_correct": float(cls_b_correct),
            f"{name_b}_total": float(cls_total),
            f"{name_b}_accuracy": float(cls_b_acc),
            "delta": float(cls_b_acc - cls_a_acc),
        }

    p_value = _mcnemar_exact_pvalue(b_only_correct=b_only_correct, a_only_correct=a_only_correct)

    result = {
        "data_dir": data_dir,
        "include_unknown": include_unknown,
        "models": {
            "a": {"name": name_a, "path": model_a_path},
            "b": {"name": name_b, "path": model_b_path},
        },
        "overall": {
            name_a: {"correct": float(a_correct), "total": float(total), "accuracy": float(a_acc)},
            name_b: {"correct": float(b_correct), "total": float(total), "accuracy": float(b_acc)},
            "delta_accuracy": float(b_acc - a_acc),
            "delta_accuracy_bootstrap": delta_bootstrap,
        },
        "mcnemar": {
            f"{name_a}_only_correct": float(a_only_correct),
            f"{name_b}_only_correct": float(b_only_correct),
            "exact_two_sided_pvalue": float(p_value),
        },
        "per_class": per_class,
        "confusion": {
            name_a: conf_a,
            name_b: conf_b,
        },
        "per_image": per_image,
    }
    return result


def _print_summary(result: Dict[str, Any], name_a: str, name_b: str) -> None:
    ovr = result["overall"]
    a = ovr[name_a]
    b = ovr[name_b]

    print("\n" + "=" * 76)
    print("Paired Model Comparison")
    print("=" * 76)
    print(f"{'model':<16} {'correct':>8} {'total':>8} {'accuracy':>12}")
    print("-" * 76)
    print(f"{name_a:<16} {int(a['correct']):>8} {int(a['total']):>8} {a['accuracy']:>12.4f}")
    print(f"{name_b:<16} {int(b['correct']):>8} {int(b['total']):>8} {b['accuracy']:>12.4f}")
    print("-" * 76)
    print(f"{'delta (b-a)':<32} {ovr['delta_accuracy']:>12.4f}")
    ci = ovr["delta_accuracy_bootstrap"]
    print(
        f"{'delta bootstrap 95% CI':<32} "
        f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]"
    )

    m = result["mcnemar"]
    print("\nDiscordant pairs (same images):")
    print(f"  {name_a}_only_correct: {int(m[f'{name_a}_only_correct'])}")
    print(f"  {name_b}_only_correct: {int(m[f'{name_b}_only_correct'])}")
    print(f"  exact McNemar p-value: {m['exact_two_sided_pvalue']:.6f}")

    print("\nPer-class deltas (b-a):")
    print(f"{'class':<30} {'a_acc':>8} {'b_acc':>8} {'delta':>8} {'n':>6}")
    print("-" * 76)
    for cls, row in sorted(result["per_class"].items(), key=lambda kv: kv[1]["delta"]):
        n = int(row[f"{name_a}_total"])
        print(
            f"{cls:<30} "
            f"{row[f'{name_a}_accuracy']:>8.3f} "
            f"{row[f'{name_b}_accuracy']:>8.3f} "
            f"{row['delta']:>8.3f} "
            f"{n:>6}"
        )


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _build_parser().parse_args()

    result = compare_models(
        data_dir=args.data_dir,
        model_a_path=args.model_a,
        model_b_path=args.model_b,
        name_a=args.name_a,
        name_b=args.name_b,
        include_unknown=args.include_unknown,
        bootstrap_iters=args.bootstrap_iters,
    )

    _print_summary(result, args.name_a, args.name_b)

    if args.json_out:
        out_dir = os.path.dirname(args.json_out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"\nWrote JSON: {args.json_out}")

    if args.csv_out:
        _write_csv(args.csv_out, result["per_image"])
        print(f"Wrote CSV: {args.csv_out}")


if __name__ == "__main__":
    main()
