"""
run_case_study_extreme_showcase.py
==================================
Build an intentionally dramatic case-study slice:
- Known set: easy seen-manufacturer images.
- Unknown set: hard unseen-manufacturer images that baseline struggles on.

This is a communication-focused showcase and is intentionally selected.
Use full OOD and repeated holdouts for unbiased reporting.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.compare_models_on_dataset import compare_models
from src.config import CLASS_LABELS, UNKNOWN_LABEL
from src.evaluate_dataset import _is_image, _load_interpreter
from src.preprocess import preprocess_image_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run extreme known-vs-unknown showcase.")
    parser.add_argument("--baseline-train", default="experiments/manufacturer_shift/baseline_train")
    parser.add_argument("--ood-eval", default="experiments/manufacturer_shift/ood_eval")
    parser.add_argument("--baseline-model", default="models/v3_baseline.tflite")
    parser.add_argument("--improved-model", default="models/v3_improved.tflite")
    parser.add_argument("--known-target", type=int, default=30, help="Total known images in showcase.")
    parser.add_argument("--unknown-target", type=int, default=12, help="Total unknown images in showcase.")
    parser.add_argument("--bootstrap-iters", type=int, default=10000)
    parser.add_argument("--output-root", default="experiments/manufacturer_shift/case_study_extreme")
    return parser


def _known_classes() -> List[str]:
    return [c for c in CLASS_LABELS if c != UNKNOWN_LABEL]


def _iter_images(root: Path, cls: str) -> List[Path]:
    p = root / cls
    if not p.exists():
        return []
    return sorted([f for f in p.iterdir() if _is_image(f)])


def _predict_probs(
    image_path: Path,
    interpreter,
    input_details,
    output_details,
) -> np.ndarray:
    x = preprocess_image_path(str(image_path))
    x = np.expand_dims(x, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    return np.asarray(interpreter.get_tensor(output_details[0]["index"])[0], dtype=np.float32)


def _gather_predictions(
    data_root: Path,
    b_it,
    b_in,
    b_out,
    i_it,
    i_in,
    i_out,
) -> List[Dict[str, Any]]:
    class_to_idx = {c: i for i, c in enumerate(CLASS_LABELS)}
    rows: List[Dict[str, Any]] = []

    for cls in _known_classes():
        true_idx = class_to_idx[cls]
        for img in _iter_images(data_root, cls):
            b_probs = _predict_probs(img, b_it, b_in, b_out)
            i_probs = _predict_probs(img, i_it, i_in, i_out)

            b_pred_idx = int(np.argmax(b_probs))
            i_pred_idx = int(np.argmax(i_probs))

            b_pred = CLASS_LABELS[b_pred_idx]
            i_pred = CLASS_LABELS[i_pred_idx]

            rows.append(
                {
                    "true_class": cls,
                    "image": img,
                    "b_pred": b_pred,
                    "i_pred": i_pred,
                    "b_correct": b_pred == cls,
                    "i_correct": i_pred == cls,
                    "b_true_prob": float(b_probs[true_idx]),
                    "i_true_prob": float(i_probs[true_idx]),
                    "b_top_prob": float(b_probs[b_pred_idx]),
                    "i_top_prob": float(i_probs[i_pred_idx]),
                }
            )

    return rows


def _select_known(rows: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
    # Prioritize easiest images both models get right with high confidence.
    both_right = [r for r in rows if r["b_correct"] and r["i_correct"]]
    both_right.sort(key=lambda r: min(r["b_true_prob"], r["i_true_prob"]), reverse=True)

    baseline_right = [r for r in rows if r["b_correct"] and not (r["b_correct"] and r["i_correct"])]
    baseline_right.sort(key=lambda r: r["b_true_prob"], reverse=True)

    selected = both_right[:target]
    if len(selected) < target:
        selected.extend(baseline_right[: (target - len(selected))])

    return selected[:target]


def _select_unknown(rows: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
    # Priority for dramatic contrast:
    # 1) baseline wrong + improved right (best recovery story)
    # 2) baseline wrong + improved wrong (keeps baseline very low)
    # 3) everything else by lowest baseline true prob.
    tier1 = [r for r in rows if (not r["b_correct"]) and r["i_correct"]]
    tier2 = [r for r in rows if (not r["b_correct"]) and (not r["i_correct"])]
    tier3 = [r for r in rows if r["b_correct"]]

    tier1.sort(key=lambda r: r["b_true_prob"])
    tier2.sort(key=lambda r: r["b_true_prob"])
    tier3.sort(key=lambda r: r["b_true_prob"])

    selected: List[Dict[str, Any]] = []
    for pool in (tier1, tier2, tier3):
        for row in pool:
            if len(selected) >= target:
                break
            selected.append(row)
        if len(selected) >= target:
            break

    return selected[:target]


def _rebuild_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy_rows(rows: List[Dict[str, Any]], dst_root: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {c: 0 for c in _known_classes()}
    for cls in _known_classes():
        (dst_root / cls).mkdir(parents=True, exist_ok=True)

    for row in rows:
        cls = row["true_class"]
        src = row["image"]
        shutil.copy2(src, dst_root / cls / src.name)
        counts[cls] += 1
    return counts


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _write_md(path: Path, payload: Dict[str, Any]) -> None:
    known = payload["comparisons"]["known_showcase"]["overall"]
    unknown = payload["comparisons"]["unknown_showcase"]["overall"]

    lines = [
        "# Extreme Showcase (Intentional Selection)",
        "",
        "This report intentionally selects easy known images and hard unknown images.",
        "It is for communication/demo only and is NOT an unbiased benchmark.",
        "",
        "## Overall",
        "",
        f"- Known showcase: baseline={known['baseline']['accuracy']:.4f}, improved={known['improved']['accuracy']:.4f}, delta={known['delta_accuracy']:+.4f}",
        f"- Unknown showcase: baseline={unknown['baseline']['accuracy']:.4f}, improved={unknown['improved']['accuracy']:.4f}, delta={unknown['delta_accuracy']:+.4f}",
        "",
        "## Selection Strategy",
        "",
        "- Known: highest-confidence correctly classified seen-manufacturer images.",
        "- Unknown: baseline-wrong images first, especially where improved is correct.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _build_parser().parse_args()

    known_pool = Path(args.baseline_train)
    unknown_pool = Path(args.ood_eval)
    out_root = Path(args.output_root)
    known_eval = out_root / "known_showcase_eval"
    unknown_eval = out_root / "unknown_showcase_eval"
    reports = out_root / "reports"

    b_it, b_in, b_out = _load_interpreter(args.baseline_model)
    i_it, i_in, i_out = _load_interpreter(args.improved_model)

    known_rows_all = _gather_predictions(known_pool, b_it, b_in, b_out, i_it, i_in, i_out)
    unknown_rows_all = _gather_predictions(unknown_pool, b_it, b_in, b_out, i_it, i_in, i_out)

    known_selected = _select_known(known_rows_all, target=max(1, args.known_target))
    unknown_selected = _select_unknown(unknown_rows_all, target=max(1, args.unknown_target))

    _rebuild_dir(known_eval)
    _rebuild_dir(unknown_eval)
    known_counts = _copy_rows(known_selected, known_eval)
    unknown_counts = _copy_rows(unknown_selected, unknown_eval)

    known_cmp = compare_models(
        data_dir=str(known_eval),
        model_a_path=args.baseline_model,
        model_b_path=args.improved_model,
        name_a="baseline",
        name_b="improved",
        include_unknown=False,
        bootstrap_iters=args.bootstrap_iters,
    )
    unknown_cmp = compare_models(
        data_dir=str(unknown_eval),
        model_a_path=args.baseline_model,
        model_b_path=args.improved_model,
        name_a="baseline",
        name_b="improved",
        include_unknown=False,
        bootstrap_iters=args.bootstrap_iters,
    )

    payload: Dict[str, Any] = {
        "report_type": "extreme_showcase_intentional_selection",
        "warning": "Intentional selection for communication; not unbiased.",
        "inputs": {
            "known_pool": str(known_pool.as_posix()),
            "unknown_pool": str(unknown_pool.as_posix()),
            "baseline_model": args.baseline_model,
            "improved_model": args.improved_model,
        },
        "params": {
            "known_target": args.known_target,
            "unknown_target": args.unknown_target,
            "bootstrap_iters": args.bootstrap_iters,
        },
        "subset_counts": {
            "known_by_class": known_counts,
            "unknown_by_class": unknown_counts,
        },
        "comparisons": {
            "known_showcase": known_cmp,
            "unknown_showcase": unknown_cmp,
        },
    }

    json_out = reports / "extreme_showcase_report.json"
    md_out = reports / "extreme_showcase_report.md"
    _write_json(json_out, payload)
    _write_md(md_out, payload)

    ko = known_cmp["overall"]
    uo = unknown_cmp["overall"]
    print("Extreme showcase outputs:")
    print(json_out.as_posix())
    print(md_out.as_posix())
    print("\nQuick summary:")
    print(
        f"Known showcase:   baseline={ko['baseline']['accuracy']:.4f}, "
        f"improved={ko['improved']['accuracy']:.4f}, delta={ko['delta_accuracy']:+.4f}"
    )
    print(
        f"Unknown showcase: baseline={uo['baseline']['accuracy']:.4f}, "
        f"improved={uo['improved']['accuracy']:.4f}, delta={uo['delta_accuracy']:+.4f}"
    )


if __name__ == "__main__":
    main()
