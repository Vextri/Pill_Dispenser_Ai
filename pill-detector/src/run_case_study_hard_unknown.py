"""
run_case_study_hard_unknown.py
==============================
Build a clearer case-study story:
1) Known reference subset from seen-manufacturer training images.
2) Hard unknown subset from unseen-manufacturer images, chosen by baseline
   model true-class confidence (lowest confidence = hardest).
3) Paired baseline-vs-improved comparison on both subsets.

This is a stress-test view intended for communication. It does not replace
the unbiased full OOD evaluation already reported elsewhere.
"""

import argparse
import json
import os
import random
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
    parser = argparse.ArgumentParser(description="Run known-vs-hard-unknown case study.")
    parser.add_argument("--baseline-train", default="experiments/manufacturer_shift/baseline_train")
    parser.add_argument("--ood-eval", default="experiments/manufacturer_shift/ood_eval")
    parser.add_argument("--baseline-model", default="models/v3_baseline.tflite")
    parser.add_argument("--improved-model", default="models/v3_improved.tflite")
    parser.add_argument("--known-per-class", type=int, default=5)
    parser.add_argument("--hard-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output-root", default="experiments/manufacturer_shift/case_study")
    parser.add_argument("--bootstrap-iters", type=int, default=10000)
    return parser


def _class_list() -> List[str]:
    return [c for c in CLASS_LABELS if c != UNKNOWN_LABEL]


def _clear_and_make(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _iter_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if _is_image(p)])


def _copy_images(images: List[Path], target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in images:
        shutil.copy2(src, target_dir / src.name)
    return len(images)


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
    out = interpreter.get_tensor(output_details[0]["index"])[0]
    return np.asarray(out, dtype=np.float32)


def _build_known_subset(
    baseline_train_root: Path,
    known_out_root: Path,
    known_per_class: int,
    seed: int,
) -> Dict[str, int]:
    rng = random.Random(seed)
    stats: Dict[str, int] = {}

    for cls in _class_list():
        images = _iter_images(baseline_train_root / cls)
        if not images:
            stats[cls] = 0
            (known_out_root / cls).mkdir(parents=True, exist_ok=True)
            continue

        k = min(max(0, known_per_class), len(images))
        selected = rng.sample(images, k) if k < len(images) else images
        stats[cls] = _copy_images(selected, known_out_root / cls)

    return stats


def _build_hard_unknown_subset(
    ood_root: Path,
    hard_out_root: Path,
    baseline_model_path: str,
    hard_per_class: int,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    interpreter, input_details, output_details = _load_interpreter(baseline_model_path)
    class_to_idx = {c: i for i, c in enumerate(CLASS_LABELS)}

    selected_counts: Dict[str, int] = {}
    avg_true_prob: Dict[str, float] = {}

    for cls in _class_list():
        images = _iter_images(ood_root / cls)
        if not images:
            selected_counts[cls] = 0
            avg_true_prob[cls] = 0.0
            (hard_out_root / cls).mkdir(parents=True, exist_ok=True)
            continue

        true_idx = class_to_idx[cls]
        scored: List[Tuple[float, Path]] = []
        for img in images:
            probs = _predict_probs(img, interpreter, input_details, output_details)
            true_prob = float(probs[true_idx])
            scored.append((true_prob, img))

        scored.sort(key=lambda x: x[0])
        k = min(max(0, hard_per_class), len(scored))
        chosen = scored[:k]
        selected_counts[cls] = _copy_images([p for _, p in chosen], hard_out_root / cls)
        avg_true_prob[cls] = float(np.mean([tp for tp, _ in chosen])) if chosen else 0.0

    return selected_counts, avg_true_prob


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _write_markdown_summary(path: Path, payload: Dict[str, Any]) -> None:
    known = payload["comparisons"]["known_reference"]
    hard = payload["comparisons"]["hard_unknown"]

    k_overall = known["overall"]
    h_overall = hard["overall"]

    b_name = payload["model_names"]["baseline"]
    i_name = payload["model_names"]["improved"]

    lines = [
        "# Case Study: Known vs Hard Unknown",
        "",
        "This report is a communication-focused stress-test.",
        "Known reference uses seen-manufacturer training images.",
        "Hard unknown uses unseen-manufacturer images where the baseline model",
        "had the lowest true-class confidence.",
        "",
        "## Overall",
        "",
        f"- Known reference ({known['data_dir']}):",
        f"  - {b_name}: {k_overall[b_name]['correct']:.0f}/{k_overall[b_name]['total']:.0f} ({k_overall[b_name]['accuracy']:.4f})",
        f"  - {i_name}: {k_overall[i_name]['correct']:.0f}/{k_overall[i_name]['total']:.0f} ({k_overall[i_name]['accuracy']:.4f})",
        f"  - Delta ({i_name}-{b_name}): {k_overall['delta_accuracy']:+.4f}",
        "",
        f"- Hard unknown ({hard['data_dir']}):",
        f"  - {b_name}: {h_overall[b_name]['correct']:.0f}/{h_overall[b_name]['total']:.0f} ({h_overall[b_name]['accuracy']:.4f})",
        f"  - {i_name}: {h_overall[i_name]['correct']:.0f}/{h_overall[i_name]['total']:.0f} ({h_overall[i_name]['accuracy']:.4f})",
        f"  - Delta ({i_name}-{b_name}): {h_overall['delta_accuracy']:+.4f}",
        "",
    ]

    lines.append("## Hard Unknown Per-Class Delta")
    lines.append("")
    lines.append("| class | baseline_acc | improved_acc | delta | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for cls, row in sorted(hard["per_class"].items(), key=lambda kv: kv[1]["delta"]):
        n = int(row[f"{b_name}_total"])
        lines.append(
            f"| {cls} | {row[f'{b_name}_accuracy']:.3f} | {row[f'{i_name}_accuracy']:.3f} | {row['delta']:+.3f} | {n} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _build_parser().parse_args()

    baseline_train_root = Path(args.baseline_train)
    ood_root = Path(args.ood_eval)
    output_root = Path(args.output_root)

    known_out = output_root / "known_reference_eval"
    hard_out = output_root / "unknown_hard_eval"
    report_dir = output_root / "reports"

    _clear_and_make(known_out)
    _clear_and_make(hard_out)

    known_stats = _build_known_subset(
        baseline_train_root=baseline_train_root,
        known_out_root=known_out,
        known_per_class=args.known_per_class,
        seed=args.seed,
    )
    hard_counts, hard_true_prob = _build_hard_unknown_subset(
        ood_root=ood_root,
        hard_out_root=hard_out,
        baseline_model_path=args.baseline_model,
        hard_per_class=args.hard_per_class,
    )

    known_cmp = compare_models(
        data_dir=str(known_out),
        model_a_path=args.baseline_model,
        model_b_path=args.improved_model,
        name_a="baseline",
        name_b="improved",
        include_unknown=False,
        bootstrap_iters=args.bootstrap_iters,
    )
    hard_cmp = compare_models(
        data_dir=str(hard_out),
        model_a_path=args.baseline_model,
        model_b_path=args.improved_model,
        name_a="baseline",
        name_b="improved",
        include_unknown=False,
        bootstrap_iters=args.bootstrap_iters,
    )

    payload: Dict[str, Any] = {
        "case_study_type": "known_vs_hard_unknown",
        "model_names": {"baseline": "baseline", "improved": "improved"},
        "inputs": {
            "baseline_train": str(baseline_train_root.as_posix()),
            "ood_eval": str(ood_root.as_posix()),
            "baseline_model": args.baseline_model,
            "improved_model": args.improved_model,
        },
        "subset_params": {
            "known_per_class": args.known_per_class,
            "hard_per_class": args.hard_per_class,
            "seed": args.seed,
        },
        "subset_stats": {
            "known_selected_per_class": known_stats,
            "hard_selected_per_class": hard_counts,
            "hard_selected_avg_true_prob_per_class": hard_true_prob,
        },
        "comparisons": {
            "known_reference": known_cmp,
            "hard_unknown": hard_cmp,
        },
    }

    json_path = report_dir / "known_vs_hard_unknown_case_study.json"
    md_path = report_dir / "known_vs_hard_unknown_case_study.md"
    _write_json(json_path, payload)
    _write_markdown_summary(md_path, payload)

    k = known_cmp["overall"]
    h = hard_cmp["overall"]
    print("Case study outputs:")
    print(json_path.as_posix())
    print(md_path.as_posix())
    print("\nQuick summary:")
    print(
        f"Known reference: baseline={k['baseline']['accuracy']:.4f}, "
        f"improved={k['improved']['accuracy']:.4f}, delta={k['delta_accuracy']:+.4f}"
    )
    print(
        f"Hard unknown:    baseline={h['baseline']['accuracy']:.4f}, "
        f"improved={h['improved']['accuracy']:.4f}, delta={h['delta_accuracy']:+.4f}"
    )


if __name__ == "__main__":
    main()
