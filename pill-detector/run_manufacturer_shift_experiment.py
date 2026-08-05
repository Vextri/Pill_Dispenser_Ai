"""
run_manufacturer_shift_experiment.py
====================================
One-command runner for the online-only manufacturer-shift experiment.

This script orchestrates:
1) Build URL manifest from top10_download_list.txt
2) Download consumer-grade images
3) Create baseline/OOD/improved splits using holdout disc IDs
4) Train baseline model
5) Train improved model
6) Evaluate both on the same OOD split and print a comparison table

Example:
python run_manufacturer_shift_experiment.py --holdout-discs 11 57 --overwrite-splits
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from typing import Dict, List


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end online manufacturer-shift experiment and compare baseline vs improved."
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child commands (default: current interpreter).",
    )

    # Step 1: manifest
    parser.add_argument("--manifest-input", default="top10_download_list.txt")
    parser.add_argument("--manifest-output", default="top10_target_urls.json")
    parser.add_argument("--skip-manifest", action="store_true")

    # Step 2: download
    parser.add_argument("--source-data", default=os.path.join("data"))
    parser.add_argument("--download-log", default="download_consumer_grade.log")
    parser.add_argument("--download-index", default="download_consumer_grade_index.csv")
    parser.add_argument("--skip-download", action="store_true")

    # Step 3: splits
    parser.add_argument("--output-root", default=os.path.join("experiments", "manufacturer_shift"))
    parser.add_argument("--holdout-discs", nargs="+", required=True)
    parser.add_argument("--copy-unknown-to-eval", action="store_true")
    parser.add_argument("--overwrite-splits", action="store_true")

    # Steps 4/5: training outputs
    parser.add_argument("--baseline-keras", default=os.path.join("models", "v3_baseline.keras"))
    parser.add_argument("--baseline-tflite", default=os.path.join("models", "v3_baseline.tflite"))
    parser.add_argument("--improved-keras", default=os.path.join("models", "v3_improved.keras"))
    parser.add_argument("--improved-tflite", default=os.path.join("models", "v3_improved.tflite"))

    # Step 6: eval output files
    parser.add_argument(
        "--eval-dir",
        default=os.path.join("experiments", "manufacturer_shift", "reports"),
        help="Directory where evaluation JSON reports will be written.",
    )
    parser.add_argument("--include-unknown-eval", action="store_true")

    parser.add_argument("--dry-run", action="store_true", help="Print commands only, do not execute.")
    return parser


def _quote(parts: List[str]) -> str:
    return " ".join(shlex.quote(p) for p in parts)


def _run(cmd: List[str], dry_run: bool) -> None:
    print(f"\n$ {_quote(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _print_comparison(baseline: Dict, improved: Dict) -> None:
    b = baseline["overall"]
    i = improved["overall"]

    b_acc = float(b["accuracy"])
    i_acc = float(i["accuracy"])
    delta = i_acc - b_acc

    print("\n" + "=" * 72)
    print("OOD Comparison (same eval split)")
    print("=" * 72)
    print(f"{'model':<16} {'correct':>8} {'total':>8} {'accuracy':>12}")
    print("-" * 72)
    print(f"{'baseline':<16} {int(b['correct']):>8} {int(b['total']):>8} {b_acc:>12.4f}")
    print(f"{'improved':<16} {int(i['correct']):>8} {int(i['total']):>8} {i_acc:>12.4f}")
    print("-" * 72)
    print(f"{'delta (improved-baseline)':<32} {delta:>12.4f}")


def main() -> None:
    args = _build_parser().parse_args()

    baseline_train = os.path.join(args.output_root, "baseline_train")
    improved_train = os.path.join(args.output_root, "improved_train")
    ood_eval = os.path.join(args.output_root, "ood_eval")

    baseline_eval_json = os.path.join(args.eval_dir, "baseline_ood_eval.json")
    improved_eval_json = os.path.join(args.eval_dir, "improved_ood_eval.json")

    if not args.skip_manifest:
        _run(
            [
                args.python,
                "build_top10_manifest.py",
                "--input",
                args.manifest_input,
                "--output",
                args.manifest_output,
            ],
            dry_run=args.dry_run,
        )

    if not args.skip_download:
        _run(
            [
                args.python,
                "download_consumer_grade.py",
                "--manifest",
                args.manifest_output,
                "--data-dir",
                args.source_data,
                "--log-path",
                args.download_log,
                "--index-csv",
                args.download_index,
            ],
            dry_run=args.dry_run,
        )

    split_cmd = [
        args.python,
        os.path.join("src", "make_manufacturer_shift_splits.py"),
        "--source-data",
        args.source_data,
        "--output-root",
        args.output_root,
        "--holdout-discs",
        *args.holdout_discs,
    ]
    if args.copy_unknown_to_eval:
        split_cmd.append("--copy-unknown-to-eval")
    if args.overwrite_splits:
        split_cmd.append("--overwrite")
    _run(split_cmd, dry_run=args.dry_run)

    _run(
        [
            args.python,
            os.path.join("src", "train.py"),
            "--data-dir",
            baseline_train,
            "--keras-out",
            args.baseline_keras,
            "--tflite-out",
            args.baseline_tflite,
        ],
        dry_run=args.dry_run,
    )

    _run(
        [
            args.python,
            os.path.join("src", "train.py"),
            "--data-dir",
            improved_train,
            "--keras-out",
            args.improved_keras,
            "--tflite-out",
            args.improved_tflite,
        ],
        dry_run=args.dry_run,
    )

    eval_baseline_cmd = [
        args.python,
        os.path.join("src", "evaluate_dataset.py"),
        "--data-dir",
        ood_eval,
        "--model",
        args.baseline_tflite,
        "--json-out",
        baseline_eval_json,
    ]
    eval_improved_cmd = [
        args.python,
        os.path.join("src", "evaluate_dataset.py"),
        "--data-dir",
        ood_eval,
        "--model",
        args.improved_tflite,
        "--json-out",
        improved_eval_json,
    ]
    if args.include_unknown_eval:
        eval_baseline_cmd.append("--include-unknown")
        eval_improved_cmd.append("--include-unknown")

    _run(eval_baseline_cmd, dry_run=args.dry_run)
    _run(eval_improved_cmd, dry_run=args.dry_run)

    if args.dry_run:
        print("\nDry run complete. No commands were executed.")
        return

    baseline_metrics = _read_json(baseline_eval_json)
    improved_metrics = _read_json(improved_eval_json)
    _print_comparison(baseline_metrics, improved_metrics)


if __name__ == "__main__":
    main()
