"""
make_manufacturer_shift_splits.py
=================================
Creates reproducible train/eval splits for the manufacturer-shift experiment
using only online-downloaded data.

Manufacturer proxy
------------------
For C3PI consumer-grade images downloaded by download_consumer_grade.py, the
filename contains a disc id prefix:
    consumer_<disc>_<original_name>.jpg

We treat each disc id as a manufacturer/domain proxy.

Splits created
--------------
- baseline_train: known-class images from non-holdout discs + unknown class
- ood_eval: known-class images from holdout discs
- improved_train: all known-class images + unknown class

Usage
-----
python src/make_manufacturer_shift_splits.py --holdout-discs 11 57
"""

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

# Allow direct execution: python src/make_manufacturer_shift_splits.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS, DATA_DIR, UNKNOWN_LABEL

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_DISC_RE = re.compile(r"consumer_(?P<disc>\d+)_", re.IGNORECASE)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create manufacturer-shift baseline/OOD/improved splits."
    )
    parser.add_argument(
        "--source-data",
        default=DATA_DIR,
        help=f"Input class-folder dataset (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--output-root",
        default=os.path.join("experiments", "manufacturer_shift"),
        help="Output root for generated split folders.",
    )
    parser.add_argument(
        "--holdout-discs",
        nargs="+",
        required=True,
        help="Disc ids to treat as unseen manufacturer(s), e.g. 11 57 107.",
    )
    parser.add_argument(
        "--copy-unknown-to-eval",
        action="store_true",
        help="Also copy unknown-class images into ood_eval/unknown.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output-root before writing splits.",
    )
    return parser


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _extract_disc_id(filename: str) -> Optional[str]:
    match = _DISC_RE.search(filename)
    if not match:
        return None
    return match.group("disc")


def _copy_all(files: List[Path], dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in files:
        shutil.copy2(src, dst_dir / src.name)
        copied += 1
    return copied


def _ensure_clean_output(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _known_classes() -> List[str]:
    return [cls for cls in CLASS_LABELS if cls != UNKNOWN_LABEL]


def create_splits(
    source_data: str,
    output_root: str,
    holdout_discs: Set[str],
    copy_unknown_to_eval: bool,
    overwrite: bool,
) -> Dict[str, Dict[str, int]]:
    src_root = Path(source_data)
    if not src_root.exists():
        raise FileNotFoundError(f"source-data not found: {source_data}")

    out_root = Path(output_root)
    _ensure_clean_output(out_root, overwrite=overwrite)

    baseline_root = out_root / "baseline_train"
    ood_root = out_root / "ood_eval"
    improved_root = out_root / "improved_train"

    for root in (baseline_root, ood_root, improved_root):
        root.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, int]] = {}

    for cls in _known_classes():
        # Always create class folders in every split so downstream training
        # validation can distinguish "zero samples" from "missing class".
        (baseline_root / cls).mkdir(parents=True, exist_ok=True)
        (ood_root / cls).mkdir(parents=True, exist_ok=True)
        (improved_root / cls).mkdir(parents=True, exist_ok=True)

        cls_dir = src_root / cls
        if not cls_dir.exists():
            summary[cls] = {
                "baseline_train": 0,
                "ood_eval": 0,
                "improved_train": 0,
                "missing_class_dir": 1,
            }
            continue

        images = [p for p in cls_dir.iterdir() if _is_image(p)]

        baseline_files: List[Path] = []
        ood_files: List[Path] = []
        improved_files: List[Path] = []

        for img in images:
            disc = _extract_disc_id(img.name)
            improved_files.append(img)
            if disc is not None and disc in holdout_discs:
                ood_files.append(img)
            else:
                baseline_files.append(img)

        summary[cls] = {
            "baseline_train": _copy_all(baseline_files, baseline_root / cls),
            "ood_eval": _copy_all(ood_files, ood_root / cls),
            "improved_train": _copy_all(improved_files, improved_root / cls),
        }

    # Unknown class handling for training splits.
    unknown_dir = src_root / UNKNOWN_LABEL
    if unknown_dir.exists():
        unknown_images = [p for p in unknown_dir.iterdir() if _is_image(p)]
        baseline_unknown = _copy_all(unknown_images, baseline_root / UNKNOWN_LABEL)
        improved_unknown = _copy_all(unknown_images, improved_root / UNKNOWN_LABEL)
        eval_unknown = 0
        if copy_unknown_to_eval:
            eval_unknown = _copy_all(unknown_images, ood_root / UNKNOWN_LABEL)

        summary[UNKNOWN_LABEL] = {
            "baseline_train": baseline_unknown,
            "ood_eval": eval_unknown,
            "improved_train": improved_unknown,
        }
    else:
        summary[UNKNOWN_LABEL] = {
            "baseline_train": 0,
            "ood_eval": 0,
            "improved_train": 0,
            "missing_class_dir": 1,
        }

    report = {
        "source_data": str(src_root),
        "output_root": str(out_root),
        "holdout_discs": sorted(holdout_discs),
        "summary": summary,
    }

    report_path = out_root / "split_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Wrote split report: {report_path}")
    return summary


def _print_summary(summary: Dict[str, Dict[str, int]]) -> None:
    print("\nClass split counts:")
    print(f"{'class':<30} {'baseline':>10} {'ood_eval':>10} {'improved':>10}")
    print("-" * 66)
    for cls, counts in summary.items():
        print(
            f"{cls:<30} "
            f"{counts.get('baseline_train', 0):>10} "
            f"{counts.get('ood_eval', 0):>10} "
            f"{counts.get('improved_train', 0):>10}"
        )


def main() -> None:
    args = _build_parser().parse_args()
    holdout_discs = {str(x).strip() for x in args.holdout_discs if str(x).strip()}

    summary = create_splits(
        source_data=args.source_data,
        output_root=args.output_root,
        holdout_discs=holdout_discs,
        copy_unknown_to_eval=args.copy_unknown_to_eval,
        overwrite=args.overwrite,
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
