"""
build_drastic_case_study_boards.py
===================================
Builds one seen-vs-unseen comparison board per class, selecting images by
actual measured confidence rather than by filename order.

Unlike build_case_study_boards.py (which takes the alphabetically-first image
in each folder) or run_case_study_extreme_showcase.py (which ranks images
pooled across all classes, producing an uneven per-class distribution), this
script scores EVERY seen-manufacturer and unseen-manufacturer image for EVERY
class through both models, then per class independently selects:

  - SEEN:   the image both models classify correctly with the highest
            minimum confidence (i.e. neither model is shaky about it).
  - UNSEEN: the image the baseline model does worst on -- wrong prediction
            first, then lowest confidence among wrong predictions (falling
            back to lowest-confidence correct prediction if the baseline
            got every unseen image in that class right).

This is a communication-focused, intentionally-selected view (like the other
case-study scripts) -- it is NOT a substitute for the unbiased full OOD
report in reports/paired_compare_ood.json. Two design choices keep it honest
rather than a highlight reel:

  1. Selection is per-class, not pooled -- every class with qualifying
     images gets exactly one board, unlike the extreme-showcase script where
     one easy class can crowd out the others.
  2. Classes where the improved model doesn't win (both models fail, or the
     improved model regresses) still get a board and are labelled as such --
     nothing is filtered out for looking bad.

Usage
-----
    python src/build_drastic_case_study_boards.py

Requires experiments/manufacturer_shift/baseline_train/ and .../ood_eval/ to
exist (see README.md "Option C" steps 1-3) and models/v3_baseline.tflite /
models/v3_improved.tflite to exist (README.md "Option C" steps 4-5).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.build_case_study_boards import _render_panel
from src.config import CLASS_LABELS
from src.preprocess import preprocess_image_path

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CANVAS_W = 1140


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build per-class seen-vs-unseen boards selected by measured confidence."
    )
    parser.add_argument("--seen-root", default="experiments/manufacturer_shift/baseline_train")
    parser.add_argument("--unseen-root", default="experiments/manufacturer_shift/ood_eval")
    parser.add_argument("--baseline-model", default="models/v3_baseline.tflite")
    parser.add_argument("--improved-model", default="models/v3_improved.tflite")
    parser.add_argument("--out-dir", default="experiments/manufacturer_shift/reports/image_comparisons")
    parser.add_argument(
        "--scan-json",
        default="experiments/manufacturer_shift/reports/full_confidence_scan.json",
        help="Where to cache every image's predictions, so re-running --rescore=False skips inference.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        default=True,
        help="Re-run inference over every image (default). Pass --no-rescore to reuse --scan-json.",
    )
    parser.add_argument("--no-rescore", dest="rescore", action="store_false")
    return parser


def _load_interpreter(path: str):
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    out = it.get_output_details()[0]["index"]
    return it, inp, out


def _predict(it, inp_idx: int, out_idx: int, path: str):
    x = preprocess_image_path(path)
    x = np.expand_dims(x, 0).astype(np.float32)
    it.set_tensor(inp_idx, x)
    it.invoke()
    probs = it.get_tensor(out_idx)[0]
    idx = int(np.argmax(probs))
    return CLASS_LABELS[idx], float(probs[idx])


def _scan(seen_root: Path, unseen_root: Path, baseline_model: str, improved_model: str,
          classes: List[str]) -> Dict[str, Any]:
    b_it, b_in, b_out = _load_interpreter(baseline_model)
    i_it, i_in, i_out = _load_interpreter(improved_model)

    results: Dict[str, Any] = {"seen": {}, "unseen": {}}
    for cls in classes:
        seen_dir = seen_root / cls
        unseen_dir = unseen_root / cls

        seen_rows = []
        if seen_dir.is_dir():
            for fn in sorted(os.listdir(seen_dir)):
                if Path(fn).suffix.lower() not in _IMAGE_EXTS:
                    continue
                p = str(seen_dir / fn)
                bp, bc = _predict(b_it, b_in, b_out, p)
                ip, ic = _predict(i_it, i_in, i_out, p)
                seen_rows.append({
                    "file": fn, "baseline_pred": bp, "baseline_conf": bc,
                    "improved_pred": ip, "improved_conf": ic,
                    "both_correct": (bp == cls and ip == cls),
                    "min_conf": min(bc, ic),
                })

        unseen_rows = []
        if unseen_dir.is_dir():
            for fn in sorted(os.listdir(unseen_dir)):
                if Path(fn).suffix.lower() not in _IMAGE_EXTS:
                    continue
                p = str(unseen_dir / fn)
                bp, bc = _predict(b_it, b_in, b_out, p)
                ip, ic = _predict(i_it, i_in, i_out, p)
                unseen_rows.append({
                    "file": fn, "baseline_pred": bp, "baseline_conf": bc,
                    "improved_pred": ip, "improved_conf": ic,
                    "baseline_correct": bp == cls, "improved_correct": ip == cls,
                })

        results["seen"][cls] = seen_rows
        results["unseen"][cls] = unseen_rows

    return results


def _fit_text(text: str, font, base_scale: float, max_w: int, thickness: int) -> float:
    scale = base_scale
    while scale > 0.3:
        (w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if w <= max_w:
            return scale
        scale -= 0.02
    return scale


def _make_board(cls: str, seen_root: Path, unseen_root: Path, seen_row: Dict, unseen_row: Dict,
                 subtitle: str, tag: str, out_dir: Path) -> Path:
    seen_path = seen_root / cls / seen_row["file"]
    unseen_path = unseen_root / cls / unseen_row["file"]

    left = _render_panel(
        seen_path, "SEEN  --  reference photo",
        seen_row["baseline_pred"], seen_row["baseline_conf"],
        seen_row["improved_pred"], seen_row["improved_conf"],
    )
    right = _render_panel(
        unseen_path, "UNSEEN  --  different manufacturer",
        unseen_row["baseline_pred"], unseen_row["baseline_conf"],
        unseen_row["improved_pred"], unseen_row["improved_conf"],
    )
    gap = np.full((760, 20, 3), 45, dtype=np.uint8)
    body = np.concatenate([left, gap, right], axis=1)

    header = np.zeros((110, CANVAS_W, 3), dtype=np.uint8)
    header[:] = (8, 8, 8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    title_txt = f"Class: {cls}"
    s1 = _fit_text(title_txt, font, 0.9, CANVAS_W - 24, 2)
    s2 = _fit_text(subtitle, font, 0.58, CANVAS_W - 24, 1)
    cv2.putText(header, title_txt, (12, 38), font, s1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, subtitle, (12, 74), font, s2, (192, 192, 192), 1, cv2.LINE_AA)
    cv2.putText(header, f"[{tag}]", (12, 100), font, 0.5, (140, 140, 140), 1, cv2.LINE_AA)

    final = np.concatenate([header, body], axis=0)
    out_file = out_dir / f"{cls}_DRASTIC_seen_vs_unseen.png"
    cv2.imwrite(str(out_file), final)
    return out_file


def _build_gallery(created: List[tuple], out_dir: Path) -> Path:
    imgs = []
    for cls, _tag, p in created:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append((cls, img))

    cols = 2
    rows = (len(imgs) + cols - 1) // cols
    thumb_w, thumb_h = 980, 660
    pad = 24
    label_h = 30
    canvas_h = pad + rows * (thumb_h + label_h + pad)
    canvas_w = pad + cols * (thumb_w + pad)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)
    for i, (title, img) in enumerate(imgs):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + label_h + pad)
        thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        canvas[y:y + thumb_h, x:x + thumb_w] = thumb
        cv2.putText(canvas, title, (x + 8, y + thumb_h + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (236, 236, 236), 2, cv2.LINE_AA)

    gallery_path = out_dir / "ALL_CLASSES_DRASTIC_gallery.png"
    cv2.imwrite(str(gallery_path), canvas)
    return gallery_path


def main() -> None:
    args = _build_parser().parse_args()
    seen_root = Path(args.seen_root)
    unseen_root = Path(args.unseen_root)
    out_dir = Path(args.out_dir)
    scan_json = Path(args.scan_json)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = [c for c in CLASS_LABELS if c not in ("unknown", "tylenol_acetaminophen")]

    if args.rescore or not scan_json.exists():
        results = _scan(seen_root, unseen_root, args.baseline_model, args.improved_model, classes)
        scan_json.parent.mkdir(parents=True, exist_ok=True)
        with open(scan_json, "w") as f:
            json.dump(results, f, indent=2)
    else:
        with open(scan_json) as f:
            results = json.load(f)

    created = []
    for cls in classes:
        seen_rows = [r for r in results["seen"][cls] if r["both_correct"]]
        seen_rows.sort(key=lambda r: -r["min_conf"])
        unseen_rows = sorted(results["unseen"][cls], key=lambda r: (r["baseline_correct"], r["baseline_conf"]))
        if not seen_rows or not unseen_rows:
            print(f"SKIP {cls}: no qualifying images (seen={len(seen_rows)}, unseen={len(unseen_rows)})")
            continue
        seen_row = seen_rows[0]
        unseen_row = unseen_rows[0]

        b_ok, i_ok = unseen_row["baseline_correct"], unseen_row["improved_correct"]
        if not b_ok and i_ok:
            tag = "baseline fails, improved recovers"
            subtitle = (f"Reference: {seen_row['min_conf']*100:.0f}% confident, correct.  "
                        f"Unseen: baseline WRONG at {unseen_row['baseline_conf']*100:.0f}% "
                        f"({unseen_row['baseline_pred']}) -> improved correct at {unseen_row['improved_conf']*100:.0f}%.")
        elif not b_ok and not i_ok:
            tag = "genuinely hard case -- both models fail"
            subtitle = (f"Reference: {seen_row['min_conf']*100:.0f}% confident, correct.  "
                        f"Unseen: BOTH models wrong (baseline {unseen_row['baseline_conf']*100:.0f}% "
                        f"{unseen_row['baseline_pred']}, improved {unseen_row['improved_conf']*100:.0f}% {unseen_row['improved_pred']}).")
        elif b_ok and not i_ok:
            tag = "improved regresses on this one image"
            subtitle = (f"Reference: {seen_row['min_conf']*100:.0f}% confident, correct.  "
                        f"Unseen: baseline correct but only {unseen_row['baseline_conf']*100:.0f}% confident; "
                        f"improved flips WRONG to {unseen_row['improved_pred']} at {unseen_row['improved_conf']*100:.0f}%.")
        else:
            tag = "no failure found -- this class transfers cleanly"
            subtitle = (f"Reference: {seen_row['min_conf']*100:.0f}% confident, correct.  "
                        f"Unseen: both models still correct (baseline {unseen_row['baseline_conf']*100:.0f}%, "
                        f"improved {unseen_row['improved_conf']*100:.0f}%) -- no drama on this class.")

        out_file = _make_board(cls, seen_root, unseen_root, seen_row, unseen_row, subtitle, tag, out_dir)
        created.append((cls, tag, out_file))
        print(f"{cls:<26} [{tag}] -> {out_file.name}")

    if created:
        gallery = _build_gallery(created, out_dir)
        print("Gallery:", gallery.as_posix())


if __name__ == "__main__":
    main()
