"""
build_case_study_boards.py
==========================
Create clearly labeled visual boards for the manufacturer-shift case study.

Each class board contains:
- Left image: seen-manufacturer sample (baseline_train)
- Right image: unseen-manufacturer sample (ood_eval)
- Under EACH image: both model predictions (baseline and improved)

Also writes a combined gallery image.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS
from src.preprocess import preprocess_image_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build manufacturer-shift case study comparison boards.")
    parser.add_argument("--seen-root", default="experiments/manufacturer_shift/baseline_train")
    parser.add_argument("--unseen-root", default="experiments/manufacturer_shift/ood_eval")
    parser.add_argument("--baseline-model", default="models/v3_baseline.tflite")
    parser.add_argument("--improved-model", default="models/v3_improved.tflite")
    parser.add_argument("--out-dir", default="experiments/manufacturer_shift/reports/image_comparisons")
    return parser


def _load_interpreter(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    out = it.get_output_details()[0]["index"]
    return it, inp, out


def _predict(it, inp_idx: int, out_idx: int, image_path: Path):
    x = preprocess_image_path(str(image_path))
    x = np.expand_dims(x, 0).astype(np.float32)
    it.set_tensor(inp_idx, x)
    it.invoke()
    probs = it.get_tensor(out_idx)[0]
    idx = int(np.argmax(probs))
    return CLASS_LABELS[idx], float(probs[idx])


def _pick_first_image(folder: Path) -> Optional[Path]:
    if not folder.exists():
        return None
    candidates = sorted([p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    return candidates[0] if candidates else None


def _render_panel(
    image_path: Path,
    panel_title: str,
    baseline_pred: str,
    baseline_conf: float,
    improved_pred: str,
    improved_conf: float,
) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    image = cv2.resize(image, (560, 520), interpolation=cv2.INTER_AREA)
    panel = np.zeros((760, 560, 3), dtype=np.uint8)
    panel[:] = (26, 26, 26)
    panel[130:650, :, :] = image

    cv2.putText(panel, panel_title, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, image_path.name[:65], (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (175, 175, 175), 1, cv2.LINE_AA)
    cv2.putText(panel, "Both models score THIS same image:", (14, 682), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(panel, f"baseline: {baseline_pred} ({baseline_conf:.2f})", (14, 716), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (90, 195, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"improved: {improved_pred} ({improved_conf:.2f})", (14, 746), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (140, 255, 170), 2, cv2.LINE_AA)
    return panel


def _build_gallery(boards: List[Path], out_path: Path) -> None:
    if not boards:
        return

    images = []
    for p in boards:
        img = cv2.imread(str(p))
        if img is not None:
            images.append((p.stem.replace("_explained", ""), img))

    if not images:
        return

    cols = 2
    rows = (len(images) + cols - 1) // cols
    thumb_w, thumb_h = 980, 660
    pad = 24
    label_h = 42

    canvas_h = pad + rows * (thumb_h + label_h + pad)
    canvas_w = pad + cols * (thumb_w + pad)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)

    for i, (title, img) in enumerate(images):
        r = i // cols
        c = i % cols
        x = pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + label_h + pad)

        thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        canvas[y:y + thumb_h, x:x + thumb_w] = thumb
        cv2.putText(canvas, title, (x + 8, y + thumb_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (236, 236, 236), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    args = _build_parser().parse_args()

    seen_root = Path(args.seen_root)
    unseen_root = Path(args.unseen_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    b_it, b_in, b_out = _load_interpreter(Path(args.baseline_model))
    i_it, i_in, i_out = _load_interpreter(Path(args.improved_model))

    created_boards: List[Path] = []

    for cls in CLASS_LABELS:
        seen_img = _pick_first_image(seen_root / cls)
        unseen_img = _pick_first_image(unseen_root / cls)
        if seen_img is None or unseen_img is None:
            continue

        sb_pred, sb_conf = _predict(b_it, b_in, b_out, seen_img)
        si_pred, si_conf = _predict(i_it, i_in, i_out, seen_img)
        ub_pred, ub_conf = _predict(b_it, b_in, b_out, unseen_img)
        ui_pred, ui_conf = _predict(i_it, i_in, i_out, unseen_img)

        left = _render_panel(
            seen_img,
            f"SEEN manufacturer image | true class: {cls}",
            sb_pred,
            sb_conf,
            si_pred,
            si_conf,
        )
        right = _render_panel(
            unseen_img,
            f"UNSEEN manufacturer image | true class: {cls}",
            ub_pred,
            ub_conf,
            ui_pred,
            ui_conf,
        )

        gap = np.full((760, 20, 3), 45, dtype=np.uint8)
        body = np.concatenate([left, gap, right], axis=1)

        header = np.zeros((84, body.shape[1], 3), dtype=np.uint8)
        header[:] = (8, 8, 8)
        cv2.putText(header, f"Class: {cls}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            header,
            "Interpretation: each photo is scored twice (baseline and improved).",
            (12, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (192, 192, 192),
            1,
            cv2.LINE_AA,
        )

        final = np.concatenate([header, body], axis=0)
        out_path = out_dir / f"{cls}_seen_vs_unseen_explained.png"
        cv2.imwrite(str(out_path), final)
        created_boards.append(out_path)

    gallery_path = out_dir / "ALL_CLASSES_seen_vs_unseen_explained_gallery.png"
    _build_gallery(created_boards, gallery_path)

    print("Created boards:")
    for p in created_boards:
        print(p.as_posix())
    print(f"Created gallery: {gallery_path.as_posix()}")


if __name__ == "__main__":
    main()
