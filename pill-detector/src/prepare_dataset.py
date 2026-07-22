"""
prepare_dataset.py
==================
Downloads (or guides you to download) the NIH NLM Pill Image Recognition (PIR)
Challenge dataset and reorganises a subset into the data/<class_name>/ structure
that train.py expects.

CHOSEN CLASSES
--------------
Three visually distinct pill types were selected so the live demo is easy to
read and the classifier has an easy job separating them:

  capsule_red   — red (or maroon) capsules         shape=CAPSULE  color=RED
  oval_orange   — oval orange / peach tablets       shape=OVAL     color=ORANGE
  round_white   — round white tablets               shape=ROUND    color=WHITE
  unknown       — diverse negative class (all other pill types in the dataset)

WHY THESE THREE?
  • Capsule vs. tablet is the clearest possible shape difference.
  • Red vs. orange vs. white are separable even under poor lighting.
  • All three appear frequently in the NIH PIR reference set, so you get
    enough examples without filtering too aggressively.

ADDING YOUR OWN IMAGES LATER
------------------------------
Drop .jpg / .jpeg / .png files into  data/<class_name>/
No code changes are needed — train.py scans the folders at runtime.
To add a brand-new class, add a folder, add the name to CLASS_LABELS in
config.py, and retrain.

USAGE
-----
  # Test the full pipeline without downloading anything:
  python src/prepare_dataset.py --demo

  # Reorganise an already-downloaded NIH PIR dataset:
  python src/prepare_dataset.py --from-raw <path/to/raw/folder>

  # Print manual download instructions:
  python src/prepare_dataset.py --instructions
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm

# ── allow running directly as  python src/prepare_dataset.py  ───────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    CLASS_LABELS,
    CLASS_SHAPE_COLOR,
    DATA_DIR,
    IMAGES_PER_KNOWN_CLASS,
    IMAGES_PER_UNKNOWN_CLASS,
    UNKNOWN_LABEL,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
KNOWN_CLASSES = [c for c in CLASS_LABELS if c != UNKNOWN_LABEL]
IMAGE_SIZE    = (224, 224)
RANDOM_SEED   = 42

# Demo mode generates a smaller set so it finishes quickly on any machine
DEMO_IMAGES_KNOWN   = 120
DEMO_IMAGES_UNKNOWN = 240

# ===========================================================================
# 1.  Manual download instructions
# ===========================================================================

INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════════════════╗
║       NIH NLM PIR Challenge — Manual Download Instructions                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

The NIH Pill Image Recognition dataset is free and public but may require a
browser-based one-time registration / data-use agreement.

Steps
-----
1.  Visit  https://pir.nlm.nih.gov/challenge/submission.html
    (archived mirror: https://www.nlm.nih.gov/research/visible/pills.html)

2.  Accept the Data Use Agreement and download the "Reference Set" ZIP(s).
    (Reference images are studio-quality — better for training on small counts.)

3.  Unzip everything into a single folder, e.g.
        pill-detector/raw/

4.  Run:
        python src/prepare_dataset.py --from-raw raw

The script will:
  • Locate and parse the metadata CSV (usually SPL_OSDF.csv or similar) to
    find each pill's shape and colour.
  • Assign images to  capsule_red / oval_orange / round_white / unknown.
  • Copy up to {known} images per known class and {unknown} for unknown into:
        data/capsule_red/
        data/oval_orange/
        data/round_white/
        data/unknown/

Expected raw folder layout (either variant is supported):
  raw/
    images/        ← flat folder of <pill_id>.jpg
    metadata.csv   ← columns: pill_id, shape, color, ...

  — OR —

  raw/
    <pill_id_1>/   ← one subfolder per pill type
      001.jpg
    <pill_id_2>/
      ...
    metadata.csv

If the metadata CSV uses different column names, open prepare_dataset.py and
update the _META_*_COLS lists near the top of parse_metadata().

──────────────────────────────────────────────────────────────────────────────
To test the full pipeline right now (no download required):

    python src/prepare_dataset.py --demo

This generates synthetic pill images and populates data/ so you can run
train.py immediately.
──────────────────────────────────────────────────────────────────────────────
""".format(known=IMAGES_PER_KNOWN_CLASS, unknown=IMAGES_PER_UNKNOWN_CLASS)


def print_instructions() -> None:
    print(INSTRUCTIONS)


# ===========================================================================
# 2.  Demo mode — synthetic PIL image generation
# ===========================================================================

def _add_noise(arr: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """Add Gaussian noise to a uint8 numpy array and clip back to [0, 255]."""
    noise = np.random.normal(0, sigma, arr.shape)
    return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _make_round_white(idx: int = 0) -> Image.Image:
    """Synthetic round white tablet on a neutral grey 'tray' background."""
    img  = Image.new("RGB", IMAGE_SIZE, color=(random.randint(145, 175),) * 3)
    draw = ImageDraw.Draw(img)

    cx, cy = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
    r = random.randint(52, 72)

    # Tablet body — off-white with slight cream variation
    pill_color = (
        random.randint(230, 255),
        random.randint(225, 250),
        random.randint(215, 238),
    )
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=pill_color)

    # Faint score line across the middle (common on generic tablets)
    line_color = (pill_color[0] - 30, pill_color[1] - 30, pill_color[2] - 30)
    draw.line([cx - r + 10, cy, cx + r - 10, cy], fill=line_color, width=2)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return Image.fromarray(_add_noise(np.array(img)))


def _make_oval_orange(idx: int = 0) -> Image.Image:
    """Synthetic oval orange tablet on a neutral grey background."""
    img  = Image.new("RGB", IMAGE_SIZE, color=(random.randint(140, 170),) * 3)
    draw = ImageDraw.Draw(img)

    cx, cy = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
    rw = random.randint(68, 88)   # half-width
    rh = random.randint(38, 52)   # half-height

    pill_color = (
        random.randint(205, 235),
        random.randint(95, 138),
        random.randint(15, 45),
    )
    draw.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=pill_color)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return Image.fromarray(_add_noise(np.array(img)))


def _make_capsule_red(idx: int = 0) -> Image.Image:
    """Synthetic red-and-white capsule on a neutral grey background."""
    img  = Image.new("RGB", IMAGE_SIZE, color=(random.randint(138, 168),) * 3)
    draw = ImageDraw.Draw(img)

    cx, cy    = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
    half_w    = random.randint(54, 68)
    half_h    = random.randint(20, 28)
    cap_r     = half_h  # radius of the rounded end-caps

    red_color  = (random.randint(155, 210), random.randint(8, 38), random.randint(8, 38))
    gray_color = (random.randint(198, 232),) * 3

    # Centre rectangle body
    draw.rectangle(
        [cx - half_w + cap_r, cy - half_h, cx + half_w - cap_r, cy + half_h],
        fill=red_color,
    )
    # Left rounded cap (red)
    draw.ellipse(
        [cx - half_w, cy - half_h, cx - half_w + 2 * cap_r, cy + half_h],
        fill=red_color,
    )
    # Right rounded cap (white/grey — the other half of the capsule)
    draw.ellipse(
        [cx + half_w - 2 * cap_r, cy - half_h, cx + half_w, cy + half_h],
        fill=gray_color,
    )
    # Seam line where the two halves join
    draw.line([cx, cy - half_h, cx, cy + half_h], fill=(90, 18, 18), width=1)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return Image.fromarray(_add_noise(np.array(img)))


def _make_unknown(idx: int = 0) -> Image.Image:
    """
    Diverse "unknown" pill — rotates through 5 colour/shape variants that do
    not resemble any of the three known classes.
    """
    bg_val = random.randint(128, 175)
    img    = Image.new("RGB", IMAGE_SIZE, color=(bg_val, bg_val, bg_val))
    draw   = ImageDraw.Draw(img)

    cx, cy  = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
    variant = idx % 5

    if variant == 0:     # blue oval
        color = (random.randint(25, 75), random.randint(75, 145), random.randint(175, 240))
        rw, rh = random.randint(58, 78), random.randint(33, 48)
        draw.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=color)

    elif variant == 1:   # yellow round
        color = (random.randint(225, 255), random.randint(195, 240), random.randint(18, 58))
        r = random.randint(38, 62)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    elif variant == 2:   # green oblong (wider aspect ratio than oval_orange)
        color = (random.randint(28, 95), random.randint(135, 195), random.randint(28, 95))
        rw, rh = random.randint(78, 94), random.randint(26, 36)
        draw.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=color)

    elif variant == 3:   # pink round
        color = (random.randint(208, 248), random.randint(95, 148), random.randint(145, 198))
        r = random.randint(33, 58)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    else:                # purple capsule
        c1 = (random.randint(98, 158), random.randint(28, 88), random.randint(148, 218))
        c2 = (random.randint(178, 228), random.randint(178, 228), random.randint(98, 158))
        hw, hh = random.randint(53, 70), random.randint(18, 28)
        cr = hh
        draw.rectangle([cx - hw + cr, cy - hh, cx + hw - cr, cy + hh], fill=c1)
        draw.ellipse([cx - hw, cy - hh, cx - hw + 2 * cr, cy + hh], fill=c1)
        draw.ellipse([cx + hw - 2 * cr, cy - hh, cx + hw, cy + hh], fill=c2)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return Image.fromarray(_add_noise(np.array(img)))


_GENERATORS = {
    "capsule_red": _make_capsule_red,
    "oval_orange": _make_oval_orange,
    "round_white": _make_round_white,
    UNKNOWN_LABEL: _make_unknown,
}


def create_demo_data(data_dir: str = DATA_DIR) -> None:
    """
    Populate data/<class>/ with synthetic pill images so the entire training
    and inference pipeline can be exercised without downloading anything.

    Each image gets a small random rotation to simulate a pill lying at
    different angles on the tray.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    counts = {cls: DEMO_IMAGES_KNOWN for cls in KNOWN_CLASSES}
    counts[UNKNOWN_LABEL] = DEMO_IMAGES_UNKNOWN

    for cls in CLASS_LABELS:
        out_dir = Path(data_dir) / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        n      = counts[cls]
        gen_fn = _GENERATORS[cls]
        print(f"  Generating {n:>3d} images  →  {out_dir}")

        for i in tqdm(range(n), desc=f"  {cls}", leave=False):
            img   = gen_fn(idx=i)
            angle = random.uniform(-18, 18)
            bg    = tuple(int(c) for c in img.getpixel((0, 0)))
            img   = img.rotate(angle, fillcolor=bg)
            img.save(out_dir / f"{cls}_{i:04d}.jpg", quality=90)

    print("\nDemo data created successfully.")
    _print_class_counts(data_dir)


# ===========================================================================
# 3.  From-raw mode — parse and reorganise the NIH PIR dataset
# ===========================================================================

# Candidate column names in the NIH PIR metadata CSV (tried in order).
# Edit these lists if your CSV uses different names.
_META_ID_COLS    = ["pillid", "pill_id", "id", "ndc", "ndc11", "splndc"]
_META_SHAPE_COLS = ["shape", "splshape_text", "pill_shape", "splshape"]
_META_COLOR_COLS = ["color", "splcolor_text", "pill_color", "splcolor"]
_META_IMG_COLS   = ["imageid", "image_id", "filename", "file_name", "image"]
_META_RXCUI_COLS = ["rxcui", "rx_cui", "rxnorm_cui"]


def _find_column(columns: list, candidates: list) -> Optional[str]:
    """Return the first candidate column name that exists (case-insensitive)."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def parse_metadata(meta_path: str) -> dict:
    """
    Parse the NIH PIR / C3PI metadata CSV.

    Returns
    -------
    dict mapping image-stem (uppercase, no extension) →
        {"pill_id": str, "rxcui": str, "shape": str, "color": str}

    Handles common column-name variations across different dataset releases.
    "rxcui" (RxNorm Concept Unique Identifier, when present) is the
    authoritative same-drug-product ID, used to match specific medications
    (see CLASS_SHAPE_COLOR in config.py) rather than just shape/color.
    """
    import csv

    records: dict = {}
    with open(meta_path, newline="", encoding="utf-8-sig") as fh:
        reader    = csv.DictReader(fh)
        cols      = reader.fieldnames or []
        id_col    = _find_column(cols, _META_ID_COLS)
        shape_col = _find_column(cols, _META_SHAPE_COLS)
        color_col = _find_column(cols, _META_COLOR_COLS)
        img_col   = _find_column(cols, _META_IMG_COLS)
        rxcui_col = _find_column(cols, _META_RXCUI_COLS)

        if not id_col:
            raise ValueError(
                f"Cannot find a pill-ID column in {meta_path}.\n"
                f"Columns found: {cols}\n"
                f"Expected one of: {_META_ID_COLS}"
            )

        for row in reader:
            pill_id = row[id_col].strip().upper()
            shape   = row[shape_col].strip().upper() if shape_col else ""
            color   = row[color_col].strip().upper() if color_col else ""
            rxcui   = row[rxcui_col].strip() if rxcui_col else ""
            img_key = (row[img_col].strip() if img_col else pill_id).upper()
            # Strip extension if present
            img_stem = Path(img_key).stem.upper()
            records[img_stem] = {
                "pill_id": pill_id, "rxcui": rxcui, "shape": shape, "color": color,
            }

    return records


def _build_rxcui_to_class() -> dict:
    """
    Build a { rxcui (str) : class_name } lookup from CLASS_SHAPE_COLOR.

    rxcui is the authoritative same-drug-product ID (RxNorm Concept Unique
    Identifier) and is used as the primary match key for specific-medication
    classes. Falls back to nothing if a class entry has no "rxcui" list
    (e.g. older shape/color-only configs) -- such classes simply never match
    via this path and everything lands in "unknown".
    """
    mapping: dict = {}
    for cls, criteria in CLASS_SHAPE_COLOR.items():
        for rxcui in criteria.get("rxcui", []):
            mapping[str(rxcui).strip()] = cls
    return mapping


_RXCUI_TO_CLASS = _build_rxcui_to_class()


def _assign_class(rxcui: str, shape: str, color: str) -> Optional[str]:
    """
    Map a pill's metadata to a class name.

    Primary match: exact rxcui membership in CLASS_SHAPE_COLOR (identifies a
    *specific* medication, not just a shape/color category -- many unrelated
    drugs share the same shape+color, so shape/color alone cannot
    disambiguate them).

    Fallback: legacy shape+color matching, only used for class entries that
    don't define an "rxcui" list at all (keeps old-style configs working).
    Returns None if nothing matches (the image becomes 'unknown').
    """
    cls = _RXCUI_TO_CLASS.get(str(rxcui).strip())
    if cls is not None:
        return cls

    for cls, criteria in CLASS_SHAPE_COLOR.items():
        if criteria.get("rxcui"):
            continue  # this class is rxcui-matched only; already checked above
        if shape in criteria.get("shape", []) and color in criteria.get("color", []):
            return cls
    return None


def _looks_like_a_known_class(shape: str, color: str) -> bool:
    """
    True if (shape, color) matches any known class's shape/color signature,
    even though rxcui didn't match (i.e. it's a *different* medication that
    just happens to look the same).

    Used to keep such images out of the "unknown" negative class: including
    a pink oval pill in "unknown" while clopidogrel_75mg (also a pink oval)
    is a known class gives the model contradictory training signal for that
    visual signature, dragging down accuracy on the real class rather than
    teaching a clean decision boundary.
    """
    for criteria in CLASS_SHAPE_COLOR.values():
        if shape in criteria.get("shape", []) and color in criteria.get("color", []):
            return True
    return False


def collect_image_paths(raw_dir: str) -> dict:
    """
    Recursively walk raw_dir and return
    { uppercase-stem : full Path } for every JPEG/PNG found.
    Supports both flat (raw/images/*.jpg) and nested (raw/<id>/*.jpg) layouts.
    """
    exts   = {".jpg", ".jpeg", ".png"}
    paths: dict = {}
    for p in Path(raw_dir).rglob("*"):
        if p.suffix.lower() in exts:
            paths[p.stem.upper()] = p
    return paths


def setup_from_raw(raw_dir: str, data_dir: str = DATA_DIR) -> None:
    """
    Parse the NIH PIR dataset located at raw_dir, assign class labels, and
    copy images into data/<class>/.

    raw_dir must contain:
      • One or more JPEG/PNG images (flat or in subfolders)
      • A metadata CSV with pill shape and colour columns
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    # Locate metadata CSV
    csv_files = list(raw_path.rglob("*.csv"))
    if not csv_files:
        print(
            "WARNING: No CSV metadata file found.\n"
            "All images will be placed in 'unknown' because shape/color is unavailable.\n"
            "Copy the metadata CSV into the raw directory and rerun to assign classes."
        )
        meta: dict = {}
    else:
        meta_path = csv_files[0]
        if len(csv_files) > 1:
            print(f"Multiple CSVs found; using {meta_path}")
        print(f"Parsing metadata: {meta_path} …")
        meta = parse_metadata(str(meta_path))
        print(f"  {len(meta):,} records loaded.")

    # Gather all image paths
    print("Scanning for images …")
    all_images = collect_image_paths(raw_dir)
    print(f"  {len(all_images):,} images found.")

    # Sort images into class buckets
    buckets: dict = {cls: [] for cls in CLASS_LABELS}
    excluded_lookalikes = 0
    for stem, img_path in all_images.items():
        record = meta.get(stem, {})
        rxcui  = record.get("rxcui", "")
        shape  = record.get("shape", "")
        color  = record.get("color", "")
        cls    = _assign_class(rxcui, shape, color)
        if cls is None:
            # Not one of our known medications -- but if it shares a known
            # class's shape+color, it would poison "unknown" with a visual
            # near-duplicate of a real class. Drop it entirely rather than
            # let it teach the model to be unsure about that signature.
            if _looks_like_a_known_class(shape, color):
                excluded_lookalikes += 1
                continue
            cls = UNKNOWN_LABEL
        buckets[cls].append(img_path)

    if excluded_lookalikes:
        print(
            f"  Excluded {excluded_lookalikes} image(s) from 'unknown': same "
            "shape+color as a known class but a different medication."
        )

    # Shuffle, limit, and copy
    random.seed(RANDOM_SEED)
    limits = {cls: IMAGES_PER_KNOWN_CLASS for cls in KNOWN_CLASSES}
    limits[UNKNOWN_LABEL] = IMAGES_PER_UNKNOWN_CLASS

    for cls in CLASS_LABELS:
        out_dir = Path(data_dir) / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        imgs = buckets[cls]
        random.shuffle(imgs)
        selected = imgs[: limits[cls]]

        print(f"  {cls}: copying {len(selected)} / {len(imgs)} available …")
        for src in tqdm(selected, desc=f"  {cls}", leave=False):
            shutil.copy2(src, out_dir / src.name)

    _print_class_counts(data_dir)


# ===========================================================================
# 4.  Helpers
# ===========================================================================

def _print_class_counts(data_dir: str) -> None:
    """Print the number of images found in each class directory."""
    print("\nFinal class counts:")
    for cls in CLASS_LABELS:
        cls_dir = Path(data_dir) / cls
        if cls_dir.exists():
            n = sum(
                1 for f in cls_dir.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            print(f"  {cls:<24s}  {n:>4d} images")
        else:
            print(f"  {cls:<24s}     0 images  ← folder missing")


# ===========================================================================
# 5.  CLI
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare the pill-detector dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demo images (no download required).",
    )
    group.add_argument(
        "--from-raw",
        metavar="RAW_DIR",
        help="Reorganise a locally-downloaded NIH PIR dataset folder.",
    )
    group.add_argument(
        "--instructions",
        action="store_true",
        help="Print manual download instructions and exit.",
    )
    p.add_argument(
        "--data-dir",
        default=DATA_DIR,
        metavar="DATA_DIR",
        help=f"Output data directory (default: {DATA_DIR}).",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.instructions:
        print_instructions()
        return

    if args.demo:
        print("Running in DEMO mode — generating synthetic pill images …\n")
        create_demo_data(args.data_dir)
    else:
        print(f"Loading NIH PIR dataset from: {args.from_raw}\n")
        setup_from_raw(args.from_raw, args.data_dir)

    print(
        "\nAll done!  Next step:\n"
        "    python src/train.py\n"
    )


if __name__ == "__main__":
    main()
