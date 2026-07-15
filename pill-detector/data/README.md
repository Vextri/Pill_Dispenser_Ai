# Training images live here, organised into one subfolder per class.
#
# Expected layout (populated by  python src/prepare_dataset.py):
#
#   data/
#     capsule_red/    ← red capsule images (.jpg / .jpeg / .png)
#     oval_orange/    ← oval orange tablet images
#     round_white/    ← round white tablet images
#     unknown/        ← negative-class images (other pill types)
#
# To add a new class:
#   1. mkdir data/<new_class_name>/
#   2. Drop images in.
#   3. Add the class name to CLASS_LABELS in src/config.py.
#   4. Retrain.
#
# Image files are git-ignored (see .gitignore); this README is tracked.
