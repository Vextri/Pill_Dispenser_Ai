# Trained models are saved here by  python src/train.py
#
#   models/pill_classifier.h5       ← Keras HDF5 (for further training)
#   models/pill_classifier.tflite   ← quantized TFLite (used by inference scripts)
#
# Both files are git-ignored because they are large binary artefacts.
# Regenerate them with:
#   python src/prepare_dataset.py --demo
#   python src/train.py
