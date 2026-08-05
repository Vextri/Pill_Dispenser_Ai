"""
train.py
========
Fine-tunes MobileNetV3-Large on the  data/<class>/  image folders and exports
both a Keras .h5 model and a quantized TensorFlow Lite model.

HOW TO RUN
----------
    python src/train.py

PREREQUISITES
-------------
    1.  pip install -r requirements.txt
    2.  python src/prepare_dataset.py --demo      (or --from-raw <dir>)

WHAT IT DOES
------------
    1.  Validates that data/<class>/ folders exist and contain images.
    2.  Creates training and validation data generators with augmentation.
    3.  Phase 1 — trains only the new classification head (backbone frozen).
    4.  Phase 2 — unfreezes the top FINE_TUNE_LAYERS backbone layers and
                  fine-tunes at a much lower learning rate.
    5.  Saves the best Keras model to  models/pill_classifier.h5
    6.  Converts it to a dynamic-range-quantized TFLite model and saves
        to  models/pill_classifier.tflite

UNKNOWN CLASS STRATEGY  (hybrid approach)
------------------------------------------
We use *both* an explicit "unknown" training class AND a confidence threshold:

  a) Explicit class: the "unknown" folder contains diverse negative examples
     (pills that don't belong to any known class).  Training on them teaches
     the network that "unknown" things look varied — not like any one shape or
     colour.  This regularises the output probability space so that truly
     foreign inputs produce spread-out, low-confidence softmax outputs.

  b) Confidence threshold (CONFIDENCE_THRESHOLD in config.py): even when the
     model's top-1 prediction is a known class, if its softmax probability is
     below the threshold the result is reported as "unknown / flagged for review".

Why hybrid instead of one or the other?
  - Threshold-only: the model will always pick the highest-probability known
    class.  Genuinely unknown pills can still receive spuriously high confidence
    because there is no class for the model to "escape" to.
  - Explicit class only: covers cases the training data included, but cannot
    guarantee coverage of every real-world unknown.  Also, if the threshold is
    not applied, an odd-angle image of a known pill might slip into "unknown".
  - Hybrid: the explicit class stabilises the probability space; the threshold
    catches the tail of uncertain genuine positives.
"""

import os
import sys
import argparse

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.optimizers import Adam

# ── allow running from repo root or from src/ ───────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (  # noqa: E402
    BATCH_SIZE,
    CLASS_LABELS,
    DATA_DIR,
    EPOCHS_FINE_TUNE,
    EPOCHS_HEAD_ONLY,
    FINE_TUNE_LAYERS,
    IMAGE_SIZE,
    KERAS_MODEL_PATH,
    LR_FINE_TUNE,
    LR_HEAD_ONLY,
    MODELS_DIR,
    NUM_CLASSES,
    TFLITE_MODEL_PATH,
    VALIDATION_SPLIT,
)


# ===========================================================================
# 1.  Validate the data directory
# ===========================================================================

def check_data_dir(data_dir: str = DATA_DIR) -> None:
    """
    Verify that every expected class folder exists and contains images.
    Raises FileNotFoundError with a helpful message if setup is incomplete.
    Prints a warning (but continues) if any class has fewer than 10 images.
    """
    missing = []
    for cls in CLASS_LABELS:
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):
            missing.append(cls)
        else:
            images = [
                f for f in os.listdir(cls_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if len(images) < 10:
                print(
                    f"  WARNING: '{cls}' has only {len(images)} images. "
                    "Consider adding more for better accuracy."
                )

    if missing:
        raise FileNotFoundError(
            f"Missing class folders in '{data_dir}': {missing}\n\n"
            "Run one of the following to populate the data directory:\n"
            "  python src/prepare_dataset.py --demo\n"
            "  python src/prepare_dataset.py --from-raw <path-to-nih-dataset>"
        )


# ===========================================================================
# 2.  Build the MobileNetV3-Large model
# ===========================================================================

def build_model(num_classes: int = NUM_CLASSES):
    """
    Build a transfer-learning model based on MobileNetV3-Large.

    Architecture
    ------------
    MobileNetV3-Large (ImageNet pretrained, top removed)
      └─ GlobalAveragePooling2D
         └─ BatchNormalization
            └─ Dropout(0.3)
               └─ Dense(256, ReLU)
                  └─ Dropout(0.2)
                     └─ Dense(num_classes, Softmax)

    include_preprocessing=True means the model's first layer rescales
    pixel values from [0, 255] to [-1, 1] internally.  Therefore training
    images should be passed in as raw [0, 255] float32 — no manual
    normalisation step is needed in the data pipeline.

    Returns
    -------
    (model, base_model) — the full model and the backbone reference so that
    the fine-tuning phase can unfreeze its top layers.
    """
    base_model = MobileNetV3Large(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,        # remove the original classification head
        weights="imagenet",       # start from ImageNet pretrained weights
        include_preprocessing=True,  # model handles [0,255] → [-1,1] rescaling
    )
    base_model.trainable = False  # Phase 1: freeze the entire backbone

    # Add a new classification head
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(0.3, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.2, name="drop2")(x)
    predictions = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(
        inputs=base_model.input,
        outputs=predictions,
        name="pill_classifier",
    )
    return model, base_model


# ===========================================================================
# 3.  Data pipeline  (Keras 3 / TF 2.16+ style)
# ===========================================================================

def make_datasets(data_dir: str = DATA_DIR):
    """
    Create training and validation tf.data.Dataset pipelines.

    Uses tf.keras.utils.image_dataset_from_directory, which is the
    recommended API in Keras 3 (ImageDataGenerator was removed in TF 2.16).

    Augmentation is applied via a tf.keras.Sequential of random layers
    mapped over the training dataset only.

    Images are returned as float32 in [0, 255].  The model's internal
    Rescaling layer (include_preprocessing=True) handles the final
    [0, 255] → [-1, 1] conversion, so we do not rescale here.

    Returns
    -------
    (train_ds, val_ds)  both are batched, shuffled/not-shuffled tf.data.Dataset.
    """
    common_kwargs = dict(
        directory=data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_LABELS,   # fix ordering: capsule_red=0, oval_orange=1, …
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=42,
        validation_split=VALIDATION_SPLIT,
    )

    # NOTE: `shuffle` here controls two things at once inside Keras --
    # (1) per-epoch batch order, AND (2) whether the file list is globally
    # shuffled *before* validation_split is applied. Passing shuffle=False
    # for the validation call (as earlier versions of this function did)
    # disables (2) as well, so the split is taken from the unshuffled,
    # class-grouped file list -- with class_names in the fixed CLASS_LABELS
    # order, the last 20% then lands entirely inside the last class
    # ("unknown"), leaving zero validation samples for every known class.
    # Both calls must shuffle with the same seed so they compute the same
    # global order and therefore a consistent, class-stratified split.
    train_ds = tf.keras.utils.image_dataset_from_directory(
        **common_kwargs, subset="training",  shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        **common_kwargs, subset="validation", shuffle=True,
    )

    # Augmentation layers (applied only during training)
    #
    # A more aggressive augmentation stack (full ±180° rotation, ±40%
    # brightness, horizontal+vertical flip, ±25% zoom, slight hue shift) was
    # tried here to artificially expand the effective per-class training set
    # (this dataset is capped at 13-20 real images/class -- see
    # prepare_dataset.py / config.py notes). It was reverted: validation
    # accuracy looked slightly better (88.1% vs 85.7%) but full-dataset
    # accuracy -- the more reliable check given the validation split is only
    # 42 images -- dropped sharply (81.8% -> 61.7%), with some classes (e.g.
    # hydrochlorothiazide_50mg) collapsing to genuine confusion, not just
    # under-confidence. With only 13-20 base images/class, that much
    # augmentation variance needs far more epochs/data than this dataset can
    # supply to converge on the harder distribution without sacrificing
    # accuracy on clean, unaugmented images -- which is what real inference
    # sees. These are the settings that produced the best verified result.
    augment = tf.keras.Sequential([
        layers.RandomRotation(factor=0.055),                   # ±20°
        layers.RandomBrightness(factor=0.30,
                                value_range=(0, 255)),         # ±30 % brightness
        layers.RandomFlip("horizontal"),
        layers.RandomZoom(height_factor=0.15,
                          width_factor=0.15,
                          fill_mode="nearest"),
        layers.RandomTranslation(height_factor=0.10,
                                 width_factor=0.10,
                                 fill_mode="nearest"),
    ], name="augmentation")

    # Cast to float32 (image_dataset_from_directory returns uint8 by default)
    def cast_and_augment(x, y):
        return augment(tf.cast(x, tf.float32), training=True), y

    def cast_only(x, y):
        return tf.cast(x, tf.float32), y

    train_ds = train_ds.map(cast_and_augment, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds   = val_ds.map(cast_only,          num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds   = val_ds.prefetch(tf.data.AUTOTUNE)

    print(f"  Class order: {CLASS_LABELS}")
    return train_ds, val_ds


# ===========================================================================
# 4.  Phase 1 — train only the classification head
# ===========================================================================

def train_head(
    model: tf.keras.Model,
    train_gen,
    val_gen,
) -> tf.keras.callbacks.History:
    """
    Phase 1: compile with a standard learning rate and train only the new
    classification head.  The MobileNetV3-Large backbone is fully frozen,
    which means we only update the ~0.3 M parameters in the dense layers.

    EarlyStopping restores the best weights and stops before overfitting.
    """
    model.compile(
        optimizer=Adam(learning_rate=LR_HEAD_ONLY),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print(f"\n── Phase 1: Training head only (up to {EPOCHS_HEAD_ONLY} epochs) ──")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_HEAD_ONLY,
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ===========================================================================
# 5.  Phase 2 — fine-tune the top backbone layers
# ===========================================================================

def fine_tune(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds,
    val_ds,
    keras_model_path: str = KERAS_MODEL_PATH,
) -> tf.keras.callbacks.History:
    """
    Phase 2: unfreeze the top FINE_TUNE_LAYERS backbone layers and continue
    training at a much lower learning rate (LR_FINE_TUNE).

    Why unfreeze only the top layers?
      The lower MobileNetV3 layers detect edges and simple textures — these
      features are universal and should not change.  The upper layers detect
      more abstract, domain-specific features that benefit from adapting to
      pill images.

    IMPORTANT: You must recompile after changing layer.trainable flags,
    otherwise TensorFlow does not update the list of tracked variables.
    """
    base_model.trainable = True

    # Keep all layers before the last FINE_TUNE_LAYERS frozen
    freeze_up_to = max(0, len(base_model.layers) - FINE_TUNE_LAYERS)
    for layer in base_model.layers[:freeze_up_to]:
        layer.trainable = False

    n_trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"\nUnfroze {n_trainable} / {len(base_model.layers)} backbone layers.")

    # Must recompile after trainability changes
    model.compile(
        optimizer=Adam(learning_rate=LR_FINE_TUNE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    os.makedirs(os.path.dirname(keras_model_path), exist_ok=True)
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=keras_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-9,
            verbose=1,
        ),
    ]

    print(f"\n── Phase 2: Fine-tuning (up to {EPOCHS_FINE_TUNE} epochs) ──")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE_TUNE,
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ===========================================================================
# 6.  Model export
# ===========================================================================

def save_keras_model(model: tf.keras.Model, keras_model_path: str = KERAS_MODEL_PATH) -> None:
    """Save the full Keras model to KERAS_MODEL_PATH in native Keras format."""
    os.makedirs(os.path.dirname(keras_model_path), exist_ok=True)
    model.save(keras_model_path)
    size_mb = os.path.getsize(keras_model_path) / 1e6
    print(f"  Keras model  →  {keras_model_path}  ({size_mb:.1f} MB)")


def export_tflite(model: tf.keras.Model, tflite_model_path: str = TFLITE_MODEL_PATH) -> None:
    """
    Convert the Keras model to a quantized TFLite flatbuffer and save it.

    Quantization used: Dynamic Range Quantization (tf.lite.Optimize.DEFAULT)
    ─────────────────────────────────────────────────────────────────────────
    • Weights are quantized to int8 at export time → ~4× smaller file.
    • Activations remain float32 at inference time → no calibration dataset
      is required.
    • Input dtype at inference: float32 in [0, 255]  (the model's internal
      Rescaling layer is preserved in the TFLite graph).
    • Good CPU speed/accuracy trade-off on any machine; no special hardware.

    For full int8 quantization (faster on ARM / edge devices with NEON):
      Set converter.target_spec.supported_ops to TFLITE_BUILTINS_INT8 and
      provide a representative_dataset callable for activation calibration.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(tflite_model_path), exist_ok=True)
    with open(tflite_model_path, "wb") as fh:
        fh.write(tflite_model)

    size_mb = len(tflite_model) / 1e6
    print(f"  TFLite model →  {tflite_model_path}  ({size_mb:.1f} MB)")


# ===========================================================================
# 7.  Main entry point
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/fine-tune the pill classifier and export Keras + TFLite models."
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Class-folder dataset root (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--keras-out",
        default=KERAS_MODEL_PATH,
        help=f"Output path for .keras model (default: {KERAS_MODEL_PATH}).",
    )
    parser.add_argument(
        "--tflite-out",
        default=TFLITE_MODEL_PATH,
        help=f"Output path for .tflite model (default: {TFLITE_MODEL_PATH}).",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    print("=" * 62)
    print("  Pill Classifier — Transfer Learning with MobileNetV3-Large")
    print("=" * 62)
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"Training data dir: {args.data_dir}")

    # Step 1: validate data
    print("\n[1/5] Checking data directory …")
    check_data_dir(args.data_dir)

    # Step 2: data pipeline
    print("\n[2/5] Building data pipeline \u2026")
    train_ds, val_ds = make_datasets(args.data_dir)

    # Step 3: build model
    print("\n[3/5] Building model \u2026")
    model, base_model = build_model()
    model.summary(expand_nested=False, show_trainable=True)

    # Step 4: two-phase training
    print("\n[4/5] Training \u2026")
    train_head(model, train_ds, val_ds)
    fine_tune(
        model,
        base_model,
        train_ds,
        val_ds,
        keras_model_path=args.keras_out,
    )

    # Step 5: export
    print("\n[5/5] Saving models …")
    save_keras_model(model, keras_model_path=args.keras_out)
    export_tflite(model, tflite_model_path=args.tflite_out)

    print("\n✔  Training complete!")
    print("   Test a single image :  python src/infer_image.py <path>")
    print("   Run live webcam demo:  python src/infer_webcam.py")


if __name__ == "__main__":
    main()
