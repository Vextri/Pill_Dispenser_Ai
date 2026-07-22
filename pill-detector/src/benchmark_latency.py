"""
benchmark_latency.py
=====================
Measures TFLite inference latency on a single sample image, repeated N times.

USAGE
-----
    python src/benchmark_latency.py [--image PATH] [--model PATH] [--runs N]

Prints a clean summary table (mean / median / p95 / min / max) suitable for
including as evidence in a report.
"""

import argparse
import os
import sys
import time

import numpy as np

# ── allow running directly as  python src/benchmark_latency.py  ─────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CLASS_LABELS, DATA_DIR, TFLITE_MODEL_PATH  # noqa: E402
from src.preprocess import preprocess_image_path  # noqa: E402

DEFAULT_RUNS = 50
WARMUP_RUNS = 5


def find_default_sample_image() -> str:
    """Return the path to any real image under data/ that isn't 'unknown'."""
    for cls in CLASS_LABELS:
        if cls == "unknown":
            continue
        cls_dir = os.path.join(DATA_DIR, cls)
        if not os.path.isdir(cls_dir):
            continue
        for f in sorted(os.listdir(cls_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                return os.path.join(cls_dir, f)
    raise FileNotFoundError(
        "No sample image found under data/. Pass --image explicitly, or run "
        "prepare_dataset.py first."
    )


def load_interpreter(model_path: str):
    import tensorflow as tf

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"TFLite model not found: {model_path}")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details()


def benchmark(interpreter, input_details, output_details, input_data: np.ndarray, runs: int) -> np.ndarray:
    # Warm-up runs (excluded from the timed sample -- first calls pay a
    # one-time cost for interpreter/allocator setup that isn't representative
    # of steady-state inference).
    for _ in range(WARMUP_RUNS):
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()

    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]["index"])
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return times_ms


def print_summary(times_ms: np.ndarray, image_path: str, model_path: str, runs: int) -> None:
    width = 46
    print("=" * width)
    print("  TFLite Inference Latency Benchmark")
    print("=" * width)
    print(f"  Model : {model_path}")
    print(f"  Image : {os.path.basename(image_path)}")
    print(f"  Runs  : {runs}  (+{WARMUP_RUNS} warm-up, excluded)")
    print("-" * width)
    print(f"  {'Metric':<10}{'ms':>10}")
    print("-" * width)
    print(f"  {'Mean':<10}{times_ms.mean():>10.1f}")
    print(f"  {'Median':<10}{np.median(times_ms):>10.1f}")
    print(f"  {'P95':<10}{np.percentile(times_ms, 95):>10.1f}")
    print(f"  {'Min':<10}{times_ms.min():>10.1f}")
    print(f"  {'Max':<10}{times_ms.max():>10.1f}")
    print("=" * width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TFLite inference latency.")
    parser.add_argument("--image", default=None, help="Sample image to run (default: first available in data/).")
    parser.add_argument("--model", default=TFLITE_MODEL_PATH, help="Path to .tflite model.")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help=f"Number of timed runs (default: {DEFAULT_RUNS}).")
    args = parser.parse_args()

    image_path = args.image or find_default_sample_image()

    interpreter, input_details, output_details = load_interpreter(args.model)

    preprocessed = preprocess_image_path(image_path)
    input_data = np.expand_dims(preprocessed, axis=0).astype(np.float32)

    times_ms = benchmark(interpreter, input_details, output_details, input_data, args.runs)
    print_summary(times_ms, image_path, args.model, args.runs)


if __name__ == "__main__":
    main()
