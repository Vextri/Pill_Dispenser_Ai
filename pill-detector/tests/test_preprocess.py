"""
tests/test_preprocess.py
========================
Unit tests for the src/preprocess.py module.

These tests cover the full preprocessing pipeline without requiring a trained
model, TensorFlow, or any real images — only OpenCV, NumPy, and the standard
library are needed.

Run with
--------
    python -m pytest tests/test_preprocess.py -v
    # or, without pytest:
    python tests/test_preprocess.py
"""

import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

# ── Add repo root to sys.path so 'from src.xxx import' works ────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import IMAGE_SIZE  # noqa: E402
from src.preprocess import (  # noqa: E402
    load_reference_background,
    preprocess_frame,
    preprocess_image_path,
    resize_and_convert,
    subtract_background,
)


# ===========================================================================
# Helper factories
# ===========================================================================

def _random_bgr(h: int = 480, w: int = 640) -> np.ndarray:
    """Random BGR uint8 image — simulates a raw webcam frame."""
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def _solid_bgr(h: int = 480, w: int = 640, color: tuple = (128, 128, 128)) -> np.ndarray:
    """Solid-colour BGR uint8 image — useful for deterministic tests."""
    img      = np.zeros((h, w, 3), dtype=np.uint8)
    img[:]   = color
    return img


def _write_temp_jpeg(arr: np.ndarray) -> str:
    """Save arr as a JPEG to a temp file and return the path."""
    fd, path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    cv2.imwrite(path, arr)
    return path


# ===========================================================================
# resize_and_convert()
# ===========================================================================

class TestResizeAndConvert(unittest.TestCase):
    """Tests for resize_and_convert(bgr) → float32 RGB at IMAGE_SIZE."""

    def test_output_shape(self):
        """Result must be (H, W, 3) matching IMAGE_SIZE."""
        result = resize_and_convert(_random_bgr())
        expected = (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
        self.assertEqual(result.shape, expected)

    def test_output_dtype_is_float32(self):
        result = resize_and_convert(_random_bgr())
        self.assertEqual(result.dtype, np.float32)

    def test_values_in_0_255(self):
        """Pixel values must stay in [0, 255] — model handles [-1,1] internally."""
        result = resize_and_convert(_random_bgr())
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 255.0)

    def test_bgr_to_rgb_channel_order(self):
        """
        A pure-blue BGR image (B=255, G=0, R=0) should become a pure-blue
        RGB image where channel-2 is 255 and channels 0,1 are ~0.
        """
        blue_bgr = _solid_bgr(color=(255, 0, 0))   # OpenCV: B=255, G=0, R=0
        result   = resize_and_convert(blue_bgr)
        # After BGR→RGB: R=0, G=0, B=255  →  channel indices 0,1,2 in RGB
        self.assertAlmostEqual(float(result[..., 0].mean()), 0.0,   delta=1.0)   # R
        self.assertAlmostEqual(float(result[..., 1].mean()), 0.0,   delta=1.0)   # G
        self.assertAlmostEqual(float(result[..., 2].mean()), 255.0, delta=1.0)   # B

    def test_handles_non_square_input(self):
        """Non-square (portrait) input should be resized to IMAGE_SIZE without error."""
        tall = _random_bgr(h=800, w=400)
        result = resize_and_convert(tall)
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))

    def test_handles_tiny_input(self):
        """1×1 input should be upscaled without crashing."""
        tiny   = np.array([[[200, 100, 50]]], dtype=np.uint8)  # 1×1
        result = resize_and_convert(tiny)
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))


# ===========================================================================
# preprocess_frame()
# ===========================================================================

class TestPreprocessFrame(unittest.TestCase):
    """Tests for the main inference-time preprocessing pipeline."""

    def test_output_shape_and_dtype(self):
        result = preprocess_frame(_random_bgr())
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
        self.assertEqual(result.dtype, np.float32)

    def test_black_frame_produces_zeros(self):
        """All-black input should produce all-zero output."""
        black  = np.zeros((480, 640, 3), dtype=np.uint8)
        result = preprocess_frame(black)
        self.assertTrue(np.all(result == 0.0))

    def test_white_frame_produces_255(self):
        """All-white input should produce output close to 255."""
        white  = np.full((480, 640, 3), 255, dtype=np.uint8)
        result = preprocess_frame(white)
        self.assertAlmostEqual(float(result.mean()), 255.0, delta=1.0)

    def test_does_not_modify_input(self):
        """The original frame array must not be mutated."""
        frame    = _random_bgr()
        original = frame.copy()
        preprocess_frame(frame)
        np.testing.assert_array_equal(frame, original)

    def test_bg_subtraction_skipped_without_reference(self):
        """
        enable_bg_subtraction=True but reference_frame=None should not raise;
        the frame should still be processed normally.
        """
        frame  = _random_bgr()
        result = preprocess_frame(frame, reference_frame=None, enable_bg_subtraction=True)
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))

    def test_bg_subtraction_with_reference(self):
        """
        Providing a matching reference should not change output shape/dtype,
        even if background subtraction is toggled on.
        """
        frame = _random_bgr()
        ref   = frame.copy()
        result = preprocess_frame(frame, reference_frame=ref, enable_bg_subtraction=True)
        self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
        self.assertEqual(result.dtype, np.float32)

    def test_bg_subtraction_disabled_flag(self):
        """enable_bg_subtraction=False should skip the subtraction step."""
        frame = _random_bgr()
        ref   = np.zeros_like(frame)   # very different from frame
        # With subtraction off, result should equal the plain preprocess
        no_sub = preprocess_frame(frame, reference_frame=ref, enable_bg_subtraction=False)
        plain  = preprocess_frame(frame, reference_frame=None, enable_bg_subtraction=False)
        np.testing.assert_array_almost_equal(no_sub, plain)


# ===========================================================================
# subtract_background()
# ===========================================================================

class TestSubtractBackground(unittest.TestCase):
    """Tests for the optional background-subtraction helper."""

    def test_identical_frames_yield_black_output(self):
        """
        When frame == reference, every pixel is foreground probability 0 →
        all output pixels should be masked out (black).
        """
        frame  = _solid_bgr(color=(120, 160, 200))
        ref    = frame.copy()
        result = subtract_background(frame, ref, threshold=10)
        self.assertEqual(result.shape, frame.shape)
        self.assertTrue(np.all(result == 0))

    def test_large_foreground_region_survives(self):
        """
        A white object on a grey background should have non-zero pixels
        after subtraction.
        """
        ref   = _solid_bgr(color=(130, 130, 130))
        frame = _solid_bgr(color=(130, 130, 130))
        # Insert a bright 80×80 'pill' in the centre
        frame[200:280, 280:360] = 240

        result = subtract_background(frame, ref, threshold=15)
        centre_region = result[200:280, 280:360]
        self.assertGreater(float(centre_region.mean()), 0.0,
                           msg="Foreground pill region should survive masking.")

    def test_handles_size_mismatch(self):
        """
        subtract_background must resize the reference if sizes differ and
        return output with the same shape as the input frame.
        """
        frame  = _solid_bgr(h=480, w=640, color=(200, 200, 200))
        ref    = _solid_bgr(h=240, w=320, color=(200, 200, 200))
        result = subtract_background(frame, ref)
        self.assertEqual(result.shape, frame.shape)

    def test_threshold_zero_masks_nothing(self):
        """
        threshold=0 means even zero-difference pixels are foreground,
        so the output should equal the input.
        """
        frame  = _random_bgr()
        ref    = np.zeros_like(frame)  # everything is "different"
        result = subtract_background(frame, ref, threshold=0)
        # With threshold=0 every pixel is above threshold → mask is all 255
        # so output should equal the input frame
        np.testing.assert_array_equal(result, frame)


# ===========================================================================
# load_reference_background()
# ===========================================================================

class TestLoadReferenceBackground(unittest.TestCase):
    """Tests for the reference background loader."""

    def test_returns_none_for_nonexistent_path(self):
        """A missing file should return None, not raise an exception."""
        result = load_reference_background("/nonexistent/path/reference_bg.jpg")
        self.assertIsNone(result)

    def test_loads_valid_jpeg(self):
        """A valid JPEG file should be returned as a uint8 NumPy array."""
        tmp_img = _solid_bgr(64, 64, (100, 150, 200))
        path    = _write_temp_jpeg(tmp_img)
        try:
            result = load_reference_background(path)
            self.assertIsNotNone(result)
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.dtype, np.uint8)
        finally:
            os.unlink(path)


# ===========================================================================
# preprocess_image_path()
# ===========================================================================

class TestPreprocessImagePath(unittest.TestCase):
    """Tests for the disk-loading convenience wrapper."""

    def test_raises_for_missing_file(self):
        """FileNotFoundError expected for a non-existent path."""
        with self.assertRaises(FileNotFoundError):
            preprocess_image_path("/no/such/file.jpg")

    def test_output_shape_and_dtype_for_valid_image(self):
        """A valid image file should produce the correct output shape and dtype."""
        img  = _random_bgr(300, 400)
        path = _write_temp_jpeg(img)
        try:
            result = preprocess_image_path(path)
            self.assertEqual(result.shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
            self.assertEqual(result.dtype, np.float32)
        finally:
            os.unlink(path)

    def test_raises_for_corrupted_file(self):
        """ValueError expected when OpenCV cannot decode the file."""
        fd, path = tempfile.mkstemp(suffix=".jpg")
        try:
            os.write(fd, b"NOT A JPEG FILE")
            os.close(fd)
            with self.assertRaises(ValueError):
                preprocess_image_path(path)
        finally:
            os.unlink(path)


# ===========================================================================
# Run directly
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
