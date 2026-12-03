"""
regression tests: compare disparity with the reference data in test/test-imgs/

The reference data were made with sgbm_class.py and sgbm_class_edge.py.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import stereosgbm

TEST_IMG_DIR = Path(__file__).resolve().parent / "test-imgs"
NAMES = ["motorcycle", "playtablep"]


def read_pair(name: str, flags=cv2.IMREAD_COLOR):
    left = cv2.imread(str(TEST_IMG_DIR / "left" / f"left_{name}.png"), flags)
    right = cv2.imread(str(TEST_IMG_DIR / "right" / f"right_{name}.png"), flags)
    assert left is not None and right is not None
    return left, right


@pytest.mark.parametrize("name", NAMES)
def test_sgbm_matches_reference(name):
    """
    Same as sgbm_class.py.

    The result is not bit-exact across CPUs: on x86_64 (opencv-python 3.4.18.65)
    about 98-99.8% of pixels are identical to the reference, and most of the
    others differ by 1/16 pixel (the resolution of StereoSGBM).
    """
    bgrL, bgrR = read_pair(name)
    disparity = stereosgbm.DisparityCalculator(window_size=3, min_disp=0, max_disp=320).predict_by_bgr(bgrL, bgrR)
    reference = np.load(TEST_IMG_DIR / "disparity" / f"disparity_{name}.npy")

    assert disparity.shape == reference.shape
    assert disparity.dtype == reference.dtype
    abs_diff = np.abs(disparity - reference)
    assert np.mean(abs_diff == 0) >= 0.95
    assert np.mean(abs_diff > 1.0) <= 0.01


@pytest.mark.parametrize("name", NAMES)
def test_edge_sgbm_matches_reference(name):
    """Same as sgbm_class_edge.py."""
    grayL, grayR = read_pair(name, cv2.IMREAD_GRAYSCALE)
    disparity = stereosgbm.EdgeBasedDisparityCalculator(window_size=3, min_disp=0, max_disp=320).predict(grayL, grayR)
    reference = np.load(TEST_IMG_DIR / "edge_disparity" / f"edge_disparity_{name}.npy")

    np.testing.assert_array_equal(disparity, reference)
