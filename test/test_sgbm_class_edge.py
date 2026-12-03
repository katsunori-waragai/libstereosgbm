from pathlib import Path

import cv2
import numpy as np

import stereosgbm

TEST_IMG_DIR = Path(__file__).resolve().parent / "test-imgs"


def test_sgbm_edge_gray():
    grayL = cv2.imread(str(TEST_IMG_DIR / "left" / "left_motorcycle.png"), cv2.IMREAD_GRAYSCALE)
    grayR = cv2.imread(str(TEST_IMG_DIR / "right" / "right_motorcycle.png"), cv2.IMREAD_GRAYSCALE)

    window_size = 3
    min_disp = 0
    max_disp = 320

    disparity_calculator = stereosgbm.EdgeBasedDisparityCalculator(
        window_size=window_size, min_disp=min_disp, max_disp=max_disp
    )
    disparity = disparity_calculator.predict(grayL, grayR)

    assert disparity.shape[:2] == grayL.shape[:2]
    assert len(disparity.shape) == 2
    assert disparity.dtype in (np.float32, np.float64)
