"""Measure grayscale and sharpness proxies, without inferring weather."""

import cv2
import numpy as np


def metrics(gray: np.ndarray) -> dict:
    return dict(
        brightness=gray.mean(),
        contrast=gray.std(),
        laplacian_variance=cv2.Laplacian(gray, cv2.CV_64F).var(),
    )
