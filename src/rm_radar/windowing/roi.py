"""Inclusive world-coordinate region of interest."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

def roi_mask(points: np.ndarray, roi) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = roi
    P = np.asarray(points, dtype=float)
    return ((P[:, 0] >= x0) & (P[:, 0] <= x1) &
            (P[:, 1] >= y0) & (P[:, 1] <= y1) &
            (P[:, 2] >= z0) & (P[:, 2] <= z1))
