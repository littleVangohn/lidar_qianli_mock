"""XY grid counts and Gaussian density using frozen grid origin and dtype."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage
def density_grid(P: np.ndarray, cell: float):
    """Return XY points, grid origin and smoothed density."""
    xy = P[:, :2]
    lo = xy.min(axis=0) - 2 * cell
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 3)
    grid = np.zeros(shape, dtype=np.float64)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1.0)
    smooth = ndimage.gaussian_filter(grid, sigma=1.0)
    return xy, lo, smooth
