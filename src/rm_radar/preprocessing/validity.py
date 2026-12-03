"""Frozen P1 validity checks, including inclusive range bounds."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

def valid_echoes(xyz, world, valid, ranges, max_range_m):
    """Return validity for aligned [N,3] coordinates and [N] flags/ranges."""
    return (valid & np.isfinite(xyz).all(axis=1) & np.isfinite(world).all(axis=1)
            & np.isfinite(ranges) & (ranges >= 0) & (ranges <= max_range_m))
