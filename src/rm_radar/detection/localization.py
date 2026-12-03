"""Median localization and uncalibrated point-cloud shape covariance."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import ResolvedDetection, SpatialObservation
def center_of(P: np.ndarray, mode: str = "median") -> np.ndarray:
    """Return the frozen coordinate-wise median in world metres."""
    if mode != "median":
        raise ValueError("Frozen baseline requires median localization")
    return np.median(P, axis=0)

def covariance_of(P: np.ndarray) -> np.ndarray:
    if len(P) < 3:
        return np.eye(3) * 0.25 ** 2
    C = np.cov(P.T, bias=True) + np.eye(3) * 1e-6
    return C

def localize(det: ResolvedDetection, points: np.ndarray, mode: str,
             timestamp_ns: int) -> SpatialObservation:
    P = points[det.point_indices]
    xyz = center_of(P, mode)
    cov = covariance_of(P)
    return SpatialObservation(
        detection_id=det.detection_id,
        xyz_world=xyz,
        covariance_3x3=cov,
        visible_geometry=f"n={len(P)}",
        timestamp_ns=int(timestamp_ns),
        quality=det.quality,
        n_points=len(P),
    )
