"""Frozen peak splitting, subgroup filtering and fallback."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage
from ..contracts import CandidateCluster, ResolvedDetection, TrackPrior
from .bev_density import density_grid
def _resolved(cand: CandidateCluster, groups: Sequence[np.ndarray], source: str,
              points: np.ndarray, quality: str = "ok") -> List[ResolvedDetection]:
    out = []
    for g in groups:
        g = np.asarray(g, dtype=np.int64)
        if len(g) < 5:
            continue
        global_idx = cand.point_indices[g]
        P = points[global_idx]
        # evidence: compactness relative to a 0.75 m robot footprint
        ext = P.max(axis=0) - P.min(axis=0)
        score = float(min(1.0, 1.0 / (1.0 + max(0.0, max(ext[0], ext[1]) - 0.9))))
        out.append(ResolvedDetection(
            detection_id=-1, point_indices=global_idx, split_source=source,
            evidence_score=score, n_points=len(g), quality=quality,
            source_candidate_id=cand.candidate_id,
        ))
    return out

def _one(cand: CandidateCluster, points: np.ndarray, source: str = "none") -> List[ResolvedDetection]:
    return _resolved(cand, [np.arange(cand.n_points)], source, points)
def _peak_groups(P: np.ndarray, cell: float = 0.20, min_sep: float = 0.90,
                 max_parts: int = 4) -> List[np.ndarray]:
    xy, lo, smooth = density_grid(P, cell)
    local_max = ndimage.maximum_filter(smooth, size=5)
    cand = np.argwhere((smooth == local_max) & (smooth > 0))
    if len(cand) == 0:
        return [np.arange(len(P))]
    cand_xy = lo + (cand + 0.5) * cell
    order = np.argsort([-smooth[tuple(c)] for c in cand])
    peaks = []
    for j in order:
        p = cand_xy[j]
        if all(np.linalg.norm(p - q) >= min_sep for q in peaks):
            peaks.append(p)
        if len(peaks) >= max_parts:
            break
    if len(peaks) < 2:
        return [np.arange(len(P))]
    peaks = np.asarray(peaks)
    assign = np.argmin(((xy[:, None, :] - peaks[None, :, :]) ** 2).sum(axis=2), axis=1)
    groups = [np.flatnonzero(assign == i) for i in range(len(peaks))]
    groups = [g for g in groups if len(g) >= 5]
    return groups if len(groups) >= 2 else [np.arange(len(P))]
def resolve_candidate(cand: CandidateCluster, points: np.ndarray, method: str,
                      priors: Sequence[TrackPrior] = (), min_xy_extent: float = 1.10,
                      max_parts: int = 4, peak_cell: float = 0.20,
                      peak_min_sep: float = 0.90, watershed_cell: float = 0.15,
                      watershed_min_sep: float = 0.75) -> List[ResolvedDetection]:
    P = points[cand.point_indices]
    ext = float(max(cand.extent_xyz[0], cand.extent_xyz[1]))
    if method == "none":
        return _one(cand, points)
    if method == "peak":
        groups = _peak_groups(P, cell=peak_cell, min_sep=peak_min_sep, max_parts=max_parts) if ext >= min_xy_extent and cand.n_points >= 10 else [np.arange(len(P))]
        return _resolved(cand, groups, "peak", points)
    raise ValueError(f"unsupported frozen resolver: {method}")
