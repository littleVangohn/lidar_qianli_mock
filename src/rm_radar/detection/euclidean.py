"""Deterministic cKDTree adjacency and connected components."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from ..contracts import CandidateCluster
def euclidean_cluster_labels(points_world: np.ndarray, eps: float = 0.5,
                             min_points: int = 3) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Union-find labels for attribution; -1 = noise or below min_points.

    Cluster order matches euclidean_detections (increasing root id).
    """
    P = np.asarray(points_world, dtype=float)
    if len(P) == 0:
        return np.full(0, -1, dtype=np.int64), []
    n = len(P)
    tree = cKDTree(P)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(n, n),
        )
        _, comp = connected_components(graph, directed=False)
    else:
        comp = np.arange(n)
    labels = np.full(n, -1, dtype=np.int64)
    groups: List[np.ndarray] = []
    order = np.argsort(comp, kind="stable")
    sorted_comp = comp[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_comp)) + 1, n]
    raw = [order[starts[k]:starts[k + 1]] for k in range(len(starts) - 1)]
    raw = [idx for idx in raw if len(idx) >= min_points]
    raw.sort(key=lambda idx: int(idx[0]))
    for idx in raw:
        labels[idx] = len(groups)
        groups.append(idx)
    return labels, groups
def _make(points: np.ndarray, idx: np.ndarray, cid: int, method: str) -> CandidateCluster:
    P = points[idx]
    return CandidateCluster(
        candidate_id=cid,
        point_indices=idx,
        centroid_raw=np.median(P, axis=0),
        n_points=len(idx),
        extent_xyz=P.max(axis=0) - P.min(axis=0),
        quality_flags=(method,) if len(idx) >= 5 else (method, "sparse"),
    )

def euclidean_candidates(points: np.ndarray, eps: float = 0.5, min_points: int = 5) -> List[CandidateCluster]:
    labels, groups = euclidean_cluster_labels(points, eps, min_points)
    out = []
    for cid, idx in enumerate(groups):
        out.append(_make(points, idx, cid, "euclidean"))
    return out
