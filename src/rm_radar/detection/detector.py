"""M2 orchestration: Euclidean candidates, peak split, median localization."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import CandidateCluster, ResolvedDetection, SpatialObservation, TrackPrior
from . import peak_split as dense_resolver, euclidean as proposals, localization as geometry
def resolve(candidates: Sequence[CandidateCluster], points: np.ndarray,
            method: str, cfg: Dict[str, object], priors: Sequence[TrackPrior] = ()
            ) -> List[ResolvedDetection]:
    out: List[ResolvedDetection] = []
    m2 = cfg["m2"]
    for c in candidates:
        if method == "none":
            parts = dense_resolver._resolved(c, [np.arange(c.n_points)], "none", points)
        elif method == "peak":
            parts = dense_resolver.resolve_candidate(
                c, points, "peak", priors,
                min_xy_extent=float(m2.get("size_trigger_xy_m", 1.10)),
                max_parts=int(m2.get("max_parts", 4)),
                peak_cell=float(m2.get("peak_cell_m", 0.20)),
                peak_min_sep=float(m2.get("peak_min_sep_m", 0.70)))
        else:
            raise ValueError(f"unknown resolver {method}")
        out.extend(parts)
    for i, d in enumerate(out):
        d.detection_id = i
    return out
def run_m2(window: Dict[str, object], cfg: Dict[str, object],
           priors: Sequence[TrackPrior] = ()) -> Tuple[List[ResolvedDetection], List[SpatialObservation], Dict[str, object]]:
    P = np.asarray(window["points"], dtype=float)
    m2 = cfg["m2"]
    cands = proposals.euclidean_candidates(
        P, float(m2["eps_m"]), int(m2["min_points"]))
    dets = resolve(cands, P, str(m2["resolver"]), cfg, priors)
    obs: List[SpatialObservation] = []
    for d in dets:
        o = geometry.localize(d, P, str(m2.get("center", "median")),
                              int(window["t_meas_ns"]))
        o.source_indices = np.asarray(window["source_index"])[d.point_indices]
        o.reference_time_ns = int(window["t_meas_ns"])
        obs.append(o)
    diagnostics = {
        "n_clusters": len(cands),
        "n_resolved": len(dets),
        "n_split": int(sum(1 for d in dets if d.split_source in ("peak", "peak_cond"))),
        "n_ambiguous": int(sum(1 for d in dets if d.quality == "ambiguous")),
        "n_foreground": int(len(P)),
    }
    return dets, obs, diagnostics
