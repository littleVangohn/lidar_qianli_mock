"""Frozen tracking internals; state lives only in TimeAwareTracker."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import OnlineCount, SpatialObservation, TrackPrior, TrackState
from .state import _T
_I3 = np.eye(3, dtype=np.float64)
from scipy.optimize import linear_sum_assignment

class Association:
    def _cost(self, t: _T, obs: SpatialObservation, R_scale: float = 1.0) -> Optional[float]:
        R = self._R(obs) * R_scale
        nu, S, d2 = self._innovation(t, np.asarray(obs.xyz_world, dtype=float), R)
        if d2 > self.chi2:
            return None
        if self.association == "maha":
            return d2
        sign, logdet = np.linalg.slogdet(S)
        if sign <= 0:
            return None
        return d2 + float(logdet)
    def _overlap_scale(self, t: _T, obs: SpatialObservation) -> Tuple[float, bool]:
        if not self.overlap_enabled or obs.source_indices is None or t.last_sources is None:
            return 1.0, True
        a = np.asarray(obs.source_indices, dtype=np.int64)
        b = np.asarray(t.last_sources, dtype=np.int64)
        if len(a) == 0:
            return 1.0, False
        overlap = np.intersect1d(a, b, assume_unique=False).size / float(len(a))
        new_ratio = max(0.0, 1.0 - overlap)
        scale = min(self.max_r_inflation, 1.0 / max(new_ratio, 1.0 / self.max_r_inflation))
        return scale, new_ratio >= self.min_new_ratio
