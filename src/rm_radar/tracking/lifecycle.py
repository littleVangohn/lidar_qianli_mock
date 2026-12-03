"""Frozen tracking internals; state lives only in TimeAwareTracker."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import OnlineCount, SpatialObservation, TrackPrior, TrackState
from .state import _T
_I3 = np.eye(3, dtype=np.float64)
class Lifecycle:
    def _new(self, obs: SpatialObservation, t_meas_ns: int) -> _T:
        x = np.zeros(6)
        x[:3] = np.asarray(obs.xyz_world, dtype=float)
        P = np.zeros((6, 6))
        P[:3, :3] = _I3 * max(self.r ** 2, 1e-4)
        P[3:6, 3:6] = _I3 * 0.5 ** 2
        tid = self._next
        self._next += 1
        return _T(tid, x, P, first_seen_meas_ns=t_meas_ns,
                  last_update_meas_ns=t_meas_ns, last_observed_meas_ns=t_meas_ns,
                  last_xyz=x[:3].copy(), last_sources=obs.source_indices)
    def _advance_lifecycle(self, observations, assigned_t, assigned_o, t_meas_ns):
        for i, t in enumerate(self.tracks):
            if i in assigned_t:
                continue
            t.misses += 1
            silent = t_meas_ns - t.last_observed_meas_ns
            if t.status == "tentative" and silent >= self.max_miss_ns:
                t.status = "lost"
            elif t.status == "confirmed" and silent >= self.max_miss_ns:
                t.status = "occluded"
            elif t.status == "occluded" and silent >= self.lost_ns:
                t.status = "lost"

        for j, o in enumerate(observations):
            if j in assigned_o:
                continue
            reacquired = False
            if self.reacquire:
                best, best_d = None, self.reacquire_gate
                for t in self.tracks:
                    if t.status == "lost":
                        continue
                    if self.reacquire_any:
                        if t.misses <= 0:
                            continue
                    elif t.status != "occluded":
                        continue
                    d = float(np.linalg.norm(np.asarray(o.xyz_world) - t.x[:3]))
                    if d < best_d:
                        best, best_d = t, d
                if best is not None:
                    self._update(best, o)
                    best.hits += 1
                    best.misses = 0
                    best.status = "confirmed"
                    best.last_observed_meas_ns = t_meas_ns
                    best.last_xyz = np.asarray(o.xyz_world, dtype=float).copy()
                    best.observed = True
                    best.last_sources = o.source_indices
                    reacquired = True
            if reacquired:
                continue
            z = np.asarray(o.xyz_world, dtype=float)
            if self.suppress_birth_duplicates and any(
                    np.linalg.norm(z - t.x[:3]) < self.dup_gate for t in self.tracks):
                continue
            self.tracks.append(self._new(o, t_meas_ns))

    def _merge(self) -> None:
        keep: List[_T] = []
        for t in sorted(self.tracks, key=lambda x: x.track_id):
            dup = None
            for k in keep:
                if np.linalg.norm(t.x[:3] - k.x[:3]) < self.dup_gate:
                    if np.linalg.norm(t.x[3:6] - k.x[3:6]) < 0.75:
                        dup = k
                        break
            if dup is None:
                keep.append(t)
            else:
                dup.hits = max(dup.hits, t.hits)
                dup.last_observed_meas_ns = max(dup.last_observed_meas_ns, t.last_observed_meas_ns)
                if dup.status == "tentative" and t.status == "confirmed":
                    dup.status = "confirmed"
        self.tracks = keep
