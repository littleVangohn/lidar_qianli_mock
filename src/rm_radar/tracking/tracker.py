"""Frozen tracking internals; state lives only in TimeAwareTracker."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import OnlineCount, SpatialObservation, TrackPrior, TrackState
from .state import _T
_I3 = np.eye(3, dtype=np.float64)
from scipy.optimize import linear_sum_assignment
from .kalman import KalmanModel
from .association import Association
from .lifecycle import Lifecycle

class TimeAwareTracker(KalmanModel, Association, Lifecycle):
    """One time-aware tracker; shared state, deterministic IDs and lifecycle order."""
    def __init__(self, cfg: Dict[str, object]) -> None:
        m3 = cfg["m3"]
        self.association = str(m3.get("association", "nll"))
        self.q = float(m3["process_noise"])
        self.r = float(m3["measurement_noise"])
        self.chi2 = float(m3.get("gate_chi2_xyz", 7.815))
        self.confirm_hits = int(m3.get("confirm_hits", 2))
        self.confirm_time_ns = int(round(float(m3.get("confirm_min_time_s", 0.2)) * 1e9))
        self.max_miss_ns = int(round(float(m3.get("max_miss_time_s", 1.2)) * 1e9))
        self.lost_ns = int(round(float(m3.get("lost_time_s", 5.0)) * 1e9))
        self.reacquire = bool(m3.get("reacquire", True))
        self.reacquire_any = bool(m3.get("reacquire_any_missed", False))
        self.reacquire_gate = float(m3.get("reacquire_gate_m", 4.0))
        self.dup_gate = float(m3.get("duplicate_gate_m", 0.40))
        self.merge_duplicates = bool(m3.get("merge_duplicates", False))
        self.qcmm = bool(m3.get("qcmm", True)) and bool(m3.get("use_obs_covariance", True))
        self.obs_cov_scale = float(m3.get("obs_cov_scale", 1.0))
        ov = m3.get("overlap_update", {})
        self.overlap_enabled = bool(ov.get("enabled", False))
        self.min_new_ratio = float(ov.get("min_new_point_ratio", 0.10))
        self.max_r_inflation = float(ov.get("max_r_inflation", 4.0))
        self.suppress_birth_duplicates = bool(m3.get("suppress_birth_duplicates", True))
        self.tracks: List[_T] = []
        self._next = 1
        self._last_out_ns: Optional[int] = None
    def update(self, observations: Sequence[SpatialObservation], t_meas_ns: int,
               t_out_ns: int) -> List[TrackState]:
        t_meas_ns = int(t_meas_ns)
        t_out_ns = int(t_out_ns)
        for t in self.tracks:
            dt = (t_meas_ns - t.last_update_meas_ns) / 1e9
            self._predict(t, dt)
            t.last_update_meas_ns = t_meas_ns
            t.age += 1
            t.observed = False
            t.support_ok = True

        assigned_t, assigned_o = set(), set()
        if observations and self.tracks:
            C = np.full((len(self.tracks), len(observations)), 1e9)
            scales = np.ones((len(self.tracks), len(observations)))
            for i, t in enumerate(self.tracks):
                for j, o in enumerate(observations):
                    sc, support = self._overlap_scale(t, o)
                    c = self._cost(t, o, sc)
                    if c is not None:
                        C[i, j] = c
                        scales[i, j] = sc
            if not np.any(C < 1e8):
                rr, cc = (), ()
            else:
                rr, cc = linear_sum_assignment(C)
            for i, j in zip(rr, cc):
                if C[i, j] >= 1e8:
                    continue
                t = self.tracks[i]
                self._update(t, observations[j], scales[i, j])
                sc, support = self._overlap_scale(t, observations[j])
                t.support_ok = support
                t.hits += 1 if support else 0
                t.misses = 0
                t.last_observed_meas_ns = t_meas_ns
                t.last_xyz = np.asarray(observations[j].xyz_world, dtype=float).copy()
                t.observed = True
                t.last_sources = observations[j].source_indices
                if (t.status == "tentative" and t.hits >= self.confirm_hits
                        and t_meas_ns - t.first_seen_meas_ns >= self.confirm_time_ns - 1):
                    t.status = "confirmed"
                assigned_t.add(i)
                assigned_o.add(j)

        self._advance_lifecycle(observations, assigned_t, assigned_o, t_meas_ns)

        self.tracks = [t for t in self.tracks if t.status != "lost"]
        if self.merge_duplicates:
            self._merge()
        self._last_out_ns = t_out_ns
        return self.publish(t_out_ns)
    def publish(self, t_out_ns: int) -> List[TrackState]:
        out: List[TrackState] = []
        for t in self.tracks:
            if t.status == "lost":
                continue
            dt = (int(t_out_ns) - t.last_update_meas_ns) / 1e9
            x = self._F(dt) @ t.x
            P = self._F(dt) @ t.P @ self._F(dt).T + self._Q(dt)
            obs_age_ms = (int(t_out_ns) - t.last_observed_meas_ns) / 1e6
            out.append(TrackState(
                track_id=t.track_id, timestamp_ns=int(t_out_ns),
                xyz=x[:3].copy(), velocity=x[3:6].copy(), covariance=P[:3, :3].copy(),
                hits=t.hits, misses=t.misses, status=t.status,
                last_observed_ns=int(t.last_observed_meas_ns),
                confidence=1.0 if t.status == "confirmed" and t.observed else (
                    0.5 if t.status == "occluded" else 0.2),
                observed=bool(t.observed),
                measurement_time_ns=int(t.last_observed_meas_ns),
                output_age_ms=float(obs_age_ms),
            ))
        return out
    def priors(self) -> List[TrackPrior]:
        out = []
        for t in self.tracks:
            if t.status in ("confirmed", "occluded"):
                out.append(TrackPrior(
                    track_id=t.track_id, predicted_xyz=t.x[:3].copy(),
                    predicted_covariance=t.P[:3, :3].copy(), velocity=t.x[3:6].copy(),
                    timestamp_ns=t.last_update_meas_ns, status=t.status, age=t.age))
        return out
    def online_count(self, n_clusters: int, n_resolved: int) -> OnlineCount:
        conf = [t for t in self.tracks if t.status == "confirmed"]
        obs = sum(1 for t in conf if t.observed)
        pred = sum(1 for t in conf if not t.observed)
        return OnlineCount(n_clusters, n_resolved, obs, pred, obs + pred)
