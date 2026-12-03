"""Frozen tracking internals; state lives only in TimeAwareTracker."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ..contracts import OnlineCount, SpatialObservation, TrackPrior, TrackState
from .state import _T
_I3 = np.eye(3, dtype=np.float64)
class KalmanModel:
    @staticmethod
    def _F(dt: float) -> np.ndarray:
        F = np.eye(6)
        F[:3, 3:6] = _I3 * dt
        return F
    def _Q(self, dt: float) -> np.ndarray:
        dt = max(float(dt), 0.0)
        q = self.q
        Q = np.zeros((6, 6), dtype=float)
        Q[:3, :3] = _I3 * (q * dt ** 3 / 3.0)
        Q[:3, 3:6] = _I3 * (q * dt ** 2 / 2.0)
        Q[3:6, :3] = _I3 * (q * dt ** 2 / 2.0)
        Q[3:6, 3:6] = _I3 * (q * dt)
        return Q
    def _predict(self, t: _T, dt: float) -> None:
        if dt <= 0:
            return
        F = self._F(dt)
        t.x = F @ t.x
        t.P = F @ t.P @ F.T + self._Q(dt)
    def _R(self, obs: SpatialObservation) -> np.ndarray:
        R = _I3 * self.r ** 2
        if self.qcmm:
            C = np.asarray(obs.covariance_3x3, dtype=float).reshape(3, 3)
            C = 0.5 * (C + C.T)
            R = R + self.obs_cov_scale * C + _I3 * 1e-4
        return R
    def _innovation(self, t: _T, z: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        S = t.P[:3, :3] + R
        nu = z - t.x[:3]
        d2 = float(nu @ np.linalg.solve(S, nu))
        return nu, S, d2
    def _update(self, t: _T, obs: SpatialObservation, R_scale: float = 1.0) -> None:
        z = np.asarray(obs.xyz_world, dtype=float)
        R = self._R(obs) * R_scale
        S = t.P[:3, :3] + R
        K = t.P[:, :3] @ np.linalg.inv(S)
        nu = z - t.x[:3]
        t.x = t.x + K @ nu
        I_KH = np.eye(6)
        I_KH[:, :3] = I_KH[:, :3] - K
        t.P = I_KH @ t.P
        t.P = 0.5 * (t.P + t.P.T)
