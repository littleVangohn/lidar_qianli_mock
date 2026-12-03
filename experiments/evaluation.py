"""V3.6.1 offline evaluation: common 200 ms grid and native W/S metrics.

All matching is one-to-one, 3D, 0.5 m gate.  The common grid is pre-registered
at 200 ms after the causal pre-roll; each candidate contributes its latest
completed output at or before the grid time (never a future output), with the
output age recorded.  IDSW is counted across gaps.  The first two matched
frames per GT are warm-up and never produce a switch.

The evaluator reads GT sidecars only here; the online pipeline never does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import (
    MATCH_GATE_M, COMMON_W_MS, gt_positions, eval_frames,
    observable_counts, latest_output, match_one_to_one, _track_xyz_at,
)


def common_grid(meta: Dict[str, object]) -> np.ndarray:
    start = int(meta.get("score_start_ns", 500_000_000))
    dur = int(meta.get("duration_ns", int(float(meta.get("duration_s", 20.0)) * 1e9)))
    step = COMMON_W_MS * 1_000_000
    return np.arange(start + step, start + dur + step, step, dtype=np.int64)


def native_grid(end_ns: int, S_ms: int, start_ns: int = 0) -> np.ndarray:
    step = int(S_ms) * 1_000_000
    first = ((int(start_ns) + step - 1) // step) * step
    return np.arange(max(step, first), int(end_ns) + 1, step, dtype=np.int64)


def eval_sequence(meta: Dict[str, object], stream: Dict[str, np.ndarray],
                  rays_gt: Dict[str, np.ndarray], traj: Optional[Dict[str, np.ndarray]],
                  frames: Sequence[Dict[str, object]], W_ms: int, S_ms: int,
                  native: bool = True, obs_table: Optional[np.ndarray] = None,
                  bin_ns: int = 25_000_000) -> Dict[str, object]:
    ts = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    valid = np.asarray(stream["valid_mask"], dtype=bool)
    inst = np.asarray(rays_gt["instance_id"], dtype=np.int16)
    common = eval_frames(meta, traj, ts, valid, inst, frames,
                         common_grid(meta), COMMON_W_MS, native=False,
                         obs_table=obs_table, bin_ns=bin_ns)
    out = {"common": common}
    if native:
        start = int(meta.get("score_start_ns", 0))
        dur = int(meta.get("duration_ns", int(float(meta.get("duration_s", 20.0)) * 1e9)))
        ng = native_grid(start + dur, S_ms, start)
        out["native"] = eval_frames(meta, traj, ts, valid, inst, frames, ng,
                                    W_ms, native=True, S_ms=S_ms,
                                    obs_table=obs_table, bin_ns=bin_ns)
    return out


def eval_static(scene: Dict[str, object], stream: Dict[str, np.ndarray],
                rays_gt: Dict[str, np.ndarray],
                frames: Sequence[Dict[str, object]],
                obs_table: Optional[np.ndarray] = None,
                bin_ns: int = 25_000_000) -> Dict[str, object]:
    ts = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    valid = np.asarray(stream["valid_mask"], dtype=bool)
    inst = np.asarray(rays_gt["instance_id"], dtype=np.int16)
    t_ref = scene.get("score_time_ns")
    if t_ref is None:
        t_ref = int(ts.max())
    t_ref = int(t_ref)
    n_gt = int(scene["n_scene_gt"])
    if obs_table is not None:
        k1 = int(t_ref // bin_ns)
        k0 = max(0, int((t_ref - COMMON_W_MS * 1_000_000) // bin_ns))
        cnt = obs_table[k0:k1].sum(axis=0).astype(np.int64)
    else:
        cnt = observable_counts(ts, valid, inst, t_ref, COMMON_W_MS, n_gt)
    obs = cnt >= 5
    G = np.asarray([r["chassis_ref_world"] for r in scene["robots"]], dtype=float).reshape(-1, 3)
    f = latest_output(frames, t_ref)
    dets = list(f.get("detections", [])) if f else []
    tracks = list(f.get("tracks", [])) if f else []
    P = np.asarray([d["xyz"] for d in dets], dtype=float).reshape(-1, 3)
    pairs = match_one_to_one(P, G)
    matched = {j for _, j, _ in pairs}
    obs_ids = set(np.flatnonzero(obs).tolist())
    tp = len(pairs)
    fp = len(P) - tp
    fn = len(obs_ids - matched)
    err = [d for _, _, d in pairs]
    err_xy = [float(np.linalg.norm(np.asarray(P[i])[:2] - np.asarray(G[j])[:2]))
              for i, j, _ in pairs]
    n_obs = int(obs.sum())
    cov = len(obs_ids & matched) / n_obs if n_obs else float("nan")
    age = (t_ref - int(f["timestamp_ns"])) / 1e6 if f else float("nan")
    return {
        "scenario_id": scene.get("scenario_id"),
        "n_scene_gt": n_gt,
        "n_observable_gt": n_obs,
        "n_detected": int(len(P)),
        "n_tracks": len(tracks),
        "exact_scene": int(len(P) == n_gt),
        "exact_observable": int(len(P) == n_obs),
        "tp": tp, "fp": fp, "fn_obs": fn,
        "precision": tp / max(1, tp + fp),
        "recall_obs": tp / max(1, tp + fn),
        "coverage_obs": cov,
        "xyz_p95": float(np.percentile(err, 95)) if err else float("nan"),
        "xy_p95": float(np.percentile(err_xy, 95)) if err_xy else float("nan"),
        "output_age_ms": age,
        "processing_ms": float(f.get("processing_ms", float("nan"))) if f else float("nan"),
        "b0_ms": float(f.get("b0_ms", 0.0)) if f else 0.0,
        "score_time_ns": t_ref,
        "matched_obs": int(len(obs_ids & matched)),
        "_xyz_err": [float(x) for x in err],
        "_xy_err": [float(x) for x in err_xy],
    }
