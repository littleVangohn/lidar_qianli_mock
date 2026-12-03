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

MATCH_GATE_M = 0.5
COMMON_W_MS = 200


def match_one_to_one(pred_xyz: np.ndarray, gt_xyz: np.ndarray,
                     gate: float = MATCH_GATE_M) -> List[Tuple[int, int, float]]:
    """Hungarian assignment; returns (pred_index, gt_index, distance)."""
    P = np.asarray(pred_xyz, dtype=float).reshape(-1, 3)
    G = np.asarray(gt_xyz, dtype=float).reshape(-1, 3)
    if len(P) == 0 or len(G) == 0:
        return []
    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)
    C = np.where(D <= gate, D, 1e6)
    rr, cc = linear_sum_assignment(C)
    return [(int(i), int(j), float(D[i, j])) for i, j in zip(rr, cc) if D[i, j] <= gate]

def gt_positions(meta: Dict[str, object], traj: Optional[Dict[str, np.ndarray]],
                 t_ns: int) -> np.ndarray:
    if meta.get("scene_type") == "static" or traj is None:
        return np.asarray([r["chassis_ref_world"] for r in meta["robots"]], dtype=float)
    ts = np.asarray(traj["pose_ts_ns"], dtype=np.int64)
    S = np.asarray(traj["site_pos"], dtype=float)  # (steps, n, 3)
    t = float(np.clip(t_ns, ts[0], ts[-1]))
    idx = int(np.searchsorted(ts, t, side="right") - 1)
    idx = int(np.clip(idx, 0, len(ts) - 2))
    denom = float(ts[idx + 1] - ts[idx])
    w = 0.0 if denom <= 0 else float((t - ts[idx]) / denom)
    w = min(1.0, max(0.0, w))
    return (1.0 - w) * S[idx] + w * S[idx + 1]

def observable_counts(ts: np.ndarray, valid: np.ndarray, inst: np.ndarray,
                      t_ns: int, W_ms: int, n_gt: int) -> np.ndarray:
    lo = int(t_ns) - int(W_ms) * 1_000_000
    i0 = int(np.searchsorted(ts, lo, side="right"))
    i1 = int(np.searchsorted(ts, int(t_ns), side="right"))
    if i1 <= i0:
        return np.zeros(n_gt, dtype=np.int64)
    ids = inst[i0:i1]
    good = valid[i0:i1] & (ids >= 0) & (ids < n_gt)
    return np.bincount(ids[good].astype(np.int64), minlength=n_gt)

def latest_output(frames: Sequence[Dict[str, object]], t_ns: int) -> Optional[Dict[str, object]]:
    best = None
    for f in frames:
        if int(f["timestamp_ns"]) <= int(t_ns):
            if best is None or int(f["timestamp_ns"]) > int(best["timestamp_ns"]):
                best = f
        else:
            break
    return best

def _track_xyz_at(track: Dict[str, object], t_ns: int, t_out_ns: int) -> np.ndarray:
    xyz = np.asarray(track["xyz"], dtype=float)
    v = np.asarray(track.get("velocity", [0.0, 0.0, 0.0]), dtype=float)
    age = max(0.0, (int(t_ns) - int(t_out_ns)) / 1e9)
    # tracks are stored at their output time; propagate causally to the grid.
    return xyz + v * age

@dataclass
class Running:
    per_gt_last_id: Dict[int, int] = field(default_factory=dict)
    per_gt_matched: Dict[int, int] = field(default_factory=dict)
    per_gt_obs_after_warmup: Dict[int, int] = field(default_factory=dict)
    per_gt_hit_after_warmup: Dict[int, int] = field(default_factory=dict)
    idsw: int = 0
    idtp: int = 0
    idfp: int = 0
    idfn: int = 0
    identity_pairs: Dict[Tuple[int, int], int] = field(default_factory=dict)
    identity_predictions: int = 0
    det_tp: int = 0
    det_tp_obs: int = 0
    det_fp: int = 0
    det_fn_obs: int = 0
    ghost_track_frames: int = 0
    confirmed_track_frames: int = 0
    n_det: int = 0
    n_obs: int = 0
    n_scene_gt: int = 0
    det_err: List[float] = field(default_factory=list)
    track_err: List[float] = field(default_factory=list)
    track_err_xy: List[float] = field(default_factory=list)
    ages_ms: List[float] = field(default_factory=list)
    det_ages_ms: List[float] = field(default_factory=list)
    frames: int = 0
    exact_scene: int = 0
    exact_obs: int = 0
    exposure_s: float = 0.0

def eval_frames(meta: Dict[str, object], traj, ts, valid, inst,
                frames: Sequence[Dict[str, object]], grid_ns: Sequence[int],
                W_obs_ms: int, native: bool = False, S_ms: int = 200,
                obs_table: Optional[np.ndarray] = None,
                bin_ns: int = 25_000_000) -> Dict[str, object]:
    n_gt = int(meta["n_scene_gt"])
    st = Running()
    obs_by_frame: Dict[int, np.ndarray] = {}
    f_times = np.asarray([int(fr["timestamp_ns"]) for fr in frames], dtype=np.int64)
    for k, t in enumerate(grid_ns):
        t = int(t)
        if obs_table is not None:
            k1 = int(t // bin_ns)
            k0 = max(0, int((t - W_obs_ms * 1_000_000) // bin_ns))
            cnt = obs_table[k0:k1].sum(axis=0).astype(np.int64)
        else:
            cnt = observable_counts(ts, valid, inst, t, W_obs_ms, n_gt)
        obs_by_frame[k] = cnt
        obs_mask = cnt >= 5
        st.n_obs += int(obs_mask.sum())
        st.n_scene_gt += n_gt
        st.frames += 1
        fi = int(np.searchsorted(f_times, t, side="right")) - 1
        f = frames[fi] if fi >= 0 else None
        if f is None:
            latest_t = None
            dets = []
            tracks = []
        else:
            latest_t = int(f["timestamp_ns"])
            dets = list(f.get("detections", []))
            tracks = list(f.get("tracks", []))
            st.ages_ms.append((t - latest_t) / 1e6)
        det_xyz = np.asarray([d["xyz"] for d in dets], dtype=float).reshape(-1, 3)
        st.n_det += len(det_xyz)
        # detection measurement time: output records its own reference.
        if dets:
            t_meas = int(dets[0].get("reference_time_ns", latest_t if latest_t is not None else t))
            st.det_ages_ms.append((t - t_meas) / 1e6)
        else:
            t_meas = t
        G_meas = gt_positions(meta, traj, t_meas)
        d_pairs = match_one_to_one(det_xyz, G_meas)
        det_matched_gt = {j for _, j, _ in d_pairs}
        st.det_tp += len(d_pairs)
        st.det_fp += len(det_xyz) - len(d_pairs)
        st.det_err.extend([d for _, _, d in d_pairs])
        # Recall: observable GT at common t that has a matched detection.
        obs_ids = set(np.flatnonzero(obs_mask).tolist())
        st.det_fn_obs += len(obs_ids - det_matched_gt)
        st.det_tp_obs += len(obs_ids & det_matched_gt)
        # Tracking at the grid time: confirmed tracks only, propagated causally.
        conf = [tr for tr in tracks if tr.get("status") == "confirmed"]
        G_grid = gt_positions(meta, traj, t)
        tr_xyz = np.asarray([_track_xyz_at(tr, t, latest_t if latest_t is not None else t)
                             for tr in conf], dtype=float).reshape(-1, 3)
        t_pairs = match_one_to_one(tr_xyz, G_grid)
        tr_matched_gt = {j for _, j, _ in t_pairs}
        st.confirmed_track_frames += len(tr_xyz)
        st.ghost_track_frames += len(tr_xyz) - len(t_pairs)
        st.track_err.extend([d for _, j, d in t_pairs if j in obs_ids])
        st.track_err_xy.extend([
            float(np.linalg.norm(np.asarray(tr_xyz[i])[:2] - np.asarray(G_grid[j])[:2]))
            for i, j, _ in t_pairs if j in obs_ids])
        # identity metrics
        obs_matches = [(i, j) for i, j, _ in t_pairs if j in obs_ids]
        # Tracks matched only to a non-observable GT are neutral for the
        # viewable identity metric; unmatched tracks remain false positives.
        st.identity_predictions += len(tr_xyz) - (len(t_pairs) - len(obs_matches))
        for i, j in obs_matches:
            key = (int(conf[i]["track_id"]), int(j))
            st.identity_pairs[key] = st.identity_pairs.get(key, 0) + 1
        obs_match_by_gt = {j: i for i, j in obs_matches}
        for g in obs_ids:
            seen_obs = st.per_gt_obs_after_warmup.get(g, 0)
            if seen_obs >= 2 and g in obs_match_by_gt:
                st.per_gt_hit_after_warmup[g] = st.per_gt_hit_after_warmup.get(g, 0) + 1
            st.per_gt_obs_after_warmup[g] = seen_obs + 1
        for i, j in obs_matches:
            tid = int(conf[i]["track_id"])
            # IDSW warm-up: first two matched frames per GT.
            n_match = st.per_gt_matched.get(j, 0)
            if n_match >= 2 and st.per_gt_last_id.get(j) != tid:
                st.idsw += 1
            st.per_gt_last_id[j] = tid
            st.per_gt_matched[j] = n_match + 1
        if native:
            st.exposure_s += (int(S_ms) / 1000.0) * float(obs_mask.sum())
        else:
            st.exposure_s += (COMMON_W_MS / 1000.0) * float(obs_mask.sum())
        st.exact_scene += int(len(det_xyz) == n_gt)
        st.exact_obs += int(len(det_xyz) == int(obs_mask.sum()))

    # warm-up subtraction for exposure, per GT: first two observable frames.
    exposure_s = float(st.exposure_s)
    per_gt_frames = {}
    for k, t in enumerate(grid_ns):
        cnt = obs_by_frame[k]
        for g in np.flatnonzero(cnt >= 5):
            per_gt_frames[int(g)] = per_gt_frames.get(int(g), 0) + 1
    warm_s = sum(min(2, c) for c in per_gt_frames.values()) * (S_ms if native else COMMON_W_MS) / 1000.0
    exposure_s = max(0.0, exposure_s - warm_s)

    def p95(v):
        return float(np.percentile(v, 95)) if v else float("nan")

    n_tr = sum(max(0, c - 2) for c in st.per_gt_obs_after_warmup.values())
    n_hit = sum(st.per_gt_hit_after_warmup.values())
    # IDF1 requires one global identity assignment per sequence, not a sum of
    # independent frame matches (which would hide identity switches).
    tids = sorted({k[0] for k in st.identity_pairs})
    gids = sorted({k[1] for k in st.identity_pairs})
    if tids and gids:
        counts = np.zeros((len(tids), len(gids)), dtype=np.int64)
        for (tid, gid), count in st.identity_pairs.items():
            counts[tids.index(tid), gids.index(gid)] = count
        ri, ci = linear_sum_assignment(-counts)
        st.idtp = int(counts[ri, ci].sum())
    st.idfp = st.identity_predictions - st.idtp
    st.idfn = st.n_obs - st.idtp
    idf1 = 2 * st.idtp / max(1, 2 * st.idtp + st.idfp + st.idfn)
    prec = st.det_tp / max(1, st.det_tp + st.det_fp)
    rec = st.det_tp_obs / max(1, st.det_tp_obs + st.det_fn_obs)
    return {
        "protocol": "native" if native else "common",
        "frames": st.frames,
        "n_scene_gt_total": st.n_scene_gt,
        "n_observable_gt_frames": st.n_obs,
        "n_detected_total": st.n_det,
        "idsw": int(st.idsw),
        "exposure_track_min": exposure_s / 60.0,
        "idsw_per_100_track_min": (100.0 * st.idsw / (exposure_s / 60.0)) if exposure_s > 0 else float("nan"),
        "idf1": float(idf1),
        "track_recall": float(n_hit / n_tr) if n_tr else float("nan"),
        "ghost": float(st.ghost_track_frames / max(1, st.confirmed_track_frames)),
        "det_precision": float(prec),
        "det_recall_obs": float(rec),
        "exact_count_scene": float(st.exact_scene / max(1, st.frames)),
        "exact_count_observable": float(st.exact_obs / max(1, st.frames)),
        "xyz_p95": p95(st.track_err),
        "xy_p95": p95(st.track_err_xy),
        "det_xyz_p95": p95(st.det_err),
        "output_age_ms_p50": float(np.median(st.ages_ms)) if st.ages_ms else float("nan"),
        "output_age_ms_p95": p95(st.ages_ms),
        "det_meas_age_ms_p95": p95(st.det_ages_ms),
        # raw counts for pooled cross-sequence aggregation
        "idtp": int(st.idtp), "idfp": int(st.idfp), "idfn": int(st.idfn),
        "det_tp": int(st.det_tp), "det_tp_obs": int(st.det_tp_obs),
        "det_fp": int(st.det_fp), "det_fn_obs": int(st.det_fn_obs),
        "ghost_frames": int(st.ghost_track_frames),
        "confirmed_track_frames": int(st.confirmed_track_frames),
        "track_hits_warm": int(n_hit), "track_obs_warm": int(n_tr),
        "_xyz_err": [float(x) for x in st.track_err],
        "_xy_err": [float(x) for x in st.track_err_xy],
        "_det_err": [float(x) for x in st.det_err],
        "_age_ms": [float(x) for x in st.ages_ms],
    }
