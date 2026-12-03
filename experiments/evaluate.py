"""Paired W/S and module ablations on V3.6.1 continuous streams."""
from __future__ import annotations

import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from rm_radar import config as vconfig
from . import evaluation as evaluate
from rm_radar.windowing import assembler as windows
from rm_radar.pipeline import UnifiedPipeline, schedule_ns

def _nominal_end(stream) -> int:
    if "scan_end_ns" in stream:
        return int(np.asarray(stream["scan_end_ns"]))
    return int(np.asarray(stream["timestamp_ns"]).max())


def resolve_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def apply_override(cfg: Dict[str, object], dotted: str, value) -> None:
    node = cfg
    parts = dotted.split(".")
    for k in parts[:-1]:
        node = node[k]
    node[parts[-1]] = value


def make_cfg(base: Dict[str, object], W: int, S: int, overrides: Dict[str, object]) -> Dict[str, object]:
    cfg = copy.deepcopy(base)
    cfg["window"]["W_ms"] = int(W)
    cfg["window"]["S_ms"] = int(S)
    for k, v in overrides.items():
        apply_override(cfg, k, v)
    return cfg


def _summ(rows: Dict[str, object]) -> Dict[str, object]:
    out = {k: v for k, v in rows.items() if not k.startswith("_")}
    return out


_B0_CACHE = None


def _b0_pipeline(config=None):
    import yaml
    from rm_radar.preprocessing.background import Pipeline
    cfg = (config or vconfig.load_config())["b0"]
    b0 = Pipeline(cfg)
    # Warm the one-time Open3D/trimesh path outside the timed windows.
    rng = np.random.RandomState(0)
    n = 48000
    xyz = rng.uniform(-20, 20, size=(n, 3)).astype(np.float64)
    b0.process(xyz, xyz, np.ones(n, dtype=bool),
               np.linalg.norm(xyz, axis=1).astype(np.float64))
    return b0


def _get_b0():
    """One B0 per worker; the map is identical across scenes/sequences."""
    global _B0_CACHE
    if _B0_CACHE is None:
        _B0_CACHE = _b0_pipeline()
    return _B0_CACHE


def run_dynamic_job(job) -> List[Dict[str, object]]:
    meta = job["meta"]
    b0 = _b0_pipeline(job["candidates"][0][3]) if (job.get("serial_b0") or job.get("incremental_b0")) else None
    stream = windows.load_stream(resolve_path(job["stream"]))
    obs_table = None
    bin_ns = 25_000_000
    if meta.get("compact"):
        with np.load(resolve_path(job["stream"]), allow_pickle=False) as z:
            obs_table = np.asarray(z["obs_counts"])
            bin_ns = int(z["bin_ns"])
        rays = {"instance_id": np.zeros(0, dtype=np.int16)}
    else:
        rays = {k: np.asarray(v) for k, v in np.load(resolve_path(job["rays"]), allow_pickle=False).items()}
    traj = None
    if job.get("traj"):
        traj = {k: np.asarray(v) for k, v in np.load(resolve_path(job["traj"]), allow_pickle=False).items()}
    end_ns = _nominal_end(stream)
    rows = []
    for label, W, S, cfg in job["candidates"]:
        pipe = UnifiedPipeline(cfg, b0=b0, incremental_b0=bool(job.get("incremental_b0")))
        sched = schedule_ns(end_ns, S, W)
        frames, wall_times = [], []
        for t in sched:
            started = time.perf_counter()
            frames.append(pipe.step(stream, int(t), serial_b0=bool(job.get("serial_b0"))))
            wall_times.append((time.perf_counter() - started) * 1000.0)
        m = evaluate.eval_sequence(meta, stream, rays, traj, frames, W, S, native=True,
                                   obs_table=obs_table, bin_ns=bin_ns)
        for proto in ("common", "native"):
            for key in ("_xyz_err", "_xy_err", "_age_ms"):
                xs = m[proto].get(key, [])
                if len(xs) > 800:
                    step = max(1, len(xs) // 800)
                    m[proto][key] = xs[::step][:800]
            m[proto].pop("_det_err", None)
        lat = [float(f["processing_ms"]) for f in frames]
        if len(lat) > 2000:
            lat = lat[:: max(1, len(lat) // 2000)][:2000]
        b0_times = [float(f.get("b0_ms", 0.0)) for f in frames]
        serial = [a + b for a, b in zip(lat, b0_times)]
        fg = [int(f["n_foreground"]) for f in frames]
        det = [int(f["n_detected"]) for f in frames]
        dur_s = float(meta.get("duration_s", 0.0))
        rate = sum(1 for f in frames if int(f["timestamp_ns"]) >= int(meta.get("score_start_ns", 0))) / max(dur_s, 1e-9)
        rows.append({
            "sequence_id": meta.get("sequence_id"), "mode": meta.get("mode"),
            "n_scene_gt": meta.get("n_scene_gt"), "label": label, "W_ms": W, "S_ms": S,
            "common": m["common"], "native": m["native"],
            "latency": lat, "b0_ms": b0_times, "serial_total_ms": serial,
            "wall_total_ms": wall_times, "b0_mode": "incremental" if job.get("incremental_b0") else ("serial" if job.get("serial_b0") else "offline_mask"),
            "n_foreground": fg, "n_detected": det, "update_hz": rate,
        })
    return rows


def run_static_job(job) -> List[Dict[str, object]]:
    scene = job["meta"]
    b0 = _b0_pipeline(job["candidates"][0][3]) if (job.get("serial_b0") or job.get("incremental_b0")) else None
    stream = windows.load_stream(resolve_path(job["stream"]))
    obs_table = None
    bin_ns = 25_000_000
    if scene.get("compact"):
        with np.load(resolve_path(job["stream"]), allow_pickle=False) as z:
            obs_table = np.asarray(z["obs_counts"])
            bin_ns = int(z["bin_ns"])
        rays = {"instance_id": np.zeros(0, dtype=np.int16)}
    else:
        rays = {k: np.asarray(v) for k, v in np.load(resolve_path(job["rays"]), allow_pickle=False).items()}
    end_ns = _nominal_end(stream)
    rows = []
    for label, W, S, cfg in job["candidates"]:
        pipe = UnifiedPipeline(cfg, b0=b0, incremental_b0=bool(job.get("incremental_b0")))
        sched = schedule_ns(end_ns, S, W)
        frames = [pipe.step(stream, int(t), serial_b0=bool(job.get("serial_b0")))
                  for t in sched]
        m = evaluate.eval_static(scene, stream, rays, frames,
                                 obs_table=obs_table, bin_ns=bin_ns)
        lat = [float(f["processing_ms"]) for f in frames]
        b0ms = [float(f.get("b0_ms", 0.0)) for f in frames]
        rows.append({"scenario_id": scene.get("scenario_id"), "label": label,
                     "b0_ms": b0ms, "serial_total_ms": [a + b for a, b in zip(lat, b0ms)],
                     "W_ms": W, "S_ms": S, "n_scene_gt": scene.get("n_scene_gt"),
                     "metrics": m, "latency": lat,
                     "update_hz": len(frames) / max(1e-9, end_ns / 1e9)})
    return rows


def pctl(v: Sequence[float], q: float) -> float:
    return float(np.percentile(v, q)) if len(v) else float("nan")


def aggregate_dynamic(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    out = []
    for lab in labels:
        rr = [r for r in rows if r["label"] == lab]
        c = [r["common"] for r in rr]
        n = [r["native"] for r in rr]
        idsw = sum(int(x["idsw"]) for x in c)
        exp = sum(float(x["exposure_track_min"]) for x in c)
        idtp = sum(int(x["idtp"]) for x in c)
        idfp = sum(int(x["idfp"]) for x in c)
        idfn = sum(int(x["idfn"]) for x in c)
        ertp = sum(int(x["det_tp"]) for x in c)
        erfp = sum(int(x["det_fp"]) for x in c)
        ertpo = sum(int(x["det_tp_obs"]) for x in c)
        erfn = sum(int(x["det_fn_obs"]) for x in c)
        ghosts = sum(int(x["ghost_frames"]) for x in c)
        conff = sum(int(x["confirmed_track_frames"]) for x in c)
        hits = sum(int(x["track_hits_warm"]) for x in c)
        obsw = sum(int(x["track_obs_warm"]) for x in c)
        err = [v for x in c for v in x.get("_xyz_err", [])]
        errxy = [v for x in c for v in x.get("_xy_err", [])]
        age = [v for x in c for v in x.get("_age_ms", [])]
        frames = sum(int(x["frames"]) for x in c)
        exact_scene = sum(float(x["exact_count_scene"]) * int(x["frames"]) for x in c) / max(1, frames)
        exact_obs = sum(float(x["exact_count_observable"]) * int(x["frames"]) for x in c) / max(1, frames)
        lat = [v for r in rr for v in r["latency"]]
        ndet = sum(float(x["n_detected_total"]) for x in c)
        nobs = sum(int(x["n_observable_gt_frames"]) for x in c)
        # native
        nidsw = sum(int(x["idsw"]) for x in n)
        nexp = sum(float(x["exposure_track_min"]) for x in n)
        nidtp = sum(int(x["idtp"]) for x in n)
        nidfp = sum(int(x["idfp"]) for x in n)
        nidfn = sum(int(x["idfn"]) for x in n)
        nerr = [v for x in n for v in x.get("_xyz_err", [])]
        out.append({
            "label": lab, "W_ms": rr[0]["W_ms"], "S_ms": rr[0]["S_ms"],
            "sequences": len(rr),
            "dyn_idsw": idsw, "dyn_exposure_track_min": exp,
            "dyn_idsw_per_100min": 100.0 * idsw / exp if exp > 0 else float("nan"),
            "dyn_idf1_pooled": 2 * idtp / max(1, 2 * idtp + idfp + idfn),
            "dyn_track_recall": hits / max(1, obsw),
            "dyn_ghost": ghosts / max(1, conff),
            "dyn_det_precision": ertp / max(1, ertp + erfp),
            "dyn_det_recall_obs": ertpo / max(1, ertpo + erfn),
            "dyn_exact_scene": exact_scene,
            "dyn_exact_observable": exact_obs,
            "dyn_xyz_p95": pctl(err, 95), "dyn_xy_p95": pctl(errxy, 95),
            "dyn_output_age_ms_p95": pctl(age, 95),
            "dyn_frames": frames, "dyn_n_detected": ndet, "dyn_n_obs": nobs,
            "dyn_native_idsw": nidsw, "dyn_native_exposure_track_min": nexp,
            "dyn_native_idsw_per_100min": 100.0 * nidsw / nexp if nexp > 0 else float("nan"),
            "dyn_native_idf1_pooled": 2 * nidtp / max(1, 2 * nidtp + nidfp + nidfn),
            "dyn_native_xyz_p95": pctl(nerr, 95),
            "cpu_p50_ms": pctl(lat, 50), "cpu_p95_ms": pctl(lat, 95),
            "cpu_p99_ms": pctl(lat, 99),
            "update_hz": sum(r["update_hz"] for r in rr) / len(rr),
            "serial_total_p50_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 50),
            "serial_total_p95_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 95),
            "serial_total_p99_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 99),
            "b0_ms_p95": pctl([v for r in rr for v in r.get("b0_ms", []) if 0 < v < 500], 95),
            "wall_total_p95_ms_unfiltered": pctl([v for r in rr for v in r.get("wall_total_ms", [])], 95),
            "wall_total_p99_ms_unfiltered": pctl([v for r in rr for v in r.get("wall_total_ms", [])], 99),
            "serial_total_p95_ms_unfiltered": pctl([v for r in rr for v in r.get("serial_total_ms", [])], 95),
        })
    return out


def aggregate_static(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    out = []
    for lab in labels:
        rr = [r for r in rows if r["label"] == lab]
        m = [r["metrics"] for r in rr]
        n = [int(x["n_scene_gt"]) for x in m]
        # Primary count slices use observable target count, not scene count.
        n_obs = [int(x["n_observable_gt"]) for x in m]
        light = [i for i, v in enumerate(n_obs) if 1 <= v <= 8]
        dense = [i for i, v in enumerate(n_obs) if 9 <= v <= 22]
        dense12 = [i for i, v in enumerate(n_obs) if v >= 12]
        empty = [i for i, v in enumerate(n) if v == 0]
        ew = [1.0 if r["W_ms"] == 200 and r["S_ms"] == 200 else 0.0 for r in rr]
        err = [v for x in m for v in x.get("_xyz_err", [])]
        errxy = [v for x in m for v in x.get("_xy_err", [])]
        tp = sum(int(x["tp"]) for x in m)
        fp = sum(int(x["fp"]) for x in m)
        fn = sum(int(x["fn_obs"]) for x in m)
        matched_obs = sum(int(x["matched_obs"]) for x in m)
        obs = sum(int(x["n_observable_gt"]) for x in m)
        lat = [v for r in rr for v in r["latency"]]
        dense_matched = sum(int(m[i]["matched_obs"]) for i in dense12)
        dense_fn = sum(int(m[i]["fn_obs"]) for i in dense12)
        out.append({
            "label": lab, "W_ms": rr[0]["W_ms"], "S_ms": rr[0]["S_ms"],
            "static_scenes": len(rr),
            # primary: exact count against N_observable_gt (>=5 raw returns);
            # a sensor cannot count a car it cannot see.
            "static_exact_obs_1_8": float(np.mean([m[i]["exact_observable"] for i in light])) if light else float("nan"),
            "static_exact_obs_9_22": float(np.mean([m[i]["exact_observable"] for i in dense])) if dense else float("nan"),
            "static_exact_obs_all": float(np.mean([m[i]["exact_observable"] for i in range(len(m))])),
            "static_mae_obs_1_8": float(np.mean([abs(m[i]["n_detected"] - m[i]["n_observable_gt"]) for i in light])) if light else float("nan"),
            "static_mae_obs_9_22": float(np.mean([abs(m[i]["n_detected"] - m[i]["n_observable_gt"]) for i in dense])) if dense else float("nan"),
            # diagnostic: total-field exact/MAE against all GT present
            "static_exact_scene_1_8": float(np.mean([m[i]["exact_scene"] for i in light])) if light else float("nan"),
            "static_exact_scene_9_22": float(np.mean([m[i]["exact_scene"] for i in dense])) if dense else float("nan"),
            "static_mae_scene_1_8": float(np.mean([abs(m[i]["n_detected"] - n[i]) for i in light])) if light else float("nan"),
            "static_mae_scene_9_22": float(np.mean([abs(m[i]["n_detected"] - n[i]) for i in dense])) if dense else float("nan"),
            "static_precision": tp / max(1, tp + fp),
            "static_recall_obs": matched_obs / max(1, matched_obs + fn),
            "static_dense_recall_obs": dense_matched / max(1, dense_matched + dense_fn),
            "static_xyz_p95": pctl(err, 95), "static_xy_p95": pctl(errxy, 95),
            "static_coverage": matched_obs / max(1, obs),
            "static_empty_fp_per_frame": float(np.mean([m[i]["n_detected"] for i in empty])) if empty else float("nan"),

            "cpu_p50_ms": pctl(lat, 50), "cpu_p95_ms": pctl(lat, 95),
            "cpu_p99_ms": pctl(lat, 99),
            "update_hz": float(np.mean([r["update_hz"] for r in rr])),
            "serial_total_p50_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 50),
            "serial_total_p95_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 95),
            "serial_total_p99_ms": pctl([v for r in rr for v in r.get("serial_total_ms", []) if 0 < v < 500], 99),
            "b0_ms_p95": pctl([v for r in rr for v in r.get("b0_ms", []) if 0 < v < 500], 95),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["final"], default="final")
    ap.add_argument("--base-config", type=Path, default=vconfig.DEFAULT_CONFIG)
    ap.add_argument("--static", type=Path, default=None)
    ap.add_argument("--dynamic", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-static", type=int, default=None)
    ap.add_argument("--limit-dynamic", type=int, default=None)
    ap.add_argument("--wms", default="200,200", help="W,S for U suite")
    ap.add_argument("--only", default=None, help="comma-separated candidate labels")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--serial-b0", action="store_true")
    modes.add_argument("--incremental-b0", action="store_true")
    args = ap.parse_args()
    base = vconfig.load_config(args.base_config)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.suite == "final":
        labels = ["FINAL"]
        overrides = {"FINAL": {}}
        wms = {"FINAL": (int(base["window"]["W_ms"]), int(base["window"]["S_ms"]))}
    if args.only:
        keep = set(args.only.split(","))
        labels = [k for k in labels if k in keep]
    dyn_jobs, st_jobs = [], []
    if args.dynamic:
        man = json.loads((args.dynamic / "dataset_manifest.json").read_text(encoding="utf-8"))
        seqs = man.get("sequences", [])
        if args.limit_dynamic:
            seqs = seqs[: args.limit_dynamic]
        cands = [(k, wms[k][0], wms[k][1], make_cfg(base, *wms[k], overrides[k])) for k in labels]
        for s in seqs:
            dyn_jobs.append({"meta": s, "stream": s["stream"], "rays": s["rays_gt"],
                             "traj": s.get("trajectory"), "candidates": cands,
                             "serial_b0": bool(args.serial_b0), "incremental_b0": bool(args.incremental_b0)})
    if args.static:
        man = json.loads((args.static / "dataset_manifest.json").read_text(encoding="utf-8"))
        scenes = man.get("scenes", [])
        if args.limit_static:
            scenes = scenes[: args.limit_static]
        cands = [(k, wms[k][0], wms[k][1], make_cfg(base, *wms[k], overrides[k])) for k in labels]
        for s in scenes:
            st_jobs.append({"meta": s, "stream": s["stream"], "rays": s["rays_gt"],
                            "candidates": cands, "serial_b0": bool(args.serial_b0), "incremental_b0": bool(args.incremental_b0)})
    dyn_rows, st_rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        if dyn_jobs:
            for rows in ex.map(run_dynamic_job, dyn_jobs):
                dyn_rows.extend(rows)
                print(f"dynamic sequences completed: {len(dyn_rows)}/{len(dyn_jobs)}", flush=True)
        if st_jobs:
            for rows in ex.map(run_static_job, st_jobs):
                st_rows.extend(rows)
    agg = {}
    if dyn_rows:
        agg["dynamic"] = aggregate_dynamic(dyn_rows)
        (out / "dynamic_rows.json").write_text(json.dumps(
            [{k: v for k, v in r.items() if k not in ("common", "native", "latency", "b0_ms")} |
             {"common": _summ(r["common"]), "native": _summ(r["native"])}
             for r in dyn_rows], ensure_ascii=False), encoding="utf-8")
    if st_rows:
        agg["static"] = aggregate_static(st_rows)
        (out / "static_rows.json").write_text(json.dumps(
            [{**{k: v for k, v in r.items() if k not in ("metrics", "latency")},
              "metrics": _summ(r["metrics"])} for r in st_rows], ensure_ascii=False),
            encoding="utf-8")
    (out / "aggregate.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    # CSV
    import csv
    for kind in ("dynamic", "static"):
        if kind in agg:
            rows = agg[kind]
            keys = list(rows[0].keys())
            with (out / f"{kind}_aggregate.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    print(json.dumps({k: len(v) for k, v in agg.items()}))


if __name__ == "__main__":
    main()
