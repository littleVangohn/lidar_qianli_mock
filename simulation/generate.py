"""V3.6.1 MuJoCo continuous-ray-stream data generation.

One continuous, timestamp-ordered Avia ray stream per scene/sequence.  Window
ablation cuts every candidate W/S from this same stream; the ray-table phase is
never reset per window.  Robots are rigid previews driven by planar force/torque
proxies under gravity and contact; no teleporting or scripted z.

Online output ``stream.npz`` contains no instance ids or GT trajectories.
GT lives in separate sidecars used only by the offline evaluator and video
overlay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def rel_or_abs(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(Path(path).resolve()).replace("\\", "/")

from .robot_visual import build_robot_visual  # noqa: E402
from .lidar import (  # noqa: E402
    load_avia_table, load_field_scene, render_poses, render_stream_poses, sensor_pose,
)
from .scene import (_world_boxes, spawn_clear, Ctx, _mesh_files, load_models_available, build_ctx, add_radar_proxy_to_ray_scene, sample_positions_ctx, place, settle, tilt_deg, choose_models)
from .motion import choose_movers, plan_motion, drive
from rm_radar.preprocessing.background import Pipeline
from rm_radar.config import load_config  # noqa: E402

RPS = 240_000                    # Avia rays per simulated second (nominal)
PERIOD_NS = 1_000_000_000 / RPS
CHUNK_RAYS = 480_000             # 2 s of rays per render chunk
PRE_ROLL_S = 0.5                 # common causal history before the first scored time
SCORE_START_S = 0.5
COMMON_GRID_MS = 200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- placement


# ---------------------------------------------------------------- rendering
def render_continuous(ctx: Ctx, duration_s: float, start_index: int,
                      poses_static: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
                      pos_rec: Optional[np.ndarray] = None,
                      quat_rec: Optional[np.ndarray] = None,
                      active: Optional[Sequence[Dict[str, object]]] = None,
                      progress: bool = False) -> Dict[str, np.ndarray]:
    n_total = int(round(duration_s * RPS))
    n_total = max(n_total, int(0.2 * RPS))
    out_parts = []
    for r0 in range(0, n_total, CHUNK_RAYS):
        n = min(CHUNK_RAYS, n_total - r0)
        rays = np.arange(r0, r0 + n, dtype=np.int64)
        idx = (int(start_index) + rays) % len(ctx.table)
        theta = ctx.table[idx, 0].astype(np.float64)
        phi = ctx.table[idx, 1].astype(np.float64)
        ts_ns = np.rint(rays * (1_000_000_000.0 / RPS)).astype(np.int64)
        stream = {"theta": theta, "phi": phi, "timestamp_ns": ts_ns,
                  "ray_index": rays, "window_ms": duration_s * 1000.0}
        sensor_pos = np.asarray(ctx.data.xpos[
            mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, "sensor_rig")], dtype=float)
        sensor_R = np.asarray(ctx.data.xmat[
            mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, "sensor_rig")],
            dtype=float).reshape(3, 3)
        if pos_rec is not None:
            steps = np.clip(np.rint(ts_ns / 1e9 / ctx.dt).astype(int), 0, pos_rec.shape[0] - 1)
            robots = [ctx.visuals[a["model"]["name"]] for a in active]
            poses = [(pos_rec[steps, i], quat_rec[steps, i]) for i in range(len(active))]
        else:
            robots = [ctx.visuals[a["model"]["name"]] for a in active]
            poses = poses_static
        lidar = render_stream_poses(stream, sensor_pos, sensor_R, ctx.field_scene,
                                    robots, poses)
        out_parts.append(lidar)
        if progress:
            print(f"    render {r0 + n}/{n_total} rays", flush=True)
    return {k: np.concatenate([p[k] for p in out_parts], axis=0)
            for k in out_parts[0]}


def run_b0(ctx: Ctx, xyz: np.ndarray, xyz_world: np.ndarray, valid: np.ndarray,
           distances: np.ndarray) -> Dict[str, np.ndarray]:
    return ctx.b0.process(xyz, xyz_world, valid, distances)


def _sensor_arrays(ctx: Ctx):
    bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, "sensor_rig")
    p = np.asarray(ctx.data.xpos[bid], dtype=float).copy()
    R = np.asarray(ctx.data.xmat[bid], dtype=float).reshape(3, 3).copy()
    return p, R


def local_xyz(world: np.ndarray, sensor_pos: np.ndarray, sensor_R: np.ndarray) -> np.ndarray:
    return (np.asarray(world, dtype=np.float64) - sensor_pos[None, :]) @ sensor_R


# ---------------------------------------------------------------- split quotas
def static_n_list(count: int, max_robots: int = 21) -> List[int]:
    n_empty = max(1, int(round(count * 0.05)))
    n_dense = int(round(count * 0.60))
    n_light = count - n_empty - n_dense
    if not 9 <= max_robots <= 21:
        raise ValueError('max_robots must be between 9 and 21')
    dense_cycle = list(range(9, max_robots + 1))
    light_cycle = [1, 3, 5, 7, 8, 2, 4, 6]
    out = [0] * n_empty
    out += [light_cycle[i % len(light_cycle)] for i in range(n_light)]
    out += [dense_cycle[i % len(dense_cycle)] for i in range(n_dense)]
    return out


DYN_CYCLE = ["mixed14", "dense12", "crossing6", "occlusion8",
             "mixed14", "accelerating6", "dense12", "stop_start6"]
DYN_N = {"crossing6": 6, "occlusion8": 8, "accelerating6": 6,
         "dense12": 12, "stop_start6": 6, "mixed14": 14, "parallel6": 6,
         "rotating6": 6, "mixed14_stop": 14, "mixed14_occ": 14}


# ---------------------------------------------------------------- static
def generate_static(ctx: Ctx, split: str, count: int, out: Path, seed_base: int,
                    resume: bool = False, start_idx: int = 0,
                    total: int | None = None, max_robots: int = 21) -> Dict[str, object]:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "dataset_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if (resume and manifest_path.exists()) else {"scenes": []}
    scenes = {s["scenario_id"]: s for s in existing.get("scenes", [])}
    total = int(total if total is not None else count)
    ns = static_n_list(total, max_robots)[start_idx:start_idx + count]
    failures = []
    for local in range(count):
        idx = start_idx + local
        sid = f"st_{split}_{idx:05d}"
        sdir = out / sid
        if resume and (sdir / "scene.json").exists():
            meta = json.loads((sdir / "scene.json").read_text(encoding="utf-8"))
            if meta.get("status") == "ok":
                scenes[sid] = meta
                print(f"[{idx+1}/{count}] resume {sid}")
                continue
        n = ns[local]
        accepted = None
        for attempt in range(16):
            rng = random.Random(seed_base + idx * 1000 + attempt)
            chosen, labels = choose_models(ctx, n, rng)
            positions = sample_positions_ctx(ctx, n, chosen, rng)
            if positions is None:
                continue
            for p in positions:
                p["yaw"] = rng.uniform(0, 360)
            active = place(ctx, chosen, positions)
            steps, maxvel, ncon, settled = settle(ctx, active)
            tilts = [tilt_deg(ctx, a["bid"]) for a in active]
            zs = [float(ctx.data.xpos[a["bid"]][2]) for a in active]
            if settled and (not tilts or max(tilts) < 20) and all(z > -0.5 for z in zs):
                accepted = {"active": active, "positions": positions, "steps": steps,
                            "maxvel": maxvel, "ncon": ncon, "tilts": tilts,
                            "attempt": attempt}
                break
        if accepted is None:
            failures.append({"scenario_id": sid, "n": n, "reason": "settle_failed"})
            print(f"[{idx+1}/{count}] FAILED {sid}")
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        for sub in ("online", "gt"):
            (sdir / sub).mkdir(parents=True, exist_ok=True)
        active = accepted["active"]
        poses = [(np.asarray(ctx.data.xpos[a["bid"]]).copy(),
                  np.asarray(ctx.data.xquat[a["bid"]]).copy()) for a in active]
        t0 = time.time()
        lidar = render_continuous(ctx, 1.0, start_index=(idx * 7919 + 12345) * 997,
                                  poses_static=poses, active=active)
        sensor_pos, sensor_R = _sensor_arrays(ctx)
        xyz_local = local_xyz(lidar["xyz_world"], sensor_pos, sensor_R)
        b0 = run_b0(ctx, xyz_local, lidar["xyz_world"], lidar["valid_mask"], lidar["distances"])
        keep = np.asarray(b0["keep_mask"], dtype=bool)
        online_path = sdir / "online" / "stream.npz"
        np.savez_compressed(
            online_path,
            xyz_world=lidar["xyz_world"].astype(np.float32),
            timestamp_ns=lidar["timestamp_ns"].astype(np.int64),
            valid_mask=lidar["valid_mask"].astype(bool),
            distances=lidar["distances"].astype(np.float32),
            keep_mask=keep,
            ray_index=lidar["ray_index"].astype(np.int64),
            sensor_pos_world=sensor_pos.astype(np.float32),
            sensor_xmat_world=sensor_R.astype(np.float32),
            rays_per_second=np.int64(RPS),
            scan_start_ns=np.int64(0),
            scan_end_ns=np.int64(1_000_000_000),
        )
        gt_path = sdir / "gt" / "rays_gt.npz"
        np.savez_compressed(gt_path, instance_id=lidar["instance_id"].astype(np.int16),
                            hit_type=lidar["hit_type"].astype(np.int8),
                            hit_distance=lidar["hit_distance"].astype(np.float32))
        robots = []
        for i, a in enumerate(active):
            site = np.asarray(ctx.data.site_xpos[a["site"]], dtype=float)
            robots.append({
                "instance_id": i, "asset": a["model"]["name"],
                "asset_type": a["model"]["asset_type"],
                "team": labels[i] if i < len(labels) else "",
                "ground_candidate": bool(a["model"]["ground_candidate"]),
                "chassis_ref_world": [round(float(x), 6) for x in site],
                "root_pos_world": [round(float(x), 6) for x in ctx.data.xpos[a["bid"]]],
                "root_quat_wxyz": [round(float(x), 8) for x in ctx.data.xquat[a["bid"]]],
                "n_gt_return": int((lidar["instance_id"] == i).sum()),
                "tilt_deg": round(tilt_deg(ctx, a["bid"]), 3),
                "position_reference": "sim_visual_aabb_center_proxy",
            })
        meta = {
            "status": "ok", "scene_type": "static", "scenario_id": sid, "split": split,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": seed_base + idx * 1000 + accepted["attempt"],
            "n_scene_gt": n, "n_observable_gt": sum(1 for r in robots if r["n_gt_return"] >= 5),
            "models": [a["model"]["name"] for a in active],
            "robots": robots,
            "physics": {"settle_steps": accepted["steps"], "settle_maxvel": accepted["maxvel"],
                        "ground_contacts": accepted["ncon"],
                        "max_tilt_deg": max(accepted["tilts"]) if accepted["tilts"] else 0.0,
                        "attempt": accepted["attempt"]},
            "stream": rel_or_abs(online_path),
            "rays_gt": rel_or_abs(gt_path),
            "score_time_ns": int(1_000_000_000),
            "common_grid_ms": COMMON_GRID_MS,
            "gen_s": round(time.time() - t0, 2),
        }
        (sdir / "scene.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        scenes[sid] = meta
        print(f"[{idx+1}/{count}] ok {sid} n={n} obs={meta['n_observable_gt']} "
              f"attempt={accepted['attempt']} {meta['gen_s']}s", flush=True)
    manifest = {"schema_version": 1, "dataset_split": split, "scene_type": "static",
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "count_requested": count, "count_ok": len(scenes),
                "count_failed": len(failures), "world_frame": "field_2026_sim",
                "ray_rate_hz": RPS, "continuous_stream": True,
                "model_pool": [m["name"] for m in ctx.models if m.get("ground_candidate")],
                "excluded_missing_assets": ["rm26_wbr"],
                "scenes": sorted(scenes.values(), key=lambda x: x["scenario_id"]),
                "failures": failures}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- dynamic


def generate_dynamic(ctx: Ctx, split: str, count: int, duration_s: float,
                     out: Path, seed_base: int, resume: bool = False,
                     start_idx: int = 0, forced_mode: str | None = None) -> Dict[str, object]:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "dataset_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if (resume and manifest_path.exists()) else {"sequences": []}
    seqs = {s["sequence_id"]: s for s in existing.get("sequences", [])}
    failures = []
    dt = ctx.dt
    total_s = PRE_ROLL_S + duration_s + 0.10
    n_steps = int(round(total_s / dt))
    for local in range(count):
        idx = start_idx + local
        mode = forced_mode or DYN_CYCLE[idx % len(DYN_CYCLE)]
        n = DYN_N[mode]
        sid = f"dyn_{split}_{idx:04d}"
        sdir = out / sid
        if resume and (sdir / "sequence.json").exists():
            meta = json.loads((sdir / "sequence.json").read_text(encoding="utf-8"))
            if meta.get("status") == "ok":
                seqs[sid] = meta
                print(f"[{idx+1}/{count}] resume {sid}")
                continue
        accepted = None
        reasons = []
        for attempt in range(10):
            rng = random.Random(seed_base + idx * 1000 + attempt)
            teams = None
            if mode in ("mixed14", "mixed14_stop", "mixed14_occ"):
                chosen, labels = choose_models(ctx, n, rng, teams=True)
                half = n // 2
                red_pos = sample_positions_ctx(ctx, half, chosen[:half], rng,
                                               x_range=(-9.0, -0.5), y_range=(-3.2, 3.2))
                blue_pos = sample_positions_ctx(ctx, n - half, chosen[half:], rng,
                                                x_range=(0.5, 9.0), y_range=(-3.2, 3.2))
                if red_pos is None or blue_pos is None:
                    reasons.append("placement")
                    continue
                positions = red_pos + blue_pos
                # Validate cross-half spacing; each half was sampled independently.
                bad = False
                for a_i in range(len(positions)):
                    for b_i in range(a_i + 1, len(positions)):
                        pa, pb = positions[a_i]["pos"], positions[b_i]["pos"]
                        need = chosen[a_i]["_radius"] + chosen[b_i]["_radius"] + 0.02
                        if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < need:
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    reasons.append("placement_cross_half")
                    continue
                for p in positions:
                    p["yaw"] = rng.uniform(0, 360)
                for i, p in enumerate(positions):
                    p["team"] = labels[i]
                teams = labels
            elif mode == "dense12":
                chosen, labels = choose_models(ctx, n, rng, teams=True)
                positions = sample_positions_ctx(ctx, n, chosen, rng)
                if positions is None:
                    reasons.append("placement")
                    continue
                for p in positions:
                    p["yaw"] = rng.uniform(0, 360)
                for i, p in enumerate(positions):
                    p["team"] = labels[i]
                teams = labels
            else:
                chosen, labels = choose_models(ctx, n, rng)
                positions = sample_positions_ctx(ctx, n, chosen, rng)
                if positions is None:
                    reasons.append("placement")
                    continue
                for p in positions:
                    p["yaw"] = rng.uniform(0, 360)
            active = place(ctx, chosen, positions)
            steps_settle, maxvel, ncon, settled = settle(ctx, active)
            if not settled:
                reasons.append(f"settle_v{maxvel:.2f}_c{ncon}")
                continue
            t0tilt = max((tilt_deg(ctx, a["bid"]) for a in active), default=0.0)
            if t0tilt > 30 or any(float(ctx.data.xpos[a["bid"]][2]) < -0.5 for a in active):
                reasons.append(f"settle_tilt{t0tilt:.1f}")
                continue
            if mode in ("mixed14", "mixed14_stop", "mixed14_occ"):
                movers = choose_movers(ctx, active, 4, rng, teams)
            elif mode == "dense12":
                movers = choose_movers(ctx, active, 3, rng, teams)
            else:
                movers = choose_movers(ctx, active, min(n, max(2, n // 3)), rng, teams)
            plan = plan_motion(mode, n, movers, rng, teams, ctx=ctx, active=active)
            qpos_rec = np.zeros((n_steps + 1, ctx.model.nq), dtype=np.float64)
            pos_rec = np.zeros((n_steps + 1, n, 3), dtype=np.float64)
            quat_rec = np.zeros((n_steps + 1, n, 4), dtype=np.float64)
            site_rec = np.zeros((n_steps + 1, n, 3), dtype=np.float64)
            max_tilt = t0tilt
            sim_ok = True
            for step in range(n_steps + 1):
                pos_rec[step] = [ctx.data.xpos[a["bid"]] for a in active]
                quat_rec[step] = [ctx.data.xquat[a["bid"]] for a in active]
                site_rec[step] = [ctx.data.site_xpos[a["site"]] for a in active]
                qpos_rec[step] = ctx.data.qpos
                if step % 10 == 0:
                    max_tilt = max(max_tilt, max((tilt_deg(ctx, a["bid"]) for a in active), default=0.0))
                    if max_tilt > 50 or any(float(ctx.data.xpos[a["bid"]][2]) < -0.5 for a in active):
                        sim_ok = False
                        break
                if step == n_steps:
                    break
                drive(ctx, active, plan, step * dt)
            if not sim_ok:
                reasons.append(f"sim_tilt{max_tilt:.1f}")
                continue
            final_tilt = max((tilt_deg(ctx, a["bid"]) for a in active), default=0.0)
            if final_tilt > 25:
                reasons.append(f"final_tilt{final_tilt:.1f}")
                continue
            mujoco.mj_forward(ctx.model, ctx.data)
            path_len, speed_var = {}, {}
            for i in movers:
                xy = pos_rec[:-1, i, :2]
                seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                path_len[i] = float(seg.sum())
                v = seg / dt
                speed_var[i] = float(np.std(v)) if len(v) else 0.0
            need_path = max(0.30, 0.04 * duration_s)
            if sum(1 for v in path_len.values() if v >= need_path) < min(2, len(movers)):
                reasons.append("motion_" + "/".join(f"{v:.2f}" for v in sorted(path_len.values())))
                continue
            accepted = {"active": active, "positions": positions, "plan": plan,
                        "movers": movers, "settle_steps": steps_settle,
                        "settle_maxvel": maxvel, "ground_contacts": ncon,
                        "settle_tilt": t0tilt, "max_tilt": max_tilt,
                        "attempt": attempt, "path_len": path_len,
                        "speed_var": speed_var, "qpos": qpos_rec, "pos": pos_rec,
                        "quat": quat_rec, "site": site_rec}
            break
        if accepted is None:
            failures.append({"sequence_id": sid, "mode": mode, "n": n,
                             "reason": "generation_failed", "attempts": reasons})
            print(f"[{idx+1}/{count}] FAILED {sid} mode={mode} {reasons}", flush=True)
            continue
        active = accepted["active"]
        sdir.mkdir(parents=True, exist_ok=True)
        for sub in ("online", "gt"):
            (sdir / sub).mkdir(parents=True, exist_ok=True)
        sensor_pos, sensor_R = _sensor_arrays(ctx)
        t0 = time.time()
        lidar = render_continuous(ctx, total_s, start_index=(idx * 104729 + 777) * 997,
                                  pos_rec=accepted["pos"], quat_rec=accepted["quat"],
                                  active=active, progress=True)
        xyz_local = local_xyz(lidar["xyz_world"], sensor_pos, sensor_R)
        b0 = run_b0(ctx, xyz_local, lidar["xyz_world"], lidar["valid_mask"], lidar["distances"])
        keep = np.asarray(b0["keep_mask"], dtype=bool)
        online_path = sdir / "online" / "stream.npz"
        np.savez_compressed(
            online_path,
            xyz_world=lidar["xyz_world"].astype(np.float32),
            timestamp_ns=lidar["timestamp_ns"].astype(np.int64),
            valid_mask=lidar["valid_mask"].astype(bool),
            distances=lidar["distances"].astype(np.float32),
            keep_mask=keep,
            ray_index=lidar["ray_index"].astype(np.int64),
            sensor_pos_world=sensor_pos.astype(np.float32),
            sensor_xmat_world=sensor_R.astype(np.float32),
            rays_per_second=np.int64(RPS),
            scan_start_ns=np.int64(0),
            scan_end_ns=np.int64(round(total_s * 1e9)),
        )
        gt_path = sdir / "gt" / "rays_gt.npz"
        np.savez_compressed(gt_path, instance_id=lidar["instance_id"].astype(np.int16),
                            hit_type=lidar["hit_type"].astype(np.int8),
                            hit_distance=lidar["hit_distance"].astype(np.float32))
        traj_path = sdir / "gt" / "trajectory.npz"
        np.savez_compressed(traj_path,
                            pose_ts_ns=np.rint(np.arange(n_steps + 1) * dt * 1e9).astype(np.int64),
                            site_pos=accepted["site"].astype(np.float32),
                            root_pos=accepted["pos"].astype(np.float32),
                            root_quat=accepted["quat"].astype(np.float32),
                            qpos=accepted["qpos"].astype(np.float32))
        robots = []
        for i, a in enumerate(active):
            robots.append({
                "instance_id": i, "asset": a["model"]["name"],
                "asset_type": a["model"]["asset_type"],
                "team": a.get("team", ""),
                "ground_candidate": bool(a["model"]["ground_candidate"]),
                "is_moving": int(i in accepted["movers"]),
                "motion_mode": accepted["plan"].get(i, {}).get("mode", "static"),
                "position_reference": "sim_visual_aabb_center_proxy",
            })
        meta = {
            "status": "ok", "scene_type": "dynamic", "sequence_id": sid, "split": split,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": seed_base + idx * 1000 + accepted["attempt"],
            "mode": mode, "n_scene_gt": n,
            "moving_indices": accepted["movers"],
            "duration_s": duration_s, "pre_roll_s": PRE_ROLL_S,
            "score_start_ns": int(SCORE_START_S * 1e9),
            "duration_ns": int(duration_s * 1e9),
            "common_grid_ms": COMMON_GRID_MS,
            "models": [a["model"]["name"] for a in active],
            "robots": robots,
            "physics": {"status": "FORCE_PROXY_DYNAMICS", "gravity": [0, 0, -9.81],
                        "dt": dt, "settle_steps": accepted["settle_steps"],
                        "settle_maxvel": accepted["settle_maxvel"],
                        "ground_contacts": accepted["ground_contacts"],
                        "settle_tilt_deg": accepted["settle_tilt"],
                        "max_tilt_deg": accepted["max_tilt"],
                        "attempt": accepted["attempt"],
                        "path_len_m": {str(k): round(v, 4) for k, v in accepted["path_len"].items()},
                        "speed_std_mps": {str(k): round(v, 4) for k, v in accepted["speed_var"].items()}},
            "stream": rel_or_abs(online_path),
            "rays_gt": rel_or_abs(gt_path),
            "trajectory": rel_or_abs(traj_path),
            "gen_s": round(time.time() - t0, 2),
        }
        (sdir / "sequence.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        seqs[sid] = meta
        print(f"[{idx+1}/{count}] ok {sid} mode={mode} n={n} attempt={accepted['attempt']} "
              f"{meta['gen_s']}s", flush=True)
    manifest = {"schema_version": 1, "dataset_split": split, "scene_type": "dynamic",
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "count_requested": count, "count_ok": len(seqs),
                "count_failed": len(failures), "world_frame": "field_2026_sim",
                "ray_rate_hz": RPS, "continuous_stream": True,
                "pre_roll_s": PRE_ROLL_S, "common_grid_ms": COMMON_GRID_MS,
                "mode_cycle": DYN_CYCLE,
                "model_pool": [m["name"] for m in ctx.models if m.get("ground_candidate")],
                "excluded_missing_assets": ["rm26_wbr"],
                "sequences": sorted(seqs.values(), key=lambda x: x["sequence_id"]),
                "failures": failures}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="V3.6.1 continuous-stream generator")
    ap.add_argument("--kind", choices=["static", "dynamic"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--duration-s", type=float, default=20.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--total", type=int, default=None,
                    help="global count used for static quotas when sharding")
    ap.add_argument("--mode", default=None, help="force a dynamic mode (video builds)")
    ap.add_argument("--max-robots", type=int, default=21, help="maximum static robot count")
    args = ap.parse_args()
    ctx = build_ctx()
    if args.kind == "static":
        man = generate_static(ctx, args.split, args.count, args.out, args.seed,
                              args.resume, args.start_index, args.total, args.max_robots)
    else:
        man = generate_dynamic(ctx, args.split, args.count, args.duration_s,
                               args.out, args.seed, args.resume, args.start_index,
                               args.mode)
    print(json.dumps({"ok": man["count_ok"], "failed": man["count_failed"]}))


if __name__ == "__main__":
    main()
