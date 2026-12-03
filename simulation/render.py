"""Render the V3.6.1 7v7 MuJoCo videos from real streams and real outputs.

Left: MuJoCo physics/GT view (team colors are GT overlay only, never LiDAR
input).  Right: actual Avia rays, B0 foreground, M2 detections and anonymous
M3 tracks from the unified online pipeline.  No future frame is used.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from rm_radar import config as vconfig
from experiments import evaluation as evaluate
from rm_radar.windowing import assembler as windows
from rm_radar.pipeline import UnifiedPipeline, schedule_ns, _b0_pipeline

SCENE_VIDEO = ROOT / "simulation" / "scenes" / "lidar_only_scene_v361_video.xml"
FPS = 30
# Field frame of the 2026 proxy mesh: 28 m play area x[-14,14], centreline
# y=1.6243435, 15 m width.  Include the rule-anchored platform at x<-14.876.
FIELD = (-16.2, 14.5, 1.6243435 - 7.6, 1.6243435 + 7.6)   # xmin,xmax,ymin,ymax
RULE_CY = 1.6243435
RULE_FIELD_XY = (-14.0, 14.0, RULE_CY - 7.5, RULE_CY + 7.5)
RULE_PLATFORM_XY = (-16.036, -14.876, RULE_CY - 1.7, RULE_CY + 1.7)

TEAM_BGR = {"red": (40, 40, 230), "blue": (230, 90, 30), "": (180, 180, 180)}
PALETTE = [(255, 170, 0), (0, 220, 255), (255, 0, 255), (0, 255, 120),
           (200, 200, 0), (0, 150, 255), (180, 0, 255)]


def load_seq(seq_dir: Path):
    meta = json.loads((seq_dir / "sequence.json").read_text(encoding="utf-8"))
    stream = windows.load_stream(seq_dir / "online" / "stream.npz")
    with np.load(seq_dir / "gt" / "rays_gt.npz", allow_pickle=False) as z:
        rays = {k: np.asarray(z[k]) for k in z.files}
    with np.load(seq_dir / "gt" / "trajectory.npz", allow_pickle=False) as z:
        traj = {k: np.asarray(z[k]) for k in z.files}
    return meta, stream, rays, traj


def run_cfg(stream, cfg, end_ns: int):
    pipe = UnifiedPipeline(cfg, b0=_b0_pipeline(cfg), incremental_b0=True)
    end = min(int(np.asarray(stream["timestamp_ns"]).max()), int(end_ns))
    sched = schedule_ns(end, int(cfg["window"]["S_ms"]), int(cfg["window"]["W_ms"]))
    return [pipe.step(stream, int(t)) for t in sched]


def camera_matrix(model, data, cam_name="v361_left"):
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    R = np.asarray(data.cam_xmat[cid], dtype=float).reshape(3, 3)
    p = np.asarray(data.cam_xpos[cid], dtype=float)
    fovy = float(model.cam_fovy[cid])
    return p, R, fovy


def project(points, cam_p, cam_R, fovy, W, H):
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    pc = (P - cam_p[None, :]) @ cam_R
    fx = H / (2 * np.tan(np.radians(fovy) / 2))
    fy = fx
    cx, cy = W / 2.0, H / 2.0
    z = -pc[:, 2]
    ok = z > 1e-6
    u = np.full(len(P), -1.0)
    v = np.full(len(P), -1.0)
    u[ok] = cx + fx * pc[ok, 0] / z[ok]
    v[ok] = cy - fy * pc[ok, 1] / z[ok]
    return u, v, ok


class Bev:
    def __init__(self, W: int, H: int):
        self.W, self.H = W, H
        self.x0, self.y0 = int(0.24 * W), int(0.10 * H)
        self.fw, self.fh = int(0.52 * W), int(0.70 * H)
        self.xmin, self.xmax, self.ymin, self.ymax = FIELD

    def pix(self, xyz):
        P = np.asarray(xyz, dtype=float).reshape(-1, 3)
        px = self.x0 + (P[:, 1] - self.ymin) / (self.ymax - self.ymin) * self.fw
        py = self.y0 + (P[:, 0] - self.xmin) / (self.xmax - self.xmin) * self.fh
        return np.rint(px).astype(int), np.rint(py).astype(int)


def draw_bev(canvas, bev: Bev, stream, frame, stream_ts, keep_mask, rays_inst,
             track_hist, title, cfg, offline=None, extra_text=(),
             viewable_gt=None):
    H, W = canvas.shape[:2]
    cv2.rectangle(canvas, (bev.x0, bev.y0), (bev.x0 + bev.fw, bev.y0 + bev.fh),
                  (70, 70, 70), 1)
    # Rules-size field overlay on the 2026 proxy (x[-14,14], y centreline +/-7.5).
    fx0, fx1 = -14.0, 14.0
    cy = 1.6243435
    fy0, fy1 = cy - 7.5, cy + 7.5
    p0x, p0y = bev.pix([[fx0, fy0, 0.0]])
    p1x, p1y = bev.pix([[fx1, fy1, 0.0]])
    cv2.rectangle(canvas, (int(p0x[0]), int(p0y[0])), (int(p1x[0]), int(p1y[0])),
                  (120, 120, 120), 1)
    cv2.putText(canvas, "rule 28x15 m", (int(p0x[0]) + 4, int(p1y[0]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1, cv2.LINE_AA)
    pp0x, pp0y = bev.pix([[-16.036, cy - 1.7, 0.0]])
    pp1x, pp1y = bev.pix([[-14.876, cy + 1.7, 0.0]])
    cv2.rectangle(canvas, (int(pp0x[0]), int(pp0y[0])), (int(pp1x[0]), int(pp1y[0])),
                  (95, 95, 95), 1)
    c0x, c0y = bev.pix([[fx0, cy, 0.0]])
    c1x, c1y = bev.pix([[fx1, cy, 0.0]])
    cv2.line(canvas, (int(c0x[0]), int(c0y[0])), (int(c1x[0]), int(c1y[0])),
             (80, 80, 80), 1, cv2.LINE_AA)
    # sensor
    sp = np.asarray(stream["sensor_pos_world"], dtype=float)
    sx, sy = bev.pix([sp])
    cv2.drawMarker(canvas, (int(sx[0]), int(sy[0])), (0, 255, 255),
                   cv2.MARKER_TRIANGLE_UP, 14, 2)
    cv2.putText(canvas, "Avia", (int(sx[0]) + 10, int(sy[0]) + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    # Offline viewable-GT overlay (never online input).
    if viewable_gt:
        for g, gid in viewable_gt:
            gx, gy = bev.pix([g])
            cv2.circle(canvas, (int(gx[0]), int(gy[0])), 7, (0, 255, 0), 1)
            cv2.putText(canvas, f"G{gid}", (int(gx[0]) + 8, int(gy[0]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 0), 1, cv2.LINE_AA)
    if frame is not None:
        t_out = int(frame["timestamp_ns"])
        lo = t_out - int(frame["window_ms"]) * 1_000_000
        i0 = int(np.searchsorted(stream_ts, lo, side="right"))
        i1 = int(np.searchsorted(stream_ts, t_out, side="right"))
        valid = np.asarray(stream["valid_mask"])[i0:i1]
        keep = np.asarray(keep_mask)[i0:i1] & valid
        P = np.asarray(stream["xyz_world"])[i0:i1]
        bg = valid & ~keep
        if bg.any():
            px, py = bev.pix(P[bg])
            inside = ((px >= bev.x0) & (px < bev.x0 + bev.fw)
                      & (py >= bev.y0) & (py < bev.y0 + bev.fh))
            canvas[py[inside], px[inside]] = (105, 105, 105)
        fg = keep
        if fg.any():
            px, py = bev.pix(P[fg])
            inside = ((px >= bev.x0) & (px < bev.x0 + bev.fw)
                      & (py >= bev.y0) & (py < bev.y0 + bev.fh))
            canvas[py[inside], px[inside]] = (255, 220, 90)
        # detections, colored by algorithm cluster id
        for d in frame.get("detections", []):
            px, py = bev.pix([d["xyz"]])
            cid = int(d.get("source_candidate_id", 0)) % len(PALETTE)
            cv2.circle(canvas, (int(px[0]), int(py[0])), 7, PALETTE[cid], 2)
        # tracks and trails
        for tr in frame.get("tracks", []):
            if tr.get("status") not in ("confirmed", "occluded", "tentative"):
                continue
            px, py = bev.pix([tr["xyz"]])
            p = (int(px[0]), int(py[0]))
            hist = track_hist.setdefault(int(tr["track_id"]), [])
            hist.append(p)
            if len(hist) > 40:
                del hist[:-40]
            if len(hist) > 1:
                cv2.polylines(canvas, [np.asarray(hist, dtype=np.int32)], False,
                              (80, 180, 80) if tr.get("observed") else (0, 180, 220), 1)
            if tr.get("observed"):
                cv2.circle(canvas, p, 9, (60, 230, 60), -1)
            else:
                cv2.circle(canvas, p, 9, (0, 200, 255), 2)
                cv2.putText(canvas, "P", (p[0] - 4, p[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
            v = np.asarray(tr.get("velocity", [0, 0, 0]), dtype=float)
            if np.linalg.norm(v[:2]) > 0.08:
                qx, qy = bev.pix([np.asarray(tr["xyz"]) + v * 0.8])
                cv2.arrowedLine(canvas, p, (int(qx[0]), int(qy[0])),
                                (60, 230, 60), 1, tipLength=0.3)
            cv2.putText(canvas, f"T{int(tr['track_id']):03d}" + ("" if tr.get("observed") else " PRED"), (p[0] + 10, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    # title and status
    cv2.rectangle(canvas, (0, 0), (W, int(0.075 * H)), (18, 18, 18), -1)
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (240, 240, 240), 1, cv2.LINE_AA)
    lines = [l for l in extra_text if l]
    n_off = (1 + len(offline)) if offline is not None else 0
    n_lines = len(lines) + n_off
    line_h = 20
    y = H - line_h * n_lines - 12
    cv2.rectangle(canvas, (0, max(0, y - 14)), (W, H), (18, 18, 18), -1)
    for line in lines:
        cv2.putText(canvas, line, (12, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (220, 220, 220), 1, cv2.LINE_AA)
        y += line_h
    if offline is not None:
        cv2.putText(canvas, "OFFLINE EVAL (not online input)", (12, y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
        y += line_h
        for line in offline:
            cv2.putText(canvas, line, (12, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 200, 255), 1, cv2.LINE_AA)
            y += line_h


def offline_timeline(meta, traj, stream, rays, frames):
    """Cumulative common-grid IDSW/observable count for the offline HUD."""
    ts = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    valid = np.asarray(stream["valid_mask"], dtype=bool)
    inst = np.asarray(rays["instance_id"], dtype=np.int16)
    n_gt = int(meta["n_scene_gt"])
    grid = evaluate.common_grid(meta)
    last_id, n_match, idsw = {}, {}, 0
    out = {}
    for t in grid:
        t = int(t)
        cnt = evaluate.observable_counts(ts, valid, inst, t, 200, n_gt)
        obs = set(np.flatnonzero(cnt >= 5).tolist())
        f = evaluate.latest_output(frames, t)
        conf = [tr for tr in (f.get("tracks", []) if f else []) if tr.get("status") == "confirmed"]
        if f is not None:
            tr_xyz = np.asarray([evaluate._track_xyz_at(tr, t, int(f["timestamp_ns"]))
                                 for tr in conf], dtype=float).reshape(-1, 3)
        else:
            tr_xyz = np.zeros((0, 3))
        G = evaluate.gt_positions(meta, traj, t)
        pairs = evaluate.match_one_to_one(tr_xyz, G)
        for i, j, _ in pairs:
            if j not in obs:
                continue
            tid = int(conf[i]["track_id"])
            if n_match.get(j, 0) >= 2 and last_id.get(j) != tid:
                idsw += 1
            last_id[j] = tid
            n_match[j] = n_match.get(j, 0) + 1
        out[t] = {"idsw": idsw, "obs": len(obs), "matched": sum(1 for _, j, _ in pairs if j in obs),
                  "tracks": len(conf), "det": len(f.get("detections", [])) if f else 0}
    return out


def draw_rule_overlay(img, cam_p, cam_R, fovy, W, H, model, data):
    """Rule 28x15 field, radar platform and sensor boresight on the GT screen."""
    def quad(x0, x1, y0, y1, z):
        return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
                        dtype=float)
    for (x0, x1, y0, y1, z), col in (
            ((*RULE_FIELD_XY, 0.0), (0, 220, 255)),
            ((*RULE_PLATFORM_XY, 2.4), (0, 180, 255))):
        U, V, ok = project(quad(x0, x1, y0, y1, z), cam_p, cam_R, fovy, W, H)
        if ok.all():
            cv2.polylines(img, [np.stack([U, V], axis=1).astype(np.int32)],
                          True, col, 1, cv2.LINE_AA)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sensor_rig')
    if sid >= 0:
        sp = np.asarray(data.xpos[sid], dtype=float)
        fwd = np.asarray(data.xmat[sid], dtype=float).reshape(3, 3)[:, 0]
        U, V, ok = project(np.stack([sp, sp + fwd * 20.0]), cam_p, cam_R, fovy, W, H)
        if ok.all():
            p0 = (int(U[0]), int(V[0]))
            p1 = (int(U[1]), int(V[1]))
            cv2.circle(img, p0, 6, (0, 0, 255), 2)
            cv2.arrowedLine(img, p0, p1, (0, 0, 255), 1, tipLength=0.04)
            cv2.putText(img, 'radar boresight', (p0[0] + 8, p0[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1, cv2.LINE_AA)


def draw_left(renderer, model, data, qpos, t_ns, meta, traj, cam_name, W, H,
              title, hud):
    dt_ns = 2_000_000
    step = int(np.clip(round(t_ns / dt_ns), 0, len(qpos) - 1))
    data.qpos[:] = qpos[step]
    mujoco.mj_forward(model, data)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    renderer.update_scene(data, camera=cid)
    img = renderer.render().copy()
    cam_p, cam_R, fovy = camera_matrix(model, data, cam_name)
    G = evaluate.gt_positions(meta, traj, t_ns)
    U, V, ok = project(G, cam_p, cam_R, fovy, W, H)
    teams = [r.get("team", "") for r in meta["robots"]]
    for i in range(len(G)):
        u, v, o = U[i], V[i], ok[i]
        if not o or not (0 <= u < W and 0 <= v < H):
            continue
        col = TEAM_BGR.get(teams[i], TEAM_BGR[""])
        p = (int(u), int(v))
        cv2.circle(img, p, 13, col, 2)
        lab = (("R" if teams[i] == "red" else "B" if teams[i] == "blue" else "G")
               + str(i + 1))
        dy = -12 if i % 2 == 0 else 18
        cv2.putText(img, lab, (p[0] + 14, p[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, col, 1, cv2.LINE_AA)
    draw_rule_overlay(img, cam_p, cam_R, fovy, W, H, model, data)
    cv2.rectangle(img, (0, 0), (W, 74), (18, 18, 18), -1)
    cv2.putText(img, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(img, "Team colors are GT overlay only; LiDAR never sees them.",
                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    y = H - 16 * len(hud) - 10
    cv2.rectangle(img, (0, y - 18), (W, H), (18, 18, 18), -1)
    for line in hud:
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (225, 225, 225), 1, cv2.LINE_AA)
        y += 20
    return img


def ffmpeg_writer(path: Path, W: int, H: int, fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_main(seq_dir: Path, cfg_path: Path, out_path: Path, start_s: float,
                end_s: float, preview_dir: Optional[Path] = None,
                title: Optional[str] = None,
                metrics_csv: Optional[Path] = None,
                overlay_viewable: bool = False):
    meta, stream, rays, traj = load_seq(seq_dir)
    cfg = vconfig.load_config(cfg_path)
    end_ns = int(end_s * 1e9)
    t0 = time.time()
    frames = run_cfg(stream, cfg, end_ns)
    offline = offline_timeline(meta, traj, stream, rays, frames)
    ts_all = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    valid_all = np.asarray(stream["valid_mask"], dtype=bool)
    inst_all = np.asarray(rays["instance_id"], dtype=np.int16)
    n_gt = int(meta["n_scene_gt"])
    csv_file = None
    csv_writer = None
    if metrics_csv is not None:
        metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_file = metrics_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "t_s", "output_t_s", "age_ms", "n_scene_gt", "n_viewable_gt",
            "n_detected", "n_confirmed_observed", "n_confirmed_predicted",
            "n_confirmed_total", "det_tp_viewable", "det_fp", "det_fn_viewable",
            "per_robot_returns",
        ])
    print(f"pipeline {len(frames)} windows in {time.time()-t0:.1f}s", flush=True)
    LW, RW, H = 960, 960, 1080
    model = mujoco.MjModel.from_xml_path(str(SCENE_VIDEO))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, LW)
    W = LW + RW
    writer = ffmpeg_writer(out_path, W, H, FPS)
    n = int(round((end_s - start_s) * FPS))
    ptr = 0
    bev = Bev(RW, H)
    hist = {}
    t_start = time.time()
    left_prev = None
    for k in range(n):
        t = start_s + k / FPS
        t_ns = int(t * 1e9)
        while ptr + 1 < len(frames) and int(frames[ptr + 1]["timestamp_ns"]) <= t_ns:
            ptr += 1
        f = frames[ptr] if ptr < len(frames) and int(frames[ptr]["timestamp_ns"]) <= t_ns else None
        if k % 2 == 0 or left_prev is None:
            # 15 unique MuJoCo renders/s, played at 30 fps; right screen still
            # updates with every real online output (no synthetic detections).
            left = draw_left(renderer, model, data, traj["qpos"], t_ns, meta, traj,
                             "v361_left", LW, H,
                             title or f"MuJoCo ground truth | 7v7 {meta.get('mode')} | t={t:.1f}s",
                             [f"physics t={t:6.2f}s | GT in field={meta['n_scene_gt']} | "
                              f"red={sum(1 for r in meta['robots'] if r.get('team')=='red')} "
                              f"blue={sum(1 for r in meta['robots'] if r.get('team')=='blue')}",
                              "Gravity/contact; force-proxy planar drive; not real robots"])
            left_prev = left
        else:
            left = left_prev
        right = np.full((H, RW, 3), 14, dtype=np.uint8)
        last_t = int(f["timestamp_ns"]) if f else None
        age = (t_ns - last_t) / 1e6 if last_t else float("nan")
        t_ref = last_t if last_t is not None else t_ns
        cnt = evaluate.observable_counts(ts_all, valid_all, inst_all, t_ref, 200, n_gt)
        vids = np.flatnonzero(cnt >= 5)
        G_now = evaluate.gt_positions(meta, traj, t_ref)
        viewable = [(G_now[i], int(i)) for i in vids]
        dets = f.get("detections", []) if f is not None else []
        P = np.asarray([d["xyz"] for d in dets], dtype=float).reshape(-1, 3)
        V = G_now[vids].reshape(-1, 3) if len(vids) else np.zeros((0, 3))
        pairs = evaluate.match_one_to_one(P, V)
        det_tp = len(pairs)
        det_fp = len(P) - det_tp
        det_fn = len(V) - det_tp
        off = None
        if f is not None:
            grid_t = max([g for g in offline if g <= t_ns], default=None)
            if grid_t is not None:
                o = offline[grid_t]
                off = [f"cumulative IDSW={o['idsw']} | observable GT now={o['obs']}",
                       f"matched obs GT={o['matched']} | confirmed tracks={o['tracks']}"]
        else:
            off = ["no online output yet"]
        draw_bev(right, bev, stream, f,
                 np.asarray(stream["timestamp_ns"]), stream["keep_mask"], rays["instance_id"],
                 hist, f"LiDAR-only online | W={cfg['window']['W_ms']}ms S={cfg['window']['S_ms']}ms",
                 cfg,
                 offline=off,
                 extra_text=[
                     f"output t={last_t/1e9 if last_t else float('nan'):.2f}s | age={age:.0f} ms",
                     (f"N_detected={f['n_detected']} | confirmed obs/pred/total="
                      f"{f['n_confirmed_observed']}/{f['n_confirmed_predicted']}/{f['n_confirmed_total']}"
                      if f else "N_detected=0"),
                     (f"B0={f['b0_ms']:.1f} M2={f['m2_ms']:.1f} M3={f['m3_ms']:.1f} "
                      f"total={f['processing_ms']:.1f} ms | fg={f['n_foreground']}" if f else ""),
                     f"native rate={1000.0/cfg['window']['S_ms']:.1f} Hz (S={cfg['window']['S_ms']} ms)",
                 ],
                 viewable_gt=viewable if overlay_viewable else None)
        frame = np.concatenate([left, right], axis=1)
        writer.stdin.write(frame.tobytes())
        if csv_writer is not None:
            csv_writer.writerow([
                f"{t:.3f}",
                "" if last_t is None else f"{last_t/1e9:.3f}",
                "" if not np.isfinite(age) else f"{age:.1f}",
                n_gt, len(vids), len(dets),
                int(f["n_confirmed_observed"]) if f else 0,
                int(f["n_confirmed_predicted"]) if f else 0,
                int(f["n_confirmed_total"]) if f else 0,
                det_tp, det_fp, det_fn,
                ";".join(str(int(x)) for x in cnt),
            ])
        if preview_dir is not None and k % (FPS * 5) == 0:
            preview_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_dir / f"{out_path.stem}_t{t:05.1f}.png"), frame)
        if k % (FPS * 5) == 0:
            print(f"  frame {k}/{n} {time.time()-t_start:.1f}s", flush=True)
    writer.stdin.close()
    writer.wait()
    if csv_file is not None:
        csv_file.close()
    print(f"wrote {out_path} in {time.time()-t_start:.1f}s", flush=True)


def render_comparison(seq_dir: Path, base_cfg: Path, final_cfg: Path, out_path: Path,
                      start_s: float, end_s: float):
    meta, stream, rays, traj = load_seq(seq_dir)
    cb = vconfig.load_config(base_cfg)
    cf = vconfig.load_config(final_cfg)
    end_ns = int(end_s * 1e9)
    fb = run_cfg(stream, cb, end_ns)
    ff = run_cfg(stream, cf, end_ns)
    LW = 640
    H = 1080
    model = mujoco.MjModel.from_xml_path(str(SCENE_VIDEO))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, LW)
    W = LW * 3
    writer = ffmpeg_writer(out_path, W, H, FPS)
    n = int(round((end_s - start_s) * FPS))
    pb = pf = 0
    hist_b, hist_f = {}, {}
    bev_b, bev_f = Bev(LW, H), Bev(LW, H)
    left_prev = None
    for k in range(n):
        t = start_s + k / FPS
        t_ns = int(t * 1e9)
        while pb + 1 < len(fb) and int(fb[pb + 1]["timestamp_ns"]) <= t_ns:
            pb += 1
        while pf + 1 < len(ff) and int(ff[pf + 1]["timestamp_ns"]) <= t_ns:
            pf += 1
        b = fb[pb] if int(fb[pb]["timestamp_ns"]) <= t_ns else None
        f = ff[pf] if int(ff[pf]["timestamp_ns"]) <= t_ns else None
        if k % 2 == 0 or left_prev is None:
            left = draw_left(renderer, model, data, traj["qpos"], t_ns, meta, traj,
                             "v361_left", LW, H, f"MuJoCo GT | t={t:.1f}s",
                             [f"physics t={t:.1f}s | GT={meta['n_scene_gt']}"])
            left_prev = left
        else:
            left = left_prev
        canvas = np.full((H, LW, 3), 14, dtype=np.uint8)
        bt = int(b["timestamp_ns"]) if b else 0
        draw_bev(canvas, bev_b, stream, b, np.asarray(stream["timestamp_ns"]),
                 stream["keep_mask"], rays["instance_id"], hist_b,
                 "T0 200/200 ms", cb, extra_text=[
                     (f"t_out={bt/1e9:.2f}s age={(t_ns-bt)/1e6:.0f} ms det={b['n_detected']} fg={b['n_foreground']}"
                      if b else "no output"),
                     f"W/S=200/200 native={1000.0/cb['window']['S_ms']:.0f} Hz"])
        right1 = canvas
        canvas = np.full((H, LW, 3), 14, dtype=np.uint8)
        ft = int(f["timestamp_ns"]) if f else 0
        draw_bev(canvas, bev_f, stream, f, np.asarray(stream["timestamp_ns"]),
                 stream["keep_mask"], rays["instance_id"], hist_f,
                 f"FINAL {cf['window']['W_ms']}/{cf['window']['S_ms']} ms", cf, extra_text=[
                     (f"t_out={ft/1e9:.2f}s age={(t_ns-ft)/1e6:.0f} ms det={f['n_detected']} fg={f['n_foreground']}"
                      if f else "no output"),
                     f"W/S={cf['window']['W_ms']}/{cf['window']['S_ms']} native={1000.0/cf['window']['S_ms']:.0f} Hz"])
        right2 = canvas
        frame = np.concatenate([left, right1, right2], axis=1)
        writer.stdin.write(frame.tobytes())
        if k % (FPS * 5) == 0:
            print(f"  cmp frame {k}/{n}", flush=True)
    writer.stdin.close()
    writer.wait()
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "comparison"], default="main")
    ap.add_argument("--sequence", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--baseline-config", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-s", type=float, default=1.0)
    ap.add_argument("--end-s", type=float, default=31.0)
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--metrics-csv", type=Path, default=None)
    ap.add_argument("--overlay-viewable-gt", action="store_true",
                    help="draw offline viewable-GT markers on the BEV screen")
    args = ap.parse_args()
    if args.mode == "main":
        render_main(args.sequence, args.config, args.out, args.start_s, args.end_s,
                    args.preview, args.title, args.metrics_csv,
                    args.overlay_viewable_gt)
    else:
        if args.baseline_config is None:
            raise SystemExit("comparison needs --baseline-config")
        render_comparison(args.sequence, args.baseline_config, args.config, args.out,
                          args.start_s, args.end_s)


if __name__ == "__main__":
    main()
