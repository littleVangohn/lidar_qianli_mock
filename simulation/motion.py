"""Frozen planar force/torque motion policies; simulation only."""
from __future__ import annotations
from typing import Dict
import math, random
import numpy as np
import mujoco
from .scene import Ctx

def _clearance(ctx: Ctx, active, i: int, direction: np.ndarray,
               others, max_d: float = 2.5) -> float:
    p = np.asarray(ctx.data.xpos[active[i]["bid"]], dtype=float)
    r_i = float(active[i]["model"]["_radius"])
    best = max_d
    for j in others:
        if j == i:
            continue
        q = np.asarray(ctx.data.xpos[active[j]["bid"]], dtype=float)
        rel = q[:2] - p[:2]
        proj = float(rel @ direction)
        if proj <= 0:
            continue
        perp = abs(float(rel[0] * (-direction[1]) + rel[1] * direction[0]))
        need = r_i + float(active[j]["model"]["_radius"]) + 0.05
        if perp >= need:
            continue
        best = min(best, max(0.0, proj - need))
    for bx, bs in ctx.world_boxes:
        for t in np.linspace(0.2, max_d, 12):
            x = p[0] + direction[0] * t
            y = p[1] + direction[1] * t
            if abs(bx[0] - x) < bs[0] + r_i and abs(bx[1] - y) < bs[1] + r_i:
                if bx[2] + bs[2] > p[2] + 0.02 and bx[2] - bs[2] < p[2] + 1.2:
                    best = min(best, max(0.0, t - 0.1))
                    break
    return best

def _best_dir(ctx: Ctx, active, i: int, preferred: float) -> np.ndarray:
    others = list(range(len(active)))
    angles = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    best_a, best_c = preferred, -1.0
    for a in angles:
        c = _clearance(ctx, active, i, np.array([math.cos(a), math.sin(a)]), others)
        if c > best_c + 1e-6:
            best_c, best_a = c, float(a)
    return np.array([math.cos(best_a), math.sin(best_a)])

def choose_movers(ctx: Ctx, active, k: int, rng: random.Random,
                  teams=None):
    n = len(active)
    k = min(k, n)
    if teams is not None:
        red = [i for i, t in enumerate(teams) if t == "red"]
        blue = [i for i, t in enumerate(teams) if t == "blue"]
        want_red = max(1, k // 2) if red else 0
        want_blue = min(len(blue), k - want_red) if blue else 0
        picks = []
        for pool, want in ((red, want_red), (blue, want_blue)):
            scored = []
            for i in pool:
                best = max(_clearance(ctx, active, i,
                                      np.array([math.cos(a), math.sin(a)]),
                                      list(range(n)))
                           for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
                scored.append((best, i))
            scored.sort(reverse=True)
            picks.extend([i for _, i in scored[:want]])
        for i in range(n):
            if len(picks) >= k:
                break
            if i not in picks:
                picks.append(i)
        return sorted(picks[:k])
    scored = []
    for i in range(n):
        best = max(_clearance(ctx, active, i,
                              np.array([math.cos(a), math.sin(a)]),
                              list(range(n)))
                   for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
        scored.append((best, i))
    scored.sort(reverse=True)
    return sorted(i for _, i in scored[:k])

def plan_motion(mode: str, n: int, movers, rng: random.Random,
                teams=None, ctx=None, active=None):

    plan = {}
    theta0 = rng.uniform(0, 2 * math.pi)
    for k, i in enumerate(movers):
        if mode in ("crossing6",):
            th = theta0 if k % 2 == 0 else theta0 + math.pi / 2
        elif mode == "mixed14":
            # red moves +x, blue moves -x for a genuine head-on mix
            th = 0.0 if (teams and teams[i] == "red") else math.pi
            th += rng.uniform(-0.35, 0.35)
        elif mode == "occlusion8":
            th = theta0 + rng.uniform(-0.4, 0.4)
        else:
            th = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0.22, 0.42)
        if mode in ("stop_start6", "mixed14_stop"):
            accel_amp, period = 0.9, rng.uniform(3.0, 4.5)
        elif mode in ("accelerating6", "crossing6", "mixed14", "mixed14_occ"):
            accel_amp, period = rng.uniform(0.30, 0.50), rng.uniform(2.2, 3.4)
        else:
            accel_amp, period = 0.0, 2.5
        direction = np.array([math.cos(th), math.sin(th)])
        if ctx is not None and active is not None:
            direction = _best_dir(ctx, active, i, th)
        plan[i] = {
            "dir": direction,
            "speed": speed, "accel_amp": accel_amp, "accel_period": period,
            "accel_phase": rng.uniform(0, 2 * math.pi),
            "yaw_rate_deg": (rng.choice([-1, 1]) * rng.uniform(20, 38))
            if mode == "rotating6" else rng.uniform(-8, 8),
            "mode": ("stop_start" if mode == "stop_start6" else
                     ("accelerate" if accel_amp > 0 else "constant")),
        }
    return plan

def drive(ctx: Ctx, active, plan: Dict[int, Dict[str, object]], t_s: float) -> None:
    m, d = ctx.model, ctx.data
    d.xfrc_applied[:] = 0
    for i, a in enumerate(active):
        p = plan.get(i)
        if p is None:
            continue
        pos = np.asarray(d.xpos[a["bid"]][:2], dtype=float)
        speed = p["speed"]
        if p["accel_amp"] > 0:
            speed *= (1.0 - p["accel_amp"]) + p["accel_amp"] * (
                0.5 + 0.5 * math.sin(2 * math.pi * t_s / p["accel_period"] + p["accel_phase"]))
        v_des = p["dir"] * speed
        for axis, lim, gain in ((0, 10.0, 0.9), (1, 3.6, 1.1)):
            if pos[axis] > lim:
                v_des[axis] -= gain * (pos[axis] - lim)
            elif pos[axis] < -lim:
                v_des[axis] += gain * (-lim - pos[axis])
        va = a["dof"]
        cur_v = np.asarray(d.qvel[va:va + 2])
        mass = float(m.body_mass[a["bid"]])
        force = np.clip(60.0 * mass * (v_des - cur_v), -350.0, 350.0)
        d.xfrc_applied[a["bid"], 0:2] = force
        Izz = float(m.body_inertia[a["bid"]][2])
        w = float(d.qvel[va + 5])
        w_des = math.radians(p["yaw_rate_deg"])
        d.xfrc_applied[a["bid"], 5] = float(np.clip(12.0 * Izz * (w_des - w), -60.0, 60.0))
    mujoco.mj_step(m, d)
