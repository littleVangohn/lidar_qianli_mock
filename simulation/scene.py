"""Candidate flat positions for frozen scene generation."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from .lidar import load_field_scene
import open3d as o3d
FLAT_CACHE = None
import math, random, re
from dataclasses import dataclass
from pathlib import Path
import mujoco
from rm_radar.config import load_config
from rm_radar.preprocessing.background import Pipeline
from .robot_visual import build_robot_visual
from .lidar import load_avia_table, load_field_scene
import yaml
ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "simulation/scenes/lidar_only_scene_v361.xml"
REGISTRY = ROOT / "assets/robot_registry.yaml"

def flat_positions(step: float = 0.5, max_slope_deg: float = 2.0, max_z: float = 0.05):
    global FLAT_CACHE
    if FLAT_CACHE is not None:
        return FLAT_CACHE
    scene, mesh = load_field_scene()
    xs = np.arange(-13.0, 12.6, step)
    ys = np.arange(-6.0, 6.1, step)
    X, Y = np.meshgrid(xs, ys)
    origins = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 6.0)]).astype(np.float32)
    dirs = np.tile(np.array([0.0, 0.0, -1.0], np.float32), (len(origins), 1))
    t = scene.cast_rays(o3d.core.Tensor(np.concatenate([origins, dirs], axis=1)))["t_hit"].numpy()
    Z = (6.0 - t).reshape(len(ys), len(xs))
    Z[~np.isfinite(Z)] = np.nan
    gy, gx = np.gradient(Z, ys, xs)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    out = []
    for j in range(1, len(ys) - 1):
        for i in range(1, len(xs) - 1):
            if np.isfinite(Z[j, i]) and slope[j, i] <= max_slope_deg and Z[j, i] <= max_z:
                out.append((float(xs[i]), float(ys[j]), float(Z[j, i]), float(slope[j, i])))
    FLAT_CACHE = out
    return out

def _world_boxes(model: mujoco.MjModel):
    import mujoco as _mj
    out = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == 0 and int(model.geom_type[g]) == _mj.mjtGeom.mjGEOM_BOX:
            out.append((np.asarray(model.geom_pos[g], dtype=float),
                        np.asarray(model.geom_size[g], dtype=float)))
    return out

def spawn_clear(boxes, x: float, y: float, z: float, radius: float,
                height: float = 1.2) -> bool:
    """Reject flat spots covered by a conservative world collision AABB."""
    for p, s in boxes:
        if abs(p[0] - x) < s[0] + radius and abs(p[1] - y) < s[1] + radius:
            if p[2] + s[2] > z + 0.02 and p[2] - s[2] < z + height:
                return False
    return True

@dataclass
class Ctx:
    model: mujoco.MjModel
    data: mujoco.MjData
    models: List[Dict[str, object]]
    visuals: Dict[str, object]
    field_scene: object
    table: np.ndarray
    b0: Pipeline
    dt: float
    candidates: List[Tuple[float, float, float, float]]
    world_boxes: List[Tuple[np.ndarray, np.ndarray]]

def _mesh_files(xml: Path) -> List[str]:
    txt = Path(xml).read_text(encoding="utf-8", errors="ignore")
    return re.findall(r'file="([^"]+)"', txt)

def load_models_available() -> List[Dict[str, object]]:
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    out = []
    for slot, m in enumerate(reg["models"]):
        if not str(m.get("status", "")).startswith("RIGIDIZED"):
            continue
        m["_slot"] = slot
        m["derived_xml"] = str((ROOT / m["derived_xml"]).resolve())
        missing = [f for f in _mesh_files(Path(m["derived_xml"]))
                   if f.lower().endswith((".stl", ".obj", ".png")) and not (Path(m["derived_xml"]).parent / f).exists()]
        if missing:
            m["_excluded_missing_assets"] = True
            continue
        c, b = m["collision_box"], m["stabilizer_base"]
        m["_radius"] = max(c["size"][0], c["size"][1], b["half_size_xy"]) + 0.05
        m["_bottom"] = float(c["bottom_z"])
        out.append(m)
    return out

def build_ctx() -> Ctx:
    models = load_models_available()
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    visuals = {mm["name"]: build_robot_visual(mm["name"], Path(mm["derived_xml"])) for mm in models}
    field_scene, _ = load_field_scene()
    add_radar_proxy_to_ray_scene(field_scene)
    table = load_avia_table()
    cfg = load_config()["b0"]
    b0 = Pipeline(cfg)
    cand = [(p[0], p[1], p[2], p[3]) for p in flat_positions()
            if -12.0 <= p[0] <= 12.0 and -4.5 <= p[1] <= 4.5]
    return Ctx(m, d, models, visuals, field_scene, table, b0, float(m.opt.timestep), cand,
               _world_boxes(m))

def add_radar_proxy_to_ray_scene(scene) -> None:
    """Add an explicit rule-sized approximate platform and railing to ray casts.

    The official drawing does not define the exact deployed sensor stand or all
    rail sections. These bars are a documented proxy, not a surveyed field.
    B0 remains the historical frozen OBJ and therefore may retain rail returns.
    """
    import open3d as o3d
    import trimesh
    yc = 1.6243435
    boxes = [((-15.456, yc, 2.35), (1.16, 3.4, .10))]
    # Vertical bars and a narrow top rail on all four sides.
    for x in (-16.036, -14.876):
        for y in np.linspace(yc-1.7, yc+1.7, 18):
            boxes.append(((x, float(y), 2.95), (.04, .04, 1.1)))
        boxes.append(((x, yc, 3.48), (.04, 3.4, .04)))
    for y in (yc-1.7, yc+1.7):
        for x in np.linspace(-16.036, -14.876, 7):
            boxes.append(((float(x), y, 2.95), (.04, .04, 1.1)))
        boxes.append(((-15.456, y, 3.48), (1.16, .04, .04)))
    for center, extents in boxes:
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(center)
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.asarray(box.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(box.faces, dtype=np.int32)))
        scene.add_triangles(mesh)

def sample_positions_ctx(ctx: Ctx, n: int, chosen: Sequence[Dict[str, object]],
                         rng: random.Random,
                         x_range: Tuple[float, float] = (-9.5, 9.5),
                         y_range: Tuple[float, float] = (-3.4, 3.4)
                         ) -> Optional[List[Dict[str, object]]]:
    if n == 0:
        return []
    cand = [p for p in ctx.candidates if x_range[0] <= p[0] <= x_range[1]
            and y_range[0] <= p[1] <= y_range[1]]
    for relax in (0.12, 0.08, 0.05, 0.02):
        pool = list(cand)
        rng.shuffle(pool)
        chosen_pos = []
        for p in pool:
            if len(chosen_pos) >= n:
                break
            r_here = float(chosen[len(chosen_pos)]["_radius"])
            if not spawn_clear(ctx.world_boxes, p[0], p[1], p[2], r_here):
                continue
            ok = True
            for q in chosen_pos:
                need = chosen[len(chosen_pos)]["_radius"] + chosen[q["idx"]]["_radius"] + relax
                if math.hypot(p[0] - q["pos"][0], p[1] - q["pos"][1]) < need:
                    ok = False
                    break
            if ok:
                chosen_pos.append({"pos": p, "idx": len(chosen_pos)})
        if len(chosen_pos) == n:
            return chosen_pos
    return None

def place(ctx: Ctx, chosen: Sequence[Dict[str, object]],
          positions: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    ctx.data.xfrc_applied[:] = 0
    active = []
    used = set()
    for model, pos in zip(chosen, positions):
        slot = int(model["_slot"])
        used.add(slot)
        body, joint = f"r{slot}_{model['body']}", f"r{slot}_{model['freejoint']}"
        bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, body)
        jid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        site = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_SITE, f"r{slot}_chassis_ref")
        if bid < 0 or jid < 0 or site < 0:
            raise RuntimeError(f"missing {body}/{joint}/site")
        qa, va = int(ctx.model.jnt_qposadr[jid]), int(ctx.model.jnt_dofadr[jid])
        x, y, zg = pos["pos"][0], pos["pos"][1], pos["pos"][2]
        yaw = math.radians(pos.get("yaw", 0.0))
        ctx.data.qpos[qa:qa + 3] = [x, y, zg - model["_bottom"] + 0.06]
        ctx.data.qpos[qa + 3:qa + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        ctx.data.qvel[va:va + 6] = 0
        active.append({"model": model, "bid": bid, "jid": jid, "site": site,
                       "slot": slot, "dof": va, "team": pos.get("team", "")})
    for mm in ctx.models:
        slot = int(mm["_slot"])
        if slot in used:
            continue
        jid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, f"r{slot}_{mm['freejoint']}")
        if jid < 0:
            continue
        qa, va = int(ctx.model.jnt_qposadr[jid]), int(ctx.model.jnt_dofadr[jid])
        ctx.data.qpos[qa:qa + 3] = [1000 + slot * 10, 1000, 1]
        ctx.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        ctx.data.qvel[va:va + 6] = 0
    mujoco.mj_forward(ctx.model, ctx.data)
    return active

def settle(ctx: Ctx, active, max_steps: int = 4000, tol: float = 0.05):
    m, d = ctx.model, ctx.data
    ids = {a["bid"] for a in active}
    dofs = [a["dof"] for a in active]
    for step in range(max_steps):
        mujoco.mj_step(m, d)
        if step >= 250 and step % 25 == 0:
            v = max((float(np.abs(d.qvel[x:x + 6]).max()) for x in dofs), default=0.0)
            ncon = 0
            for c in range(d.ncon):
                b1 = int(m.geom_bodyid[d.contact[c].geom1])
                b2 = int(m.geom_bodyid[d.contact[c].geom2])
                if (b1 in ids and b2 == 0) or (b2 in ids and b1 == 0):
                    ncon += 1
            if (v < tol and ncon >= len(ids)) if ids else True:
                mujoco.mj_forward(m, d)
                return step + 1, v, ncon, True
    mujoco.mj_forward(m, d)
    return max_steps, 0.0, 0, False

def tilt_deg(ctx: Ctx, bid: int) -> float:
    R = np.asarray(ctx.data.xmat[bid]).reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

def choose_models(ctx: Ctx, n: int, rng: random.Random,
                  teams: bool = False) -> Tuple[List[Dict[str, object]], List[str]]:
    ground = [mm for mm in ctx.models if mm.get("ground_candidate")]
    if n > len(ground):
        raise ValueError(f"requested {n} > available {len(ground)} ground models")
    if teams:
        half = n // 2
        pick = rng.sample(ground, n)
        rng.shuffle(pick)
        chosen = pick[:n]
        labels = ["red"] * half + ["blue"] * (n - half)
    else:
        chosen = rng.sample(ground, n)
        labels = [""] * n
    return chosen, labels
