"""Avia scan rendering for the paired MuJoCo camera+LiDAR simulation.

The robot poses come from MuJoCo (gravity/contact settled).  LiDAR rays are
cast against the same field mesh and the robot visual meshes; this mirrors the
frozen B0 world (assets/rmuc2026_field.obj).  It is a simulation, not real Avia.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import mujoco
import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]
FIELD_MESH = ROOT / "assets" / "rmuc2026_field.obj"
RAY_TABLE = None
RAYS_PER_100MS = 24000
START_INDEX = 24000
CUTOFF_M = 100.0
CLEARANCE_M = 0.00225

HIT_FIELD = 0
HIT_ROBOT = 1
HIT_NONE = 3


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n == 0:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotate_vec_by_quat_conj(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w = q[:, 0]
    qv = q[:, 1:]
    c1 = np.cross(qv, v)
    c2 = np.cross(qv, c1)
    return v - 2.0 * w[:, None] * c1 + 2.0 * c2


def load_avia_table() -> np.ndarray:
    from mujoco_lidar.scan_gen import LivoxGenerator

    generator = LivoxGenerator("avia")
    return np.asarray(generator.ray_angles, dtype=np.float64)


def make_stream(table: np.ndarray, n_rays: int = 48000, start_index: int = START_INDEX) -> dict:
    pattern = table[np.arange(start_index, start_index + n_rays) % len(table)]
    theta = pattern[:, 0].astype(np.float64)
    phi = pattern[:, 1].astype(np.float64)
    t_ns = np.rint(np.arange(n_rays, dtype=np.float64) * (1e9 / (RAYS_PER_100MS * 10))).astype(np.int64)
    return {
        "theta": theta,
        "phi": phi,
        "timestamp_ns": t_ns,
        "ray_index": np.arange(n_rays, dtype=np.int64),
        "window_ms": 200,
    }


def load_field_scene(path: Path = FIELD_MESH):
    mesh = trimesh.load(str(path), force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(verts), o3d.core.Tensor(faces)))
    return scene, mesh


def robot_local_mesh(xml_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    if model.nq >= 4:
        data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)
    vstart = np.concatenate([[0], np.cumsum(model.mesh_vertnum)])
    fstart = np.concatenate([[0], np.cumsum(model.mesh_facenum)])
    verts, faces = [], []
    offset = 0
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if int(model.geom_group[g]) != 2:
            continue
        mid = int(model.geom_dataid[g])
        v = np.array(model.mesh_vert[vstart[mid]:vstart[mid + 1]], dtype=np.float64)
        f = np.array(model.mesh_face[fstart[mid]:fstart[mid + 1]], dtype=np.int64)
        R = data.geom_xmat[g].reshape(3, 3)
        p = data.geom_xpos[g]
        verts.append(v @ R.T + p)
        faces.append(f + offset)
        offset += len(v)
    if not verts:
        raise RuntimeError(f"no visual mesh geoms in {xml_path}")
    return np.concatenate(verts), np.concatenate(faces)


@dataclass
class RobotVisual:
    model: str
    xml_path: Path
    vertices: np.ndarray
    faces: np.ndarray
    scene: o3d.t.geometry.RaycastingScene
    radius: float
    aabb_min: np.ndarray
    aabb_max: np.ndarray


def load_robot_visual(model: str, xml_path: Path) -> RobotVisual:
    verts, faces = robot_local_mesh(xml_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts.astype(np.float32)),
            o3d.core.Tensor(faces.astype(np.int32)),
        )
    )
    return RobotVisual(
        model=model,
        xml_path=Path(xml_path),
        vertices=verts,
        faces=faces,
        scene=scene,
        radius=float(np.linalg.norm(verts, axis=1).max()),
        aabb_min=verts.min(axis=0),
        aabb_max=verts.max(axis=0),
    )


def render_poses(
    stream: dict,
    sensor_pos: np.ndarray,
    sensor_R: np.ndarray,
    field_scene,
    robots: Sequence[RobotVisual],
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    cutoff: float = CUTOFF_M,
    cull_margin_rad: float = 0.03,
) -> dict:
    theta = stream["theta"]
    phi = stream["phi"]
    n = len(theta)
    loc = np.stack(
        [np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)],
        axis=1,
    )
    D = loc @ sensor_R.T
    rays = np.concatenate([np.broadcast_to(sensor_pos, (n, 3)), D], axis=1).astype(np.float32)
    t_field = field_scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    best = t_field.copy()
    hit_type = np.where(np.isfinite(t_field), HIT_FIELD, HIT_NONE).astype(np.int8)
    instance = np.full(n, -1, dtype=np.int16)

    for ri, (robot, (p, q)) in enumerate(zip(robots, poses)):
        p = np.asarray(p, dtype=np.float64).reshape(3)
        q = np.asarray(q, dtype=np.float64).reshape(4)
        rel = p - sensor_pos
        d_center = np.linalg.norm(rel)
        if d_center <= 1e-9:
            continue
        cos_ang = D @ rel / d_center
        max_ang = np.arcsin(np.clip(robot.radius / d_center, 0.0, 1.0)) + cull_margin_rad
        cand = (cos_ang >= np.cos(max_ang)) | (d_center <= robot.radius)
        if not cand.any():
            continue
        ci = np.flatnonzero(cand)
        o_local = rotate_vec_by_quat_conj(
            np.broadcast_to(sensor_pos - p, (len(ci), 3)), np.broadcast_to(q, (len(ci), 4))
        )
        d_local = rotate_vec_by_quat_conj(D[ci], np.broadcast_to(q, (len(ci), 4)))
        sub = np.concatenate([o_local, d_local], axis=1).astype(np.float32)
        t_sub = robot.scene.cast_rays(o3d.core.Tensor(sub))["t_hit"].numpy().astype(np.float64)
        t_robot = np.full(n, np.inf, dtype=np.float64)
        t_robot[ci] = t_sub
        wins = t_robot < best
        best[wins] = t_robot[wins]
        hit_type[wins] = HIT_ROBOT
        instance[wins] = ri

    valid = np.isfinite(best) & (best > 0.0) & (best < cutoff)
    distances = np.where(valid, best, -1.0)
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz_world = np.tile(sensor_pos.astype(np.float32), (n, 1))
    xyz[valid] = (loc[valid] * best[valid, None]).astype(np.float32)
    xyz_world[valid] = (sensor_pos[None, :] + D[valid] * best[valid, None]).astype(np.float32)
    return {
        "theta": theta,
        "phi": phi,
        "timestamp_ns": stream["timestamp_ns"],
        "ray_index": stream["ray_index"],
        "xyz": xyz,
        "xyz_world": xyz_world,
        "distances": distances.astype(np.float32),
        "valid_mask": valid.astype(bool),
        "hit_type": hit_type,
        "instance_id": instance,
        "hit_distance": distances.astype(np.float32),
    }


def render_stream_poses(
    stream: dict,
    sensor_pos: np.ndarray,
    sensor_R: np.ndarray,
    field_scene,
    robots: Sequence[RobotVisual],
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    cutoff: float = CUTOFF_M,
    cull_margin_rad: float = 0.03,
) -> dict:
    """Render per-ray poses (N,3)/(N,4 wxyz) for moving robots.

    Poses may be single (3,)/(4,) or per-ray arrays.  Used by dynamic LiDAR-only
    sequences; static scans can use render_poses.
    """
    theta = np.asarray(stream["theta"], dtype=np.float64)
    phi = np.asarray(stream["phi"], dtype=np.float64)
    timestamps = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    ray_index = np.asarray(stream["ray_index"], dtype=np.int64)
    n = len(theta)
    loc = np.stack([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)], axis=1)
    D = loc @ sensor_R.T
    rays = np.concatenate([np.broadcast_to(sensor_pos, (n, 3)), D], axis=1).astype(np.float32)
    t_field = field_scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    best = t_field.copy()
    hit_type = np.where(np.isfinite(t_field), HIT_FIELD, HIT_NONE).astype(np.int8)
    instance = np.full(n, -1, dtype=np.int16)
    for ri, (robot, (p, q)) in enumerate(zip(robots, poses)):
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if p.shape == (3,):
            p = np.broadcast_to(p, (n, 3))
        if q.shape == (4,):
            q = np.broadcast_to(q, (n, 4))
        if p.shape != (n, 3) or q.shape != (n, 4):
            raise ValueError(f"pose must be (3,)/(N,3) and (4,)/(N,4), got {p.shape}/{q.shape}")
        rel = p - sensor_pos[None, :]
        d_center = np.linalg.norm(rel, axis=1)
        denom = np.maximum(d_center, 1e-12)
        cos_ang = np.einsum("ni,ni->n", D, rel) / denom
        max_ang = np.arcsin(np.clip(robot.radius / denom, 0.0, 1.0)) + cull_margin_rad
        cand = (cos_ang >= np.cos(max_ang)) | (d_center <= robot.radius)
        if not cand.any():
            continue
        ci = np.flatnonzero(cand)
        o_local = rotate_vec_by_quat_conj(sensor_pos[None, :] - p[ci], q[ci])
        d_local = rotate_vec_by_quat_conj(D[ci], q[ci])
        sub = np.concatenate([o_local, d_local], axis=1).astype(np.float32)
        t_sub = robot.scene.cast_rays(o3d.core.Tensor(sub))["t_hit"].numpy().astype(np.float64)
        t_robot = np.full(n, np.inf, dtype=np.float64)
        t_robot[ci] = t_sub
        wins = t_robot < best
        best[wins] = t_robot[wins]
        hit_type[wins] = HIT_ROBOT
        instance[wins] = ri
    valid = np.isfinite(best) & (best > 0.0) & (best < cutoff)
    distances = np.where(valid, best, -1.0)
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz_world = np.tile(sensor_pos.astype(np.float32), (n, 1))
    xyz[valid] = (loc[valid] * best[valid, None]).astype(np.float32)
    xyz_world[valid] = (sensor_pos[None, :] + D[valid] * best[valid, None]).astype(np.float32)
    return {
        "theta": theta, "phi": phi, "timestamp_ns": timestamps, "ray_index": ray_index,
        "xyz": xyz, "xyz_world": xyz_world, "distances": distances.astype(np.float32),
        "valid_mask": valid.astype(bool), "hit_type": hit_type, "instance_id": instance,
        "hit_distance": distances.astype(np.float32),
    }


def camera_intrinsics(model: mujoco.MjModel, cam_name: str) -> Tuple[np.ndarray, int, int]:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise ValueError(f"camera {cam_name} not found")
    res = model.cam_resolution[cid]
    width, height = int(res[0]), int(res[1])
    intrinsic = np.asarray(model.cam_intrinsic[cid], dtype=np.float64).reshape(-1)
    if intrinsic.size != 4:
        raise ValueError(f"camera {cam_name} has no focalpixel/principalpixel")
    # MuJoCo stores [focal_mm_x, focal_mm_y, principal_offset_mm_x,
    # principal_offset_mm_y] on the sensor plane.  Convert to pixel intrinsics;
    # the principal offset is relative to the image centre.
    fx_mm, fy_mm, px_mm, py_mm = intrinsic
    sensorsize = np.asarray(model.cam_sensorsize[cid], dtype=np.float64).reshape(-1)
    if sensorsize.size != 2 or np.any(sensorsize <= 0):
        raise ValueError(f"camera {cam_name} has invalid sensorsize")
    sx, sy = sensorsize
    fx = fx_mm * width / sx
    fy = fy_mm * height / sy
    cx = width / 2.0 - px_mm * width / sx
    cy = height / 2.0 - py_mm * height / sy
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, width, height


def camera_pose(model: mujoco.MjModel, data: mujoco.MjData, cam_name: str):
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise ValueError(f"camera {cam_name} not found")
    R = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    p = np.asarray(data.cam_xpos[cid], dtype=np.float64).copy()
    T_world_camera = np.eye(4)
    T_world_camera[:3, :3] = R
    T_world_camera[:3, 3] = p
    return T_world_camera


def sensor_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str = "sensor_rig"):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise ValueError(f"body {body_name} not found")
    R = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    p = np.asarray(data.xpos[bid], dtype=np.float64).copy()
    T_world_sensor = np.eye(4)
    T_world_sensor[:3, :3] = R
    T_world_sensor[:3, 3] = p
    return p, R, T_world_sensor
