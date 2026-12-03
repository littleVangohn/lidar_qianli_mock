"""Combined visual triangle mesh for raycasting derived LiDAR-only robot models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import mujoco
import numpy as np
import open3d as o3d
import trimesh

_MESH_CACHE: Dict[str, trimesh.Trimesh] = {}


def _load_mesh(path: str) -> trimesh.Trimesh:
    if path not in _MESH_CACHE:
        mesh = trimesh.load(path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"mesh has no triangles: {path}")
        _MESH_CACHE[path] = mesh
    return _MESH_CACHE[path].copy()


def _geom_mesh(m: mujoco.MjModel, g: int):
    t = int(m.geom_type[g])
    s = np.asarray(m.geom_size[g], dtype=float)
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        # mesh file path is not exposed by the model views; read from source XML
        return None, name
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2.0 * s), None
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=2, radius=float(s[0])), None
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=float(s[0]), height=float(2.0 * s[1]), sections=16), None
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        try:
            return trimesh.creation.capsule(radius=float(s[0]), height=float(2.0 * s[1]), count=[8, 8]), None
        except Exception:
            cyl = trimesh.creation.cylinder(radius=float(s[0]), height=float(2.0 * s[1]), sections=16)
            a = trimesh.creation.icosphere(subdivisions=1, radius=float(s[0]))
            a.apply_translation([0, 0, float(s[1])])
            b = trimesh.creation.icosphere(subdivisions=1, radius=float(s[0]))
            b.apply_translation([0, 0, -float(s[1])])
            return trimesh.util.concatenate([cyl, a, b]), None
    if t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.apply_scale(s)
        return mesh, None
    return None, None


def _mesh_files(xml: Path) -> Dict[str, str]:
    import xml.etree.ElementTree as ET

    out = {}
    for node in ET.parse(xml).getroot().iter("mesh"):
        name, file = node.get("name"), node.get("file")
        if name and file:
            p = Path(file)
            out[name] = str(p if p.is_absolute() else (xml.parent / p).resolve())
    return out


@dataclass
class RobotVisual:
    model: str
    vertices: np.ndarray
    faces: np.ndarray
    scene: o3d.t.geometry.RaycastingScene
    radius: float
    aabb_min: np.ndarray
    aabb_max: np.ndarray


def build_robot_visual(model_name: str, xml_path: Path) -> RobotVisual:
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    if m.nq >= 4:
        d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)
    bid = None
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(m.jnt_bodyid[j])
            break
    if bid is None:
        bid = 1
    p_root = np.asarray(d.xpos[bid], dtype=float)
    R_root = np.asarray(d.xmat[bid], dtype=float).reshape(3, 3)
    files = _mesh_files(Path(xml_path))
    parts = []
    for g in range(m.ngeom):
        if int(m.geom_group[g]) == 3:
            continue
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        # mesh file lookup by name for mesh geoms
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
            if name not in files:
                continue
            part = _load_mesh(files[name])
        else:
            part, _ = _geom_mesh(m, g)
            if part is None:
                continue
        p = np.asarray(d.geom_xpos[g], dtype=float)
        R = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
        p_rel = R_root.T @ (p - p_root)
        R_rel = R_root.T @ R
        T = np.eye(4)
        T[:3, :3] = R_rel
        T[:3, 3] = p_rel
        part.apply_transform(T)
        parts.append(part)
    if not parts:
        raise RuntimeError(f"no visual parts for {model_name}")
    mesh = trimesh.util.concatenate(parts)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(verts), o3d.core.Tensor(faces)))
    return RobotVisual(
        model=model_name,
        vertices=verts,
        faces=faces,
        scene=scene,
        radius=float(np.linalg.norm(verts, axis=1).max()),
        aabb_min=verts.min(axis=0),
        aabb_max=verts.max(axis=0),
    )
