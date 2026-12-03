"""Open3D unsigned distance to triangle surfaces; one scene per B0 object."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pathlib import Path
import open3d as o3d
import trimesh
def load_scene(path: Path):
    """Load a local triangle mesh without processing or changing vertex order."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing field mesh: {path}. Supply an authorized mesh in b0.field_mesh or run rm-radar demo.")
    mesh = trimesh.load(str(path), force='mesh', process=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.int32))))
    return scene

def unsigned_distance(scene, world: np.ndarray) -> np.ndarray:
    """Return float32 unsigned distances in metres for world points [N,3]."""
    return scene.compute_distance(o3d.core.Tensor(world.astype(np.float32))).numpy()
