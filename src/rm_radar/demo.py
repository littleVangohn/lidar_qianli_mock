"""Procedural example with an original plane mesh; no external models or GT."""
from pathlib import Path

import numpy as np
import yaml

from .config import DEFAULT_CONFIG


def generate_demo(out: Path) -> tuple[Path, Path]:
    """Generate 1 s of two moving synthetic point clusters above a flat map."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plane.obj").write_text(
        "v -20 -20 0\nv 20 -20 0\nv 20 20 0\nv -20 20 0\nf 1 2 3\nf 1 3 4\n",
        encoding="ascii")
    rng = np.random.default_rng(20261203)
    times, points = [], []
    for tick in range(101):
        t = tick / 100
        for x, y in [(-2 + t, -1), (2 - t, 1)]:
            cloud = rng.uniform(-0.15, 0.15, (12, 3)) + [x, y, 0.6]
            points.extend(cloud)
            times.extend([tick * 10_000_000] * len(cloud))
        points.extend([[0, 0, 0], [1, 1, 0]])
        times.extend([tick * 10_000_000] * 2)
    world = np.asarray(points, dtype=np.float64)
    stream = out / "stream.npz"
    np.savez_compressed(stream, xyz_world=world, timestamp_ns=np.asarray(times, dtype=np.int64),
                        distances=np.linalg.norm(world, axis=1), valid_mask=np.ones(len(world), bool),
                        ray_index=np.arange(len(world), dtype=np.int64),
                        sensor_pos_world=np.zeros(3), sensor_xmat_world=np.eye(3),
                        scan_end_ns=np.int64(1_000_000_000))
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["b0"]["field_mesh"] = "plane.obj"
    config = out / "demo.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config, stream
