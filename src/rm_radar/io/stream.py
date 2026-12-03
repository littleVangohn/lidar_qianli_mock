"""NPZ ray-stream input. World coordinates in metres; timestamps in nanoseconds."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pathlib import Path
ONLINE_KEYS = ("xyz_world", "timestamp_ns", "valid_mask", "distances", "ray_index", "sensor_pos_world", "sensor_xmat_world")

def load_stream(path: Path | str, *, require_keep_mask: bool = True) -> Dict[str, np.ndarray | int | float]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        data: Dict[str, object] = {k: np.asarray(z[k]) for k in z.files}
    for k in ONLINE_KEYS:
        if k not in data:
            raise KeyError(f"stream missing {k}: {path}")
    if require_keep_mask and "keep_mask" not in data:
        raise KeyError(f"stream missing keep_mask: {path}")
    ts = np.asarray(data["timestamp_ns"], dtype=np.int64)
    if len(ts) > 1 and not np.all(np.diff(ts) >= 0):
        raise ValueError("stream timestamps are not non-decreasing")
    data["timestamp_ns"] = ts
    data["xyz_world"] = np.asarray(data["xyz_world"], dtype=np.float64)
    data["distances"] = np.asarray(data["distances"], dtype=np.float64)
    if "keep_mask" in data:
        data["keep_mask"] = np.asarray(data["keep_mask"], dtype=bool)
    data["valid_mask"] = np.asarray(data["valid_mask"], dtype=bool)
    data["ray_index"] = np.asarray(data["ray_index"], dtype=np.int64)
    side = path.parent / "scan_end_ns.txt"
    if side.exists():
        data["scan_end_ns"] = np.int64(int(side.read_text(encoding="utf-8").strip()))
    return data
