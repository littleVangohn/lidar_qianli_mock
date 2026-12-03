"""World to sensor coordinates using the original row-vector convention."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

def sensor_frame(stream: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    sensor_pos = np.asarray(stream["sensor_pos_world"], dtype=np.float64)
    sensor_R = np.asarray(stream["sensor_xmat_world"], dtype=np.float64).reshape(3, 3)
    return sensor_pos, sensor_R

def local_points(stream: Dict[str, object], xyz: np.ndarray,
                 i0: int, i1: int) -> np.ndarray:
    """Sensor-local coordinates, identical arithmetic to the historical path."""
    if "xyz_local" in stream:
        return np.asarray(stream["xyz_local"])[i0:i1]
    sensor_pos, sensor_R = sensor_frame(stream)
    return (np.asarray(xyz) - sensor_pos[None, :]) @ sensor_R
