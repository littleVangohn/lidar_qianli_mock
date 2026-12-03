"""Mutable per-track state and independent default arrays."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from dataclasses import dataclass, field
@dataclass
class _T:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    status: str = "tentative"
    hits: int = 1
    misses: int = 0
    age: int = 1
    first_seen_meas_ns: int = 0
    last_update_meas_ns: int = 0
    last_observed_meas_ns: int = 0
    last_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    observed: bool = True
    support_ok: bool = True
    last_sources: Optional[np.ndarray] = None
    appearance: Optional[np.ndarray] = None
