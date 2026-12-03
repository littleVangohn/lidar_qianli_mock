"""Causal left-open, right-closed windows and output schedule."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

def window_mask(stream: Dict[str, object], t_out_ns: int, W_ms: int) -> np.ndarray:
    ts = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    lo = int(t_out_ns) - int(W_ms) * 1_000_000
    return (ts > lo) & (ts <= int(t_out_ns))

def window_slice(stream: Dict[str, object], t_out_ns: int,
                 W_ms: int) -> Tuple[np.ndarray, int, int, int]:
    """Half-open raw-ray index range ``[i0, i1)`` of window ``(t_out-W, t_out]``.

    ``searchsorted`` with ``side='right'`` reproduces the historical causal
    window semantics exactly (a ray stamped exactly at ``t_out - W`` is
    excluded, a ray stamped exactly at ``t_out`` is included).
    """
    ts = np.asarray(stream["timestamp_ns"], dtype=np.int64)
    lo = int(t_out_ns) - int(W_ms) * 1_000_000
    i0 = int(np.searchsorted(ts, lo, side="right"))
    i1 = int(np.searchsorted(ts, int(t_out_ns), side="right"))
    return ts, lo, i0, i1
def schedule_ns(stream_end_ns: int, S_ms: int, W_ms: int | None = None) -> np.ndarray:
    """Output times t_k = k*S, starting only after one full W of history."""
    step = int(S_ms) * 1_000_000
    first = int(S_ms) * 1_000_000
    if W_ms is not None:
        first = int(np.ceil(int(W_ms) / int(S_ms))) * step
    end = int(np.ceil(int(stream_end_ns) / step) * step)
    return np.arange(max(step, first), end + 1, step, dtype=np.int64)
