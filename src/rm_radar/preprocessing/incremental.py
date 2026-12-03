"""Per-stream, per-source-index B0 cache. In-place input changes require reset()."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import time
def _b0_signature(b0: object) -> Tuple[object, ...]:
    """Identity + configuration fingerprint of a frozen B0 instance."""
    sig: List[object] = [id(b0), type(b0).__name__]
    cfg = getattr(b0, "config", None)
    if isinstance(cfg, dict):
        for key in sorted(cfg, key=str):
            try:
                sig.append((str(key), repr(cfg[key])))
            except Exception:  # pragma: no cover - defensive, config is scalars
                sig.append((str(key), "<unreprable>"))
    scene = getattr(b0, "scene", None)
    if scene is not None:
        sig.append(("scene", id(scene)))
    return tuple(sig)

def _array_refs(stream: Dict[str, object]) -> Tuple[List[np.ndarray], List[tuple]]:
    """Strong references + shapes identifying one immutable raw-ray stream."""
    keys = ["xyz_world", "timestamp_ns", "valid_mask", "distances", "ray_index",
            "sensor_pos_world", "sensor_xmat_world", "xyz_local"]
    refs: List[np.ndarray] = []
    shapes: List[tuple] = []
    for key in keys:
        if key not in stream:
            continue
        arr = np.asarray(stream[key])
        refs.append(arr)
        shapes.append(tuple(arr.shape))
    return refs, shapes

class IncrementalB0:
    """Per-stream, per-index cache of frozen-B0 foreground flags.

    Memory cost is two boolean arrays of the raw-stream length (2 bytes/ray,
    ~12 MB for a 6.1 M-ray dev stream) plus strong references to the stream
    arrays, so that a recycled ``id()`` can never masquerade as the same
    stream.  Streams are treated as immutable: replacing the arrays is
    detected, in-place mutation of an already-bound array is not, so a caller
    that must mutate in place has to call :meth:`reset`.
    """

    def __init__(self, b0: object, roi: Optional[Sequence[float]] = None) -> None:
        if b0 is None:
            raise ValueError("IncrementalB0 requires a B0 Pipeline object")
        self.b0 = b0
        self._b0_key = _b0_signature(b0)
        self._roi: Optional[Tuple[float, ...]] = None
        if roi is not None:
            self._roi = tuple(float(v) for v in roi)
        self._stream_refs: Optional[List[np.ndarray]] = None
        self._stream_shapes: Optional[List[tuple]] = None
        self._n = 0
        self._flags = np.zeros(0, dtype=bool)
        self._processed = np.zeros(0, dtype=bool)
        self._last_t_out_ns: Optional[int] = None
        self.reset_count = 0
        self.last_reset_reason: Optional[str] = None
        self.total_new_points = 0
        self.total_window_points = 0
        self.total_windows = 0
        self.total_b0_calls = 0

    # ------------------------------------------------------------------ cache
    def stats(self) -> Dict[str, object]:
        return {
            "reset_count": int(self.reset_count),
            "last_reset_reason": self.last_reset_reason,
            "total_new_points": int(self.total_new_points),
            "total_window_points": int(self.total_window_points),
            "total_windows": int(self.total_windows),
            "total_b0_calls": int(self.total_b0_calls),
            "stream_points": int(self._n),
        }

    def reset(self, reason: str = "manual") -> None:
        """Drop every cached flag; the next window rebuilds what it needs."""
        self._clear(reason, self._n)

    def _clear(self, reason: str, n: int) -> None:
        had_cache = self._n > 0 and bool(self._processed.any())
        self._n = max(0, int(n))
        self._flags = np.zeros(self._n, dtype=bool)
        self._processed = np.zeros(self._n, dtype=bool)
        self._last_t_out_ns = None
        if had_cache:
            self.reset_count += 1
        self.last_reset_reason = reason

    def _bind(self, stream: Dict[str, object], roi, t_out_ns: int) -> None:
        refs, shapes = _array_refs(stream)
        same_stream = (self._stream_refs is not None
                       and len(refs) == len(self._stream_refs)
                       and all(a is b for a, b in zip(refs, self._stream_refs))
                       and shapes == self._stream_shapes)
        if not same_stream:
            n = int(shapes[0][0]) if shapes else 0
            self._clear("stream_replacement", n)
            self._stream_refs = refs
            self._stream_shapes = shapes
        roi_key = tuple(float(v) for v in roi)
        if self._roi is None:
            self._roi = roi_key
        elif roi_key != self._roi:
            self._clear("roi_changed", self._n)
            self._roi = roi_key
        b0_key = _b0_signature(self.b0)
        if b0_key != self._b0_key:
            self._clear("b0_changed", self._n)
            self._b0_key = b0_key
        if self._last_t_out_ns is not None and int(t_out_ns) < self._last_t_out_ns:
            self._clear("backwards_time", self._n)

    # --------------------------------------------------------------- interface
    def foreground(self, *, stream: Dict[str, object], t_out_ns: int, W_ms: int,
                   roi, i0: int, i1: int, xyz: np.ndarray, xyz_local: np.ndarray,
                   valid: np.ndarray, distances: np.ndarray
                   ) -> Tuple[np.ndarray, float, Dict[str, object]]:
        """Per-point B0 keep flags (pre-ROI) for window ``[i0, i1)``.

        Returns ``(flags, b0_ms, diagnostics)`` where ``b0_ms`` is the real
        time spent inside ``B0.process`` for the not-yet-cached points only.
        """
        i0 = int(i0)
        i1 = int(i1)
        if i0 < 0 or i1 < i0:
            raise ValueError(f"invalid window range [{i0}, {i1})")
        n = i1 - i0
        for name, arr in (("xyz", xyz), ("xyz_local", xyz_local),
                          ("valid", valid), ("distances", distances)):
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != window length {n}")
        self._bind(stream, roi, t_out_ns)
        if i1 > self._n:
            raise ValueError(f"window end {i1} exceeds stream length {self._n}")
        b0_ms = 0.0
        n_new = 0
        if n > 0:
            pending = ~self._processed[i0:i1]
            loc = np.flatnonzero(pending)
            n_new = int(loc.size)
            if n_new:
                t0 = time.perf_counter()
                res = self.b0.process(xyz_local[loc], xyz[loc], valid[loc],
                                      distances[loc])
                b0_ms = (time.perf_counter() - t0) * 1000.0
                keep = np.asarray(res["keep_mask"], dtype=bool).reshape(-1)
                if keep.shape[0] != n_new:
                    raise ValueError("B0 returned a wrongly sized keep_mask")
                glob = loc + i0
                self._flags[glob] = keep
                self._processed[glob] = True
                self.total_new_points += n_new
                self.total_b0_calls += 1
            flags = self._flags[i0:i1].copy()
        else:
            flags = np.zeros(0, dtype=bool)
        self.total_window_points += n
        self.total_windows += 1
        self._last_t_out_ns = int(t_out_ns)
        info = {
            "mode": "incremental",
            "window_points": int(n),
            "n_new_points": int(n_new),
            "n_cached_points": int(n - n_new),
            "new_point_ratio": float(n_new / n) if n else 0.0,
            "cache_resets": int(self.reset_count),
            "last_reset_reason": self.last_reset_reason,
            "stream_points": int(self._n),
            "total_new_points": int(self.total_new_points),
        }
        return flags, b0_ms, info
