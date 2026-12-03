"""Assemble B0 foreground windows without changing point order."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from .temporal import window_slice, window_mask
from .coordinates import local_points, sensor_frame
from .roi import roi_mask
from ..io.stream import load_stream
def cut_window(stream: Dict[str, object], t_out_ns: int, W_ms: int,
               roi, b0: Optional[object] = None, serial_b0: bool = False,
               incremental: Optional[object] = None) -> Dict[str, object]:
    """Return one causal window.

    ``serial_b0`` runs the frozen B0 on the raw window and uses its output; it
    also returns a boolean ``b0_cache_equal`` compared with the cached mask.
    ``incremental`` (an ``IncrementalB0``) runs B0 only on raw points that have
    never been processed, rebuilding the cached mask on stream / time / B0 /
    ROI changes.  The offline ``keep_mask`` is only read for the
    ``b0_cache_equal`` diagnostic, never for window contents.
    """
    if serial_b0 and incremental is not None:
        raise ValueError("serial_b0 and incremental B0 are mutually exclusive")
    ts, lo, i0, i1 = window_slice(stream, t_out_ns, W_ms)
    idx = np.arange(i0, i1, dtype=np.int64)
    xyz = np.asarray(stream["xyz_world"])[i0:i1]
    xyz_local = local_points(stream, xyz, i0, i1)
    valid = np.asarray(stream["valid_mask"])[i0:i1]
    dist = np.asarray(stream["distances"])[i0:i1]
    roi_keep = roi_mask(xyz, roi)
    cached_pre_roi = (np.asarray(stream["keep_mask"])[i0:i1]
                      if "keep_mask" in stream else None)
    cached = cached_pre_roi & roi_keep if cached_pre_roi is not None else None
    if cached is None and not serial_b0 and incremental is None:
        raise KeyError("cached B0 mode requires keep_mask")
    b0_ms = 0.0
    equal = True
    inc_info = None
    if incremental is not None:
        keep_pre_roi, b0_ms, inc_info = incremental.foreground(
            stream=stream, t_out_ns=int(t_out_ns), W_ms=int(W_ms), roi=roi,
            i0=i0, i1=i1, xyz=xyz, xyz_local=xyz_local, valid=valid,
            distances=dist)
        keep_pre_roi = np.asarray(keep_pre_roi, dtype=bool)
        if keep_pre_roi.shape != (i1 - i0,):
            raise ValueError("incremental B0 returned a wrongly sized keep mask")
        # Same ROI application as the serial path.
        kept_mask = keep_pre_roi & roi_keep
        # Diagnostic only: compare against the offline cache, never used.
        equal = bool(np.array_equal(kept_mask, cached)) if cached is not None else None
        kept_local = np.flatnonzero(kept_mask)
    elif serial_b0:
        import time
        if b0 is None:
            raise ValueError("serial_b0 requires a B0 Pipeline object")
        t0 = time.perf_counter()
        res = b0.process(xyz_local, xyz, valid, dist)
        b0_ms = (time.perf_counter() - t0) * 1000.0
        serial = np.zeros(len(idx), dtype=bool)
        serial[np.asarray(res["source_index"], dtype=np.int64)] = True
        # The cached path applies the same ROI after B0; the serial path must
        # do so too, otherwise railing/wall points outside the ROI leak into
        # the detector and b0_cache_equal is meaningless.
        keep_pre_roi = serial
        serial = serial & roi_keep
        equal = bool(np.array_equal(serial, cached)) if cached is not None else None
        kept_local = np.flatnonzero(serial)
    else:
        kept_local = np.flatnonzero(cached)
    global_idx = idx[kept_local]
    P = xyz[kept_local]
    T = ts[global_idx]
    # point-time diagnostics (measurement delay); reference itself stays the
    # pre-registered window midpoint.
    pt_med_ms = float((t_out_ns - np.median(T)) / 1e6) if len(T) else 0.0
    mid_ms = 0.5 * float(W_ms)
    out = {
        "t_out_ns": int(t_out_ns),
        "t_meas_ns": int(t_out_ns - int(round(W_ms * 0.5)) * 1_000_000),
        "W_ms": int(W_ms),
        "points": P,
        "point_times_ns": T,
        "source_index": global_idx,
        "n_raw_window_rays": int(len(idx)),
        "n_valid_window_rays": int(valid.sum()),
        "n_foreground": int(len(global_idx)),
        "n_b0_kept_before_roi": int((cached_pre_roi if cached_pre_roi is not None else keep_pre_roi).sum()),
        "point_time_median_delay_ms": pt_med_ms,
        "reference_midpoint_offset_ms": mid_ms,
        "b0_ms": b0_ms,
        "b0_cache_equal": equal,
        "raw": {"xyz": xyz_local, "xyz_world": xyz, "valid": valid, "distances": dist,
                "ray_index": np.asarray(stream["ray_index"])[i0:i1]},
    }
    if inc_info is not None:
        out["b0_incremental"] = inc_info
    return out
