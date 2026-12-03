"""Unified causal B0/M1/M2/M3 orchestration for both static and dynamic input."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import time
from .tracking.tracker import TimeAwareTracker
from . import config as vconfig
from .detection import detector as detect
from .windowing import assembler as windows
from .windowing.temporal import schedule_ns
from .preprocessing.incremental import IncrementalB0
def _b0_pipeline(cfg=None):
    """Construct one map scene from the authoritative configuration."""
    from .preprocessing.background import Pipeline
    return Pipeline((cfg or vconfig.load_config())["b0"])

class UnifiedPipeline:
    """Causal online pipeline.  No GT, scenario tag or dataset name is read.

    Three M1 foreground modes exist and are mutually exclusive:

    * default (``b0=None``): offline cached ``keep_mask`` (paired ablation);
    * ``serial_b0=True``: real B0 on every raw echo of each window;
    * ``incremental_b0=True``: opt-in real B0 only on raw points never seen
      before, with per-stream/per-index flag caching (see ``incremental_b0``).
    """

    def __init__(self, cfg: Dict[str, object], b0=None,
                 incremental_b0: bool = False) -> None:
        self.cfg = cfg
        self.W = int(cfg["window"]["W_ms"])
        self.S = int(cfg["window"]["S_ms"])
        self.tracker = TimeAwareTracker(cfg)
        self.b0 = b0
        self.incremental_b0 = bool(incremental_b0)
        self._incremental = None
        if self.incremental_b0:
            if b0 is None:
                raise ValueError("incremental_b0 requires a B0 Pipeline object")
            self._incremental = IncrementalB0(b0, cfg["m1"]["roi"])
        self.frame_index = 0
        self._prev_sources = None

    @property
    def incremental_cache(self):
        """The incremental B0 cache, or ``None`` when the mode is off."""
        return self._incremental

    def step(self, stream: Dict[str, object], t_out_ns: int,
             serial_b0: bool = False, incremental_b0: Optional[bool] = None,
             ) -> Dict[str, object]:
        incremental = self._incremental
        if incremental_b0 is not None:
            if incremental_b0 and incremental is None:
                raise ValueError("incremental_b0 not enabled on this pipeline")
            if not incremental_b0:
                incremental = None
        if serial_b0 and incremental is not None:
            raise ValueError("serial_b0 and incremental B0 are mutually exclusive")
        t0 = time.perf_counter()
        win = windows.cut_window(stream, t_out_ns, self.W, self.cfg["m1"]["roi"],
                                 b0=self.b0, serial_b0=serial_b0,
                                 incremental=incremental)
        t_m1 = time.perf_counter()
        src = np.asarray(win["source_index"], dtype=np.int64)
        if self._prev_sources is None or len(src) == 0:
            overlap = 0
            new_ratio = 1.0 if len(src) else 0.0
        else:
            overlap = int(np.intersect1d(src, self._prev_sources, assume_unique=False).size)
            new_ratio = float(1.0 - overlap / max(1, len(src)))
        self._prev_sources = src
        dets, obs, diag = detect.run_m2(win, self.cfg, self.tracker.priors())
        t_m2 = time.perf_counter()
        states = self.tracker.update(obs, win["t_meas_ns"], t_out_ns)
        count = self.tracker.online_count(diag["n_clusters"], len(dets))
        t_m3 = time.perf_counter()
        # M1 timing includes cut_window, which includes serial B0 when enabled.
        # Keep processing_ms = M1+M2+M3 only so serial_total = processing + B0
        # never double-counts the frozen B0.  For incremental B0 the subtracted
        # b0_ms is only the time spent on the newly arrived raw points.
        m1_ms = (t_m1 - t0) * 1000.0
        if serial_b0 or incremental is not None:
            m1_ms -= float(win["b0_ms"])
        m2_ms = (t_m2 - t_m1) * 1000.0
        m3_ms = (t_m3 - t_m2) * 1000.0
        processing_ms = m1_ms + m2_ms + m3_ms
        out = {
            "frame_index": self.frame_index,
            "frame_id": f"w{self.frame_index:05d}",
            "timestamp_ns": int(t_out_ns),
            "measurement_time_ns": int(win["t_meas_ns"]),
            "window_start_ns": int(t_out_ns) - self.W * 1_000_000,
            "window_ms": self.W,
            "stride_ms": self.S,
            "n_raw_window_rays": win["n_raw_window_rays"],
            "n_valid_window_rays": win["n_valid_window_rays"],
            "n_foreground": win["n_foreground"],
            "n_new_foreground": int(round(new_ratio * len(src))),
            "new_point_ratio": float(new_ratio),
            "source_overlap_ratio": float(overlap / max(1, len(src))),
            "point_time_median_delay_ms": win["point_time_median_delay_ms"],
            "n_detected": len(dets),
            "n_clusters": count.n_raw_clusters,
            "n_resolved": count.n_resolved_detections,
            "n_confirmed_observed": count.n_confirmed_observed,
            "n_confirmed_predicted": count.n_confirmed_predicted,
            "n_confirmed_total": count.n_confirmed_total,
            "n_group_ambiguous": diag["n_ambiguous"],
            "detections": [{
                "detection_id": d.detection_id,
                "xyz": np.asarray(o.xyz_world, dtype=float).tolist(),
                "n_points": int(d.n_points),
                "split_source": d.split_source,
                "quality": d.quality,
                "evidence_score": float(d.evidence_score),
                "source_candidate_id": int(d.source_candidate_id),
                "source_index": np.asarray(o.source_indices, dtype=np.int64).tolist(),
                "reference_time_ns": int(o.reference_time_ns),
            } for d, o in zip(dets, obs)],
            "tracks": [{
                "track_id": s.track_id,
                "xyz": np.asarray(s.xyz, dtype=float).tolist(),
                "velocity": np.asarray(s.velocity, dtype=float).tolist(),
                "status": s.status,
                "observed": bool(s.observed),
                "hits": int(s.hits),
                "misses": int(s.misses),
                "confidence": float(s.confidence),
                "measurement_time_ns": int(s.measurement_time_ns),
                "last_observed_ns": int(s.last_observed_ns),
                "output_age_ms": float(s.output_age_ms),
                "covariance_xyz": np.asarray(s.covariance, dtype=float).tolist(),
            } for s in states],
            "b0_ms": win["b0_ms"],
            "b0_cache_equal": win["b0_cache_equal"],
            "m1_ms": m1_ms,
            "m2_ms": m2_ms,
            "m3_ms": m3_ms,
            "processing_ms": processing_ms,
            "camera_used": False,
        }
        if incremental is not None:
            out["b0_incremental"] = dict(win["b0_incremental"])
        self.frame_index += 1
        return out
def _nominal_end(stream) -> int:
    if "scan_end_ns" in stream:
        return int(np.asarray(stream["scan_end_ns"]))
    return int(np.asarray(stream["timestamp_ns"]).max())

def run_stream(stream: Dict[str, object], cfg: Dict[str, object],
               serial_b0: bool = False, b0=None,
               incremental_b0: bool = False,
               max_windows: int | None = None) -> List[Dict[str, object]]:
    if serial_b0 and incremental_b0:
        raise ValueError("serial_b0 and incremental_b0 are mutually exclusive")
    real_b0 = bool(serial_b0 or incremental_b0)
    pipe = UnifiedPipeline(cfg, b0=b0 if real_b0 else None,
                           incremental_b0=incremental_b0)
    end = _nominal_end(stream)
    outs = []
    for t in schedule_ns(end, int(cfg["window"]["S_ms"]), int(cfg["window"]["W_ms"])):
        outs.append(pipe.step(stream, int(t), serial_b0=serial_b0))
        if max_windows is not None and len(outs) >= max_windows:
            break
    return outs
