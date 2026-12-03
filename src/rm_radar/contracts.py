"""V3.2 online data contracts.  No GT fields are permitted here."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ForegroundFrame:
    timestamp_ns: int
    frame_id: str
    points_world: np.ndarray
    per_point_time_ns: np.ndarray
    source_indices: np.ndarray
    sensor_pose_meta: Dict[str, object] = field(default_factory=dict)
    b0_masks: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        self.points_world = np.asarray(self.points_world, dtype=np.float64)
        self.per_point_time_ns = np.asarray(self.per_point_time_ns, dtype=np.int64)
        self.source_indices = np.asarray(self.source_indices, dtype=np.int64)
        if not (len(self.points_world) == len(self.per_point_time_ns) == len(self.source_indices)):
            raise ValueError("points/time/source length mismatch")
        if not np.isfinite(self.points_world).all():
            raise ValueError("non-finite foreground point")


@dataclass
class AlignedForeground:
    reference_time_ns: int
    points_world: np.ndarray
    per_point_time_ns: np.ndarray
    frame_ids: List[str]
    accumulation_wait_ms: float
    compensation: str = "none"
    valid: bool = True
    notes: str = ""

    def __post_init__(self):
        self.points_world = np.asarray(self.points_world, dtype=np.float64)
        self.per_point_time_ns = np.asarray(self.per_point_time_ns, dtype=np.int64)


@dataclass
class CandidateCluster:
    candidate_id: int
    point_indices: np.ndarray
    centroid_raw: np.ndarray
    n_points: int
    extent_xyz: np.ndarray
    quality_flags: Tuple[str, ...] = ()


@dataclass
class ResolvedDetection:
    detection_id: int
    point_indices: np.ndarray
    split_source: str
    evidence_score: float
    n_points: int
    quality: str = "ok"
    source_candidate_id: int = -1


@dataclass
class SpatialObservation:
    detection_id: int
    xyz_world: np.ndarray
    covariance_3x3: np.ndarray
    visible_geometry: str
    timestamp_ns: int
    quality: str = "ok"
    n_points: int = 0
    appearance: Optional[np.ndarray] = None
    # V3.6.1: causal measurement provenance (source ray indices), used only
    # for overlap diagnostics / optional conservative R scaling.  Never GT.
    source_indices: Optional[np.ndarray] = None
    reference_time_ns: int = 0


@dataclass
class TrackPrior:
    track_id: int
    predicted_xyz: np.ndarray
    predicted_covariance: np.ndarray
    velocity: np.ndarray
    timestamp_ns: int
    status: str
    age: int


@dataclass
class TrackState:
    track_id: int
    timestamp_ns: int
    xyz: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray
    hits: int
    misses: int
    status: str
    last_observed_ns: int
    confidence: float
    # V3.6.1 explicit time semantics: output time vs measurement time.
    observed: bool = True
    measurement_time_ns: int = 0
    output_age_ms: float = 0.0


@dataclass
class OnlineCount:
    n_raw_clusters: int
    n_resolved_detections: int
    n_confirmed_observed: int
    n_confirmed_predicted: int
    n_confirmed_total: int
