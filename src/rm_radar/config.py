"""Load and validate the single V3.6.1 unified configuration."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

import yaml

from importlib.resources import files
DEFAULT_CONFIG = Path(str(files("rm_radar.resources").joinpath("unified.yaml")))

REQUIRED = ("window", "m1", "m2", "m3")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path: Path | str = DEFAULT_CONFIG) -> Dict[str, object]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("unified config must be a mapping")
    for key in REQUIRED:
        if key not in cfg:
            raise ValueError(f"unified config missing {key}")
    w = cfg["window"]
    if not (0 < int(w["S_ms"]) <= int(w["W_ms"]) <= 300):
        raise ValueError("window must satisfy 0 < S_ms <= W_ms <= 300")
    if int(w["pre_roll_ms"]) < 300:
        raise ValueError("pre_roll_ms must be >= 300 for a common causal start")
    if cfg["camera"].get("enabled", False):
        raise ValueError("V3.6.1 formal metrics require camera.enabled=false")
    if cfg["m2"]["resolver"] != "peak" or cfg["m2"].get("center") != "median":
        raise ValueError("Frozen baseline requires peak resolver and median center")
    b0 = cfg.get("b0")
    if not isinstance(b0, dict):
        raise ValueError("unified config missing b0 mapping")
    mesh = Path(b0["field_mesh"])
    b0["field_mesh"] = str((path.resolve().parent / mesh).resolve()) if not mesh.is_absolute() else str(mesh)
    if b0["max_range_m"] <= 0 or b0["map_distance_m"] < 0:
        raise ValueError("invalid B0 range or map distance")
    cfg["config_path"] = str(path.resolve())
    cfg["config_sha256"] = sha256_file(path)
    return cfg


def window_seconds(cfg: Dict[str, object]) -> tuple[float, float]:
    w = cfg["window"]
    return float(w["W_ms"]) / 1000.0, float(w["S_ms"]) / 1000.0
