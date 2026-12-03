"""JSON output boundary."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import json
from pathlib import Path
def write_json(path: Path, payload: object) -> None:
    """Write UTF-8 JSON, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
