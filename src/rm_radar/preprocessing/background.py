"""Frozen B0: valid echoes farther than 0.02 m from the static map."""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pathlib import Path
from .validity import valid_echoes
from .map_distance import load_scene, unsigned_distance
BASELINE_ID = 'B0_P1_MAP2CM'

class Pipeline:
    def __init__(self, config):
        self.config = config
        self.scene = load_scene(Path(config['field_mesh']))

    def process(self, xyz, xyz_world, valid_mask, distances):
        xyz = np.asarray(xyz)
        world = np.asarray(xyz_world)
        valid = np.asarray(valid_mask, dtype=bool)
        ranges = np.asarray(distances)
        n = len(xyz)
        if xyz.shape != (n, 3) or world.shape != (n, 3) or valid.shape != (n,) or ranges.shape != (n,):
            raise ValueError('Expected xyz/xyz_world [N,3], valid_mask/distances [N]')
        valid = valid_echoes(xyz, world, valid, ranges, self.config['max_range_m'])
        idx = np.flatnonzero(valid)
        map_distance = np.full(n, np.nan, dtype=np.float32)
        background = np.zeros(n, dtype=bool)
        if len(idx):
            map_distance[idx] = unsigned_distance(self.scene, world[idx])
            background[idx] = map_distance[idx] <= self.config['map_distance_m']
        keep = valid & ~background
        # No post-filter exists in the formal baseline.  noise_removed_mask is
        # a compatibility field and is therefore always False.
        indices = np.flatnonzero(keep)
        return dict(xyz=xyz[indices], xyz_world=world[indices], source_index=indices,
                    keep_mask=keep, valid_mask=valid, background_mask=background,
                    noise_removed_mask=valid & ~background & ~keep,
                    map_distance_m=map_distance)
