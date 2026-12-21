"""Straight stair flights between two side walls: narrow building staircases.

Real Go2 2026-12-21 (walker v13c): on a narrow ~16.5 cm staircase with walls the robot turned diagonally across the flight,
a side step met the wall and it rolled over. The training stairs so far were open pyramids, where a diagonal line is as good
as a straight one. This tile is a corridor along the tile's x axis, ``width`` wide, with a landing in the middle:

  * ``inverted=False`` (ridge): the landing is the top, flights go DOWN towards both tile ends (robot starts on top)
  * ``inverted=True`` (valley): the landing is the bottom, flights go UP towards both tile ends

Both flights continue into the neighbouring tile at z = 0 (next difficulty row, same column = same kind). Outside the
walls the ground is flat at z = 0. Tread and width are drawn per tile; riser grows with difficulty.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

import numpy as np

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def _box(x0, x1, y0, y1, z0, z1):
    import trimesh  # lazily: importing it before the simulator starts crashed Kit's startup fork (openblas threads)

    return trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0),
                                trimesh.transformations.translation_matrix(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))


def corridor_geometry(difficulty: float, cfg) -> dict:
    """Numbers of one tile (also used by the eval): riser, tread, width, steps per flight, landing height."""
    h = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    tw = float(np.random.uniform(*cfg.tread_range))
    w = float(np.random.uniform(*cfg.width_range))
    n = int((cfg.size[0] - 2 * cfg.border_width - cfg.platform_width) // (2 * tw))
    s = -1.0 if cfg.inverted else 1.0
    return dict(h=h, tw=tw, w=w, n=n, s=s, land=s * (n + 1) * h)


def stair_corridor_terrain(difficulty: float, cfg: StairCorridorTerrainCfg) -> tuple[list, np.ndarray]:
    g = corridor_geometry(difficulty, cfg)
    h, tw, w, n, s, land = g["h"], g["tw"], g["w"], g["n"], g["s"], g["land"]
    L, W = cfg.size
    b = cfg.border_width
    zmin = min(0.0, land) - 0.5
    zmax = max(0.0, land) + cfg.wall_height
    y0, y1 = W / 2 - w / 2, W / 2 + w / 2
    m = [_box(0.0, b, y0, y1, zmin, 0.0), _box(L - b, L, y0, y1, zmin, 0.0)]  # tile ends at z = 0
    for k in range(n):  # step k counted from the tile end: top at s * (k + 1) * h
        xa, xb = b + k * tw, b + (k + 1) * tw
        m += [_box(xa, xb, y0, y1, zmin, s * (k + 1) * h), _box(L - xb, L - xa, y0, y1, zmin, s * (k + 1) * h)]
    m.append(_box(b + n * tw, L - b - n * tw, y0, y1, zmin, land))  # landing
    t = cfg.wall_thickness
    m += [_box(0.0, L, y0 - t, y0, zmin, zmax), _box(0.0, L, y1, y1 + t, zmin, zmax)]  # side walls
    m += [_box(0.0, L, 0.0, y0 - t, zmin, 0.0), _box(0.0, L, y1 + t, W, zmin, 0.0)]  # flat ground outside
    return m, np.array([L / 2, W / 2, land])


@configclass
class StairCorridorTerrainCfg(SubTerrainBaseCfg):
    function: Callable = stair_corridor_terrain
    step_height_range: tuple[float, float] = MISSING
    tread_range: tuple[float, float] = (0.26, 0.31)
    width_range: tuple[float, float] = (0.75, 1.4)
    platform_width: float = 1.5  # landing length along the corridor
    border_width: float = 0.5
    wall_height: float = 0.6  # above the highest floor of the tile
    wall_thickness: float = 0.2
    inverted: bool = False  # True: valley (start at the bottom, climb)
