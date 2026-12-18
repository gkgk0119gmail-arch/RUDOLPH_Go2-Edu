"""CPU model of the Hesai XT16 on the box worlds (world.py), including what glass does to a LiDAR.

Geometry: 16 rings, elevation -15..+15 deg (2 deg apart), 360 deg azimuth (az_step deg; the real sensor 0.18 deg at
10 Hz), range 0.3-20 m, range noise sigma 2 cm.

Surfaces:
  SOLID  diffuse: intensity = 100 * albedo * (0.4 + 0.6 cos(incidence)) + noise (0-110)
  SIGN   retro-reflective: intensity 200-255 at any incidence < 60 deg (opaque) -- glass-detector false-positive bait
  GLASS  per ray, at the first pane in front of the first opaque hit, incidence theta:
           theta < 6-12 deg  specular spike: a return at the pane, intensity 180-255 (prob. falls from 0.95 to 0 over
                             6..12 deg)
           theta 8-45 deg    weak partial return at the pane (prob. 0.25 -> 0.05), intensity 5-30
           theta 8-35 deg    mirror: with prob. 0.15 the transmitted return is replaced by the reflection
                             (a virtual point behind the pane at the reflected path length)
         everything transmitted continues to the next opaque surface (the "see-through")
Return modes (what the driver publishes per ray):
  "last"       the last return only (behind the pane): the spike is lost when something is behind the glass
  "strongest"  the strongest return (the spike wins; weak pane returns lose to the wall behind)
  "dual"       first + last style: the pane return (ret 0 or 1) AND the return behind it; Hesai dual-return modes
Output: dict of arrays x y z (map frame), intensity, ring, az (index), ret, range, plus "truth" = material / virtual
flags for scoring the glass detector.
"""
from __future__ import annotations

import math

import numpy as np

from .world import GLASS, SIGN, SOLID

ELEV = np.radians(np.arange(-15, 16, 2.0))


def _rays(az_step, yaw, pitch=0.0):
    """pitch > 0: nose up (on stairs / ramps the body follows the slope, and the beams with it)."""
    az = np.radians(np.arange(0.0, 360.0, az_step))
    E, A = np.meshgrid(ELEV, az, indexing="ij")                     # [16, n_az]
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    cp, sp, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    d = d @ (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])).T
    ring = np.repeat(np.arange(16), len(az))
    azi = np.tile(np.arange(len(az)), 16)
    return d, ring, azi


_BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                   [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def _scene(B):
    """Open3D (Embree) ray-casting scene of boxes B [M, 6] (sim only). -> (scene, triangle -> box index)."""
    import open3d as o3d

    sc = o3d.t.geometry.RaycastingScene()
    if len(B) == 0:
        return sc, np.zeros(0, int)
    c = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])         # corner bits (x, y, z)
    V = np.where(c[None, :, :] == 0, B[:, None, :3], B[:, None, 3:]).reshape(-1, 3)
    F = (_BOX_F[None] + 8 * np.arange(len(B))[:, None, None]).reshape(-1, 3)
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc, np.repeat(np.arange(len(B)), 12)


def _first_hit(sc_tri, o, d, max_r):
    """-> t (inf: none), box index (-1), |cos incidence|."""
    import open3d as o3d

    sc, tri = sc_tri
    n = len(d)
    if len(tri) == 0:
        return np.full(n, np.inf), np.full(n, -1), np.ones(n)
    O = np.broadcast_to(o, d.shape) if o.ndim == 1 else o
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([O, d], 1).astype(np.float32)))
    t = r["t_hit"].numpy().astype(float)
    pid = r["primitive_ids"].numpy().astype(np.int64)
    nrm = r["primitive_normals"].numpy()
    ok = np.isfinite(t) & (t < max_r)
    t = np.where(ok, t, np.inf)
    box = np.where(ok, tri[np.clip(pid, 0, len(tri) - 1)], -1)
    cos = np.abs((nrm * d).sum(1))
    return t, box, cos


def scenes(world):
    """Cached opaque / glass scenes of a world."""
    if getattr(world, "_scenes", None) is None:
        op = np.flatnonzero(world.mat != GLASS)
        gl = np.flatnonzero(world.mat == GLASS)
        world._scenes = (op, _scene(world.boxes[op]), gl, _scene(world.boxes[gl]))
    return world._scenes


def scan(world, pose, az_step=0.36, mode="dual", max_r=20.0, rng=None, h_sensor=0.45):
    """pose = (x, y, z_feet, yaw[, pitch]): sensor at z_feet + h_sensor."""
    rng = np.random.default_rng() if rng is None else rng
    x, y, zf, yaw = pose[:4]
    o = np.array([x, y, zf + h_sensor])
    d, ring, azi = _rays(az_step, yaw, pose[4] if len(pose) > 4 else 0.0)
    M, alb = world.mat, world.albedo
    op, sc_o, gl, sc_g = scenes(world)
    t_o, j_o, cos_o = _first_hit(sc_o, o, d, max_r)
    t_g, j_g, cos_g = _first_hit(sc_g, o, d, max_r)
    io = np.where(j_o >= 0, op[np.maximum(j_o, 0)] if len(op) else -1, -1)
    ig = np.where(j_g >= 0, gl[np.maximum(j_g, 0)] if len(gl) else -1, -1)
    has_o = np.isfinite(t_o)
    has_g = np.isfinite(t_g) & (t_g < t_o)
    th_g = np.degrees(np.arccos(np.clip(cos_g, 0, 1)))
    # opaque return
    I_o = np.where(M[np.maximum(io, 0)] == SIGN, np.where(cos_o > 0.5, rng.uniform(200, 255, len(d)), 60.0),
                   100 * alb[np.maximum(io, 0)] * (0.4 + 0.6 * cos_o) + rng.normal(0, 4, len(d)))
    I_o = np.clip(I_o, 1, 255)
    # glass behaviour
    u = rng.random(len(d))
    p_spike = np.clip((12.0 - th_g) / 6.0, 0, 1) * 0.95
    spike = has_g & (u < p_spike)
    p_weak = np.where((th_g >= 8) & (th_g <= 45), 0.25 - 0.2 * (th_g - 8) / 37, 0.0)
    weak = has_g & ~spike & (rng.random(len(d)) < p_weak)
    I_g = np.where(spike, rng.uniform(180, 255, len(d)), rng.uniform(5, 30, len(d)))
    # mirror: transmitted return replaced by the reflected path
    mirror = has_g & (th_g >= 8) & (th_g <= 35) & (rng.random(len(d)) < 0.15)
    t_far = t_o.copy()
    virt = np.zeros(len(d), bool)
    if mirror.any():
        mi = np.flatnonzero(mirror)
        import open3d as o3d
        r = sc_g[0].cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(o, d[mi].shape), d[mi]], 1).astype(np.float32)))
        n = r["primitive_normals"].numpy().astype(float)
        dm = d[mi] - 2 * (d[mi] * n).sum(1, keepdims=True) * n
        pm = o[None] + t_g[mi, None] * d[mi] + dm * 1e-3
        t_r, _, _ = _first_hit(sc_o, pm, dm, max_r)
        ok = np.isfinite(t_r)
        t_far[mi[ok]] = t_g[mi[ok]] + t_r[ok]
        virt[mi[ok]] = True
        has_o[mi[ok]] = True
    # returns per mode
    out = []
    def put(sel, t, I, ret, mat, v):
        s = np.flatnonzero(sel)
        if len(s) == 0:
            return
        tt = t[s] + rng.normal(0, 0.02, len(s))
        p = o[None] + tt[:, None] * d[s]
        out.append(dict(xyz=p, intensity=I[s], ring=ring[s], az=azi[s], ret=np.full(len(s), ret), range=tt,
                        mat=np.full(len(s), mat) if np.isscalar(mat) else mat[s], virt=v[s]))
    behind = has_o & (t_far > 0.3) & (t_far < max_r)
    pane = (spike | weak) & (t_g > 0.3)
    mat_o = np.where(io >= 0, M[np.maximum(io, 0)], SOLID)
    nov = np.zeros(len(d), bool)
    if mode == "last":
        put(behind, t_far, I_o, 0, mat_o, virt)
        put(pane & ~behind, t_g, I_g, 0, GLASS, nov)
    elif mode == "strongest":
        pane_wins = pane & (~behind | (I_g > I_o))
        put(pane_wins, t_g, I_g, 0, GLASS, nov)
        put(behind & ~pane_wins, t_far, I_o, 0, mat_o, virt)
    else:   # dual: strongest (0) + last (1)
        pane_wins = pane & (~behind | (I_g > I_o))
        put(pane_wins, t_g, I_g, 0, GLASS, nov)                     # strongest = pane
        put(behind & ~pane_wins, t_far, I_o, 0, mat_o, virt)        # strongest = behind (single return)
        put(behind & pane & ~pane_wins, t_g, I_g, 1, GLASS, nov)    # weak pane: second return
        put(behind & pane_wins, t_far, I_o, 1, mat_o, virt)         # spike: the last return behind it
    if not out:
        z = np.zeros(0)
        return dict(xyz=np.zeros((0, 3)), intensity=z, ring=z.astype(int), az=z.astype(int), ret=z.astype(int),
                    range=z, mat=z.astype(int), virt=z.astype(bool), origin=o)
    r = {k: np.concatenate([q[k] for q in out]) for k in out[0]}
    r["origin"] = o
    return r
