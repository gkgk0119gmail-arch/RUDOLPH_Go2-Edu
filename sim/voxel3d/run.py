"""OLD (2.5D terrain + clue tour) vs NEW (voxel map + reachability planner + glass detector + per-floor belief) in the box
worlds: same building, same LiDAR beams, same camera, same kinematic robot. CPU only.

    python -m voxel3d.run --kinds glass edge multi --seeds 20 --methods old new --jobs 24 --out results/voxel3d/main.json

OLD = the code that runs on the robot: terrain.TerrainMap -> classes -> rudolph_search.pooled_known -> LiveSearch tour ->
clearance_map.plan (unknown cells allowed at a cost). It has no notion of floors, so a clue's floor is ignored.
Simplifications: exact poses (no drift); one scan per 0.5 s with min_scans 1 for both maps instead of 10 Hz with 3 (the same
evidence per metre walked); point robot with a body radius, 0.6 m/s, 0.3 m/s crouched or on stairs, 1 rad/s turns; it slides along
obstacles its depth camera sees (as the learned nav does) but not along glass; stairs up
to 0.20 m climbed perfectly by both; planning takes no simulated time (its CPU time is reported).
Ends: all people found, a fall, time limit, nothing left to search (5 s), or no movement for 60 s (stuck).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
for p in (HERE.parents[1], HERE.parents[2] / "deploy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from clue import search2d as S2  # noqa: E402
from clue.live import LiveGrid, LiveSearch  # noqa: E402
from voxel3d import lidar, world as W  # noqa: E402

DT, REPLAN, ARRIVE = 0.5, 2.0, 0.5
V_STAND, V_SLOW, W_TURN = 0.6, 0.3, 1.0
CAM_R, CAM_FOV, P_SEE = 4.0, math.radians(90), 0.9


class Old:
    """What the robot runs today (deploy/terrain.py, rudolph_search.py, run_hipan_nav TerrainPlanner)."""

    def __init__(self, w, n_unclued):
        from terrain import TerrainMap

        x, y, z, yaw = w.start
        self.tm = TerrainMap(size_m=80.0, center_xy=(x, y), min_scans=1, carve_every=1, body_h=0.30)
        self.g = LiveGrid(size_m=80.0, center_xy=(x, y))
        self.s = LiveSearch((self.g.n, self.g.n), n_unclued=n_unclued)
        self.trail, self.stuck, self.ter = [], [], None
        self.map_ms, self.plan_ms, self.bumps = [], [], 0

    def scan(self, s, pose, t):
        t0 = time.perf_counter()
        x, y, z, yaw = pose
        self.tm.add_robot(x, y, z + 0.30, yaw)
        self.tm.add_scan_kf(0, (0.0, 0.0, 0.0, 0.0), s["xyz"], s["origin"])
        self.map_ms.append((time.perf_counter() - t0) * 1e3)
        if not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.1:
            self.trail.append((x, y))
        if self.ter is not None:
            self.s.set_pose(self.g.cell(x, y), yaw)
            self.s.look()

    def clue(self, c, pose):
        self.s.add_clue({**c, "utterance": "clue"}, anchor=(tuple(int(v) for v in self.g.cell(pose[0], pose[1])), pose[3]))

    def found(self, v):
        self.s.victim_found(self.g.cell(v[0], v[1]))

    def bump(self, pose):
        pass                                                         # nothing feels a collision today

    def _known(self):
        """rudolph_search.pooled_known + its trail / footprint rule."""
        from clearance_map import BLOCK, CREEP, FREE as TF

        win = self.tm.window()
        cls, _ = self.tm.classes(win)
        x0, y0 = self.tm.x0 + win[2] * 0.1, self.tm.y0 + win[0] * 0.1
        self.ter = (cls, x0, y0, 0.1)
        g = self.g
        rr, cc = np.mgrid[0:g.n, 0:g.n]
        wx, wy = g.world(rr, cc)
        blk, pas = np.zeros(rr.shape, bool), np.zeros(rr.shape, bool)
        h, w = cls.shape
        for dx in (-0.05, 0.05):
            for dy in (-0.05, 0.05):
                i, j = np.floor((wy + dy - y0) / 0.1).astype(int), np.floor((wx + dx - x0) / 0.1).astype(int)
                ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
                v = np.full(rr.shape, -1)
                v[ok] = cls[i[ok], j[ok]]
                blk |= v == BLOCK
                pas |= (v == TF) | (v == CREEP)
        k = np.full(rr.shape, S2.UNK, np.int8)
        k[pas] = S2.FREE
        k[blk] = S2.OCC
        for x, y in self.trail[::3] + self.trail[-1:]:
            r, c = g.cell(x, y)
            sub = k[r - 2:r + 3, c - 2:c + 3]
            sub[sub != S2.OCC] = S2.FREE
        return k

    def plan(self, pose, goal, reached, t):
        from clearance_map import plan

        t0 = time.perf_counter()
        x, y, z, yaw = pose
        self.s.set_map(self._known())
        self.s.set_pose(self.g.cell(x, y), yaw)
        self.stuck = [(c, u) for c, u in self.stuck if u > t]
        tgt, _ = self.s.next_goal(tour=True, turn_s=6.0, exclude=[c for c, _ in self.stuck])
        if tgt is not None and reached and math.hypot(*np.subtract(self.g.world(*tgt), goal[:2])) < 0.6:
            self.stuck.append((tuple(int(v) for v in self.g.cell(goal[0], goal[1])), t + 30.0))
            tgt, _ = self.s.next_goal(tour=True, turn_s=6.0, exclude=[c for c, _ in self.stuck])
        path = None
        if tgt is not None:
            gx, gy = self.g.world(*tgt)
            cls, x0, y0, res = self.ter
            a = (int((y - y0) / res), int((x - x0) / res))
            b = (min(max(int((gy - y0) / res), 0), cls.shape[0] - 1), min(max(int((gx - x0) / res), 0), cls.shape[1] - 1))
            for rr in (0.22, 0.15, 0.10):
                path = plan(cls, a, b, res=res, robot_r=rr, window_m=8.0)
                if path is not None:
                    break
            if path is not None:
                path = np.array([(x0 + (c + 0.5) * res, y0 + (r + 0.5) * res, z) for r, c in path])
            goal = (float(gx), float(gy), z)
        self.plan_ms.append((time.perf_counter() - t0) * 1e3)
        return (None if tgt is None else goal), path


class New:
    def __init__(self, w, n_unclued, glass=True, bump=True, use_floor=True):
        import glass as G
        import voxel_map as V
        from clue.belief3d import Belief3D
        from voxel_planner import VoxelPlanner

        x, y, z, yaw = w.start
        self.m = V.VoxelMap(min_scans=1)
        self.det = G.GlassDetector() if glass else None
        self.use_bump = bump
        self.b = Belief3D((x, y), z, start_floor=w.start_floor, n_unclued=n_unclued, use_floor=use_floor)
        self.p = VoxelPlanner(self.b, arrive=ARRIVE)
        self.map_ms, self.plan_ms, self.bumps = [], [], 0

    def scan(self, s, pose, t):
        t0 = time.perf_counter()
        x, y, z, yaw = pose
        self.m.add_pose(x, y, z)
        if self.det is not None:
            self.det.process(self.m, s["xyz"], s["intensity"], s["ring"], s["az"], s["ret"], s["origin"], z)
        else:
            self.m.add_scan(s["xyz"], s["origin"])
        self.map_ms.append((time.perf_counter() - t0) * 1e3)
        self.b.t = t
        if self.p.L is not None:
            self.p.look(pose)

    def clue(self, c, pose):
        self.b.add_clue(c, pose[0], pose[1], pose[3], int(self.b.levels.floor_of(pose[2])))

    def found(self, v):
        self.b.victim_found(*v)

    def bump(self, pose):
        if self.use_bump:
            self.m.add_bump(*pose)
            self.bumps += 1

    def plan(self, pose, goal, reached, t):
        t0 = time.perf_counter()
        self.p.update_map(self.m, pose)
        g, path = self.p.next_goal(pose, t)
        if g is not None and reached and math.dist(g, goal) < 0.6:
            self.p.reached_unresolved(goal, t)
            g, path = self.p.next_goal(pose, t)
        self.plan_ms.append((time.perf_counter() - t0) * 1e3)
        return g, (path if g is not None else None)


METHODS = {
    "old": lambda w, n: (Old(w, n), "strongest"),
    "new": lambda w, n: (New(w, n), "strongest"),
    "new_dual": lambda w, n: (New(w, n), "dual"),
    "new_last": lambda w, n: (New(w, n), "last"),
    "new_noglass": lambda w, n: (New(w, n, glass=False), "strongest"),          # bump only
    "new_nobump": lambda w, n: (New(w, n, bump=False), "strongest"),            # glass detector only
    "new_flat": lambda w, n: (New(w, n, use_floor=False), "strongest"),         # clue's floor ignored
    "new_noclue": lambda w, n: (New(w, n), "strongest"),
}


class Cam:
    """Ground truth of the head camera: which floor cells / people it can see (glass is transparent)."""

    def __init__(self, w):
        self.w = w
        self.cells = np.concatenate([np.c_[c, np.full(len(c), w.floors[f])] for f, c in w.walk_cells.items()])
        self.cf = np.concatenate([np.full(len(c), f) for f, c in w.walk_cells.items()])
        self.seen = np.zeros(len(self.cells), bool)

    def visible(self, pose, pts, dz=0.25):
        x, y, z, yaw = pose
        o = np.array([x, y, z + 0.35])
        v = pts + np.array([0, 0, dz]) - o
        r = np.hypot(v[:, 0], v[:, 1])
        a = np.angle(np.exp(1j * (np.arctan2(v[:, 1], v[:, 0]) - yaw)))
        ok = (r < CAM_R) & (np.abs(a) <= CAM_FOV / 2) & (np.abs(pts[:, 2] - z) < 1.2)
        i = np.flatnonzero(ok)
        if len(i):
            L = np.linalg.norm(v[i], axis=1)
            t, _, _ = lidar._first_hit(lidar.scenes(self.w)[1], o, v[i] / L[:, None], 10.0)
            ok[i] = t > L - 0.1
        return ok


def episode(kind, seed, method, limit=600.0, n_victims=4, log=False):
    from glass import BumpDetector

    w = W.make_world(kind, seed, n_victims)
    rng = np.random.default_rng([seed, 99])
    clues = w.clues if method != "new_noclue" else []
    A, mode = METHODS[method](w, len(w.victims) - len(clues))
    cam = Cam(w)
    x, y, z, yaw = w.start
    for c in clues:
        A.clue(c, (x, y, z, yaw))
    found = [None] * len(w.victims)
    t, dist, goal, path, ip, tilt = 0.0, 0.0, None, None, 0, 0.0
    hits = dict(glass=0, solid=0)
    fell, end, blocked, decide, none_t, still_t, still_p = None, "limit", False, -1e9, None, 0.0, (x, y)
    bd, event, cov300, traj, goals = BumpDetector(), True, None, [], []
    floors_seen = {w.floor_of(z)}
    while t < limit:
        pose = (x, y, z, yaw)
        tilt += 0.6 * (w.pitch(x, y, z, yaw) - tilt)                   # the trunk follows the ground, smoothed over a step
        s = lidar.scan(w, pose + (tilt,), mode=mode, rng=rng)
        A.scan(s, pose, t)
        vis = cam.visible(pose, cam.cells, 0.05)
        cam.seen |= vis
        for k in np.flatnonzero(cam.visible(pose, np.array(w.victims))):
            if found[k] is None and rng.random() < P_SEE:
                found[k] = t
                A.found(w.victims[k])
                event = True
        if all(f is not None for f in found):
            end = "all found"
            break
        reached = goal is not None and (A.p.arrived(pose, goal) if isinstance(A, New) else
                                        math.hypot(goal[0] - x, goal[1] - y) < ARRIVE and abs(goal[2] - z) < 0.5)
        if goal is None or reached or event or t - decide >= REPLAN - 1e-6:
            decide, event = t, False
            goal, path = A.plan(pose, goal, reached, t)
            ip = 1
            if goal is None:
                none_t = t if none_t is None else none_t
                if t - none_t >= 5.0:
                    end = "nothing left"
                    break
            else:
                none_t = None
                goals.append((round(t, 1),) + tuple(round(float(v), 2) for v in goal))
        # -- walk DT seconds along the path
        left, moved, was_blocked = DT, 0.0, blocked
        blocked = False
        while left > 1e-6 and path is not None and ip < len(path):
            dx, dy = path[ip][0] - x, path[ip][1] - y
            D = math.hypot(dx, dy)
            if D < 0.03:
                ip += 1
                continue
            want = math.atan2(dy, dx)
            e = math.remainder(want - yaw, 2 * math.pi)
            if abs(e) > 0.35:                                          # turn on the spot first
                a = min(abs(e) - 0.2, W_TURN * left)
                yaw += math.copysign(a, e)
                left -= a / W_TURN + 1e-9
                continue
            yaw = want
            st = min(0.05, D)
            nx, ny = x + st * dx / D, y + st * dy / D
            nz = w.support(nx, ny, z)
            if nz is None or nz < z - W.FALL_DZ:
                fell, end = t, "fall"
                x, y = nx, ny
                break
            gap, mat = w.body_clear(nx, ny, nz, r=0.12)
            if gap < W.GAP_CROUCH and mat != W.GLASS:                  # the nav's depth camera: slide along what it sees
                for a in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5):
                    qx, qy = x + st * math.cos(want + a), y + st * math.sin(want + a)
                    qz = w.support(qx, qy, z)
                    if qz is None or qz < z - W.FALL_DZ:
                        continue
                    g2, m2 = w.body_clear(qx, qy, qz, r=0.12)
                    if g2 >= W.GAP_CROUCH:
                        nx, ny, nz, gap, mat = qx, qy, qz, g2, m2
                        break
            if gap < W.GAP_CROUCH:
                blocked = True
                if not was_blocked:
                    hits["glass" if mat == W.GLASS else "solid"] += 1
                break
            slow = gap < W.GAP_STAND or abs(nz - z) > 0.04 or (len(path) > ip and abs(path[ip][2] - z) > 0.06)
            left -= st / (V_SLOW if slow else V_STAND)
            moved += st
            x, y, z = nx, ny, nz
        dist += moved
        t += DT
        if fell is not None:
            break
        contact = bd.update(t, 0.5 if blocked or moved > 0 else 0.0, 0.0, moved / DT, 0.0)
        if contact is not None:
            A.bump((x, y, z, yaw))
            event = True
        floors_seen.add(w.floor_of(z))
        if log:
            traj.append((round(t, 1), round(x, 2), round(y, 2), round(z, 2), round(yaw, 2)))
        if cov300 is None and t >= 300.0:
            cov300 = float(cam.seen.mean())
        if math.hypot(x - still_p[0], y - still_p[1]) > 0.3:
            still_t, still_p = t, (x, y)
        elif t - still_t > 60.0:
            end = "stuck"
            break
    cov = float(cam.seen.mean())
    r = dict(kind=kind, seed=seed, method=method, end=end, t_end=t, fell=fell, hits_glass=hits["glass"],
             hits_solid=hits["solid"], bumps=A.bumps, found=found, n=len(found), victim_floor=w.victim_floor,
             clued=[c["victim"] for c in w.clues], cov=cov, cov300=cov if cov300 is None else cov300,
             cov_floor={int(f): float(cam.seen[cam.cf == f].mean()) for f in np.unique(cam.cf)},
             floors=sorted(int(f) for f in floors_seen), dist=dist, n_goals=len(goals),
             map_ms=[float(np.mean(A.map_ms)), float(np.percentile(A.map_ms, 95))],
             plan_ms=[float(np.mean(A.plan_ms)), float(np.percentile(A.plan_ms, 95))])
    if log:
        r.update(traj=traj, goals=goals)
        r["_agent"], r["_world"] = A, w
    return r


def _job(a):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        return episode(*a)
    except Exception as e:  # noqa: BLE001  (keep the batch, show the case)
        import traceback
        return dict(kind=a[0], seed=a[1], method=a[2], error=repr(e), tb=traceback.format_exc())


def summarize(R, limits):
    out = {}
    for kind in sorted({r["kind"] for r in R}):
        for m in METHODS:
            q = [r for r in R if r["kind"] == kind and r["method"] == m and "error" not in r]
            if not q:
                continue
            L = limits[kind]
            ft = np.array([L if f is None else f for r in q for f in r["found"]])
            cl = np.array([L if r["found"][k] is None else r["found"][k] for r in q for k in r["clued"]])
            f2 = [L if f is None else f for r in q for f, v in zip(r["found"], r["victim_floor"]) if v == 2]
            out[f"{kind}/{m}"] = dict(
                n=len(q), falls=sum(r["fell"] is not None for r in q), glass_runs=sum(r["hits_glass"] > 0 for r in q),
                glass_hits=float(np.mean([r["hits_glass"] for r in q])), solid_hits=float(np.mean([r["hits_solid"] for r in q])),
                stuck=sum(r["end"] == "stuck" for r in q), found=float((ft < L).mean()), t_found=float(ft.mean()),
                t_clued=float(cl.mean()) if len(cl) else None, all_found=sum(r["end"] == "all found" for r in q),
                found_f2=float(np.mean(np.array(f2) < L)) if f2 and kind == "multi" else None,
                t_f2=float(np.mean(f2)) if f2 and kind == "multi" else None,
                cov300=float(np.mean([r["cov300"] for r in q])), cov=float(np.mean([r["cov"] for r in q])),
                dist=float(np.mean([r["dist"] for r in q])), map_ms=float(np.mean([r["map_ms"][0] for r in q])),
                plan_ms=float(np.mean([r["plan_ms"][0] for r in q])),
                plan_p95=float(np.mean([r["plan_ms"][1] for r in q])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["glass", "edge", "multi"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["old", "new"])
    ap.add_argument("--limit", type=float, default=600.0)
    ap.add_argument("--limit_multi", type=float, default=900.0)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from multiprocessing import get_context

    lim = {k: a.limit_multi if k == "multi" else a.limit for k in a.kinds}
    jobs = [(k, s, m, lim[k]) for s in range(a.seed0, a.seed0 + a.seeds) for k in a.kinds for m in a.methods]
    t0 = time.time()
    with get_context("spawn").Pool(a.jobs) as p:
        R = list(p.imap_unordered(_job, jobs, chunksize=1))
    err = [r for r in R if "error" in r]
    for r in err[:3]:
        print(r["kind"], r["seed"], r["method"], r["tb"])
    S = summarize(R, lim)
    for k, v in S.items():
        print(k, {q: (round(x, 2) if isinstance(x, float) else x) for q, x in v.items()})
    print("%d episodes, %d errors, %.0f s" % (len(R), len(err), time.time() - t0))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(limits=lim, summary=S, runs=sorted(R, key=lambda r: (r["kind"], r["method"], r["seed"]))),
                  open(a.out, "w"))


if __name__ == "__main__":
    main()
