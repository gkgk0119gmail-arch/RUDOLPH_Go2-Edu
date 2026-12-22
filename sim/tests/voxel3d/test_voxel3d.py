"""Voxel map, glass detector, per-floor belief and planner on small scenes (python -m pytest tests/voxel3d, CPU)."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SIM = Path(__file__).resolve().parents[2]
for p in (SIM, SIM.parent / "deploy"):
    sys.path.insert(0, str(p))
pytest.importorskip("open3d")

import glass as G  # noqa: E402
import voxel_map as V  # noqa: E402
from clue.belief3d import Belief3D, Levels  # noqa: E402
from voxel3d import lidar, world as W  # noqa: E402
from voxel_planner import VoxelPlanner, tour_dp  # noqa: E402


def box_world(boxes, mats, start=(2.0, 3.0, 0.0, 0.0), floor=1):
    return W.World(np.array(boxes, float), np.array(mats), np.full(len(mats), 0.5), start, floor, [], [], [])


ROOM = [(0, 0, -0.2, 10, 6, 0), (0, -.1, 0, 10, 0, 2.5), (0, 6, 0, 10, 6.1, 2.5), (-.1, 0, 0, 0, 6, 2.5),
        (10, 0, 0, 10.1, 6, 2.5)]


def drive(w, xs, y=3.0, z=0.0, det=None, mode="strongest", kf=False, seed=0):
    m, rng = V.VoxelMap(min_scans=1), np.random.default_rng(seed)
    for n, x in enumerate(xs):
        s = lidar.scan(w, (x, y, z, 0.0), mode=mode, rng=rng)
        m.add_pose(x, y, z)
        k = (n // 4, (xs[n // 4 * 4], y, z, 0.0)) if kf else (None, None)
        if det is None:
            m.add_scan(s["xyz"], s["origin"], *k)
        else:
            det.process(m, s["xyz"], s["intensity"], s["ring"], s["az"], s["ret"], s["origin"], z, *k)
    return m


def reach(L, x, y, z):
    from scipy.sparse.csgraph import dijkstra
    n = L.nearest_node(x, y, z)
    assert n >= 0
    return L.node_xyz()[np.isfinite(dijkstra(L.G, indices=n))]


def test_edge_is_not_reachable():
    """A slab that ends at x = 6 with nothing behind: no reachable cell centre beyond the edge."""
    w = box_world([(0, 0, 2.8, 6, 6, 3.0), (-9, -9, -.2, 20, 15, 0)], [0, 0])
    L = drive(w, np.arange(2, 5.6, 0.3), z=3.0).layer()
    p = reach(L, 5.0, 3.0, 3.0)
    assert len(p) > 200 and p[:, 0].max() < 6.0 and p[:, 2].min() > 2.8


def test_crawl_gap_is_creep_and_low_gap_blocks():
    for gap, cls in ((0.42, V.CREEP), (0.20, V.BLOCK)):
        w = box_world(ROOM + [(5, 0, gap, 5.4, 6, gap + 0.4)], [0] * 6)
        L = drive(w, np.arange(2, 4.2, 0.3)).layer()
        i, j = L.col(5.2, 3.0)
        c = [int(L.cls[l, i, j]) for l in range(4) if L.zi[l, i, j] >= 0 and abs((L.zi[l, i, j] + L.org[2] + 1) * .05) < .11]
        assert c and c[0] == cls


def test_stairs_join_two_floors():
    n, h, t = 10, 0.16, 0.30
    st = [(5 + i * t, 2, -.05, 5 + (i + 1) * t, 4, (i + 1) * h) for i in range(n)]
    top = n * h
    w = box_world([(0, 0, -0.2, 14, 6, 0)] + st + [(5 + n * t, 0, top - .2, 14, 6, top)], [0] * (n + 2))
    m, rng, z = V.VoxelMap(min_scans=1), np.random.default_rng(0), 0.0
    for x in np.arange(2, 10, 0.2):
        z = w.support(x, 3.0, z)
        s = lidar.scan(w, (x, 3.0, z, 0.0), rng=rng)
        m.add_scan(s["xyz"], s["origin"])
        m.add_pose(x, 3.0, z)
    p = reach(m.layer(), 2.0, 3.0, 0.0)
    assert p[:, 2].max() > top - 0.1


def test_glass_found_sign_ignored():
    pane = (6, 0, 0, 6.02, 6, 2.5)
    sign = (3.0, 5.98, 0.3, 3.6, 5.99, 1.8)
    w = box_world(ROOM + [pane, sign], [0] * 5 + [W.GLASS, W.SIGN])
    det = G.GlassDetector()
    m = drive(w, np.arange(2, 4.5, 0.3), det=det)
    p, g = m.occupied_points()
    assert g.sum() > 20 and (np.abs(p[g][:, 0] - 6.0) < 0.15).all()
    L = m.layer()                    # only what faced the robot is known to be glass: nothing to walk through there
    i, _ = L.col(6.01, 3.0)
    for y in np.arange(2.5, 3.6, 0.2):
        assert (L.nid[:, i, L.col(6.01, y)[1]] < 0).all()


def test_open_door_beside_glass_stays_open():
    w = box_world(ROOM + [(6, 0, 0, 6.02, 2.4, 2.5), (6, 3.6, 0, 6.02, 6, 2.5)], [0] * 5 + [W.GLASS] * 2)
    m = drive(w, np.arange(2, 5.6, 0.3), det=G.GlassDetector(), mode="dual")
    assert reach(m.layer(), 4.0, 3.0, 0.0)[:, 0].max() > 7.0


def test_bump_detector_and_mark():
    b = G.BumpDetector()
    assert all(b.update(t, 0.5, 0, 0.35, 0) is None for t in np.arange(0, 3, 0.1))      # 0.7 x command is normal
    hit = [b.update(t, 0.5, 0, 0.02, 0) for t in np.arange(3, 4, 0.1)]
    assert sum(h is not None for h in hit) == 1
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(2, 4.1, 0.3))
    assert reach(m.layer(), 4, 3, 0)[:, 0].max() > 8
    m.add_bump(4, 3, 0, 0)
    s = lidar.scan(w, (4, 3, 0, 0))
    m.add_scan(s["xyz"], s["origin"])                                # carving does not clear it
    i, j = m.layer().col(4.5, 3)
    assert m.layer().occ[i, j].sum() >= 8

    assert m.clear_bumps() > 0 and m.clear_bumps() == 0                # forgotten (exploration looked done)
    assert m.layer().occ[i, j].sum() < 8
    assert reach(m.layer(), 4, 3, 0)[:, 0].max() > 8                   # the way is open again


def test_loop_closure_rebuild():
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(2, 8, 0.3), kf=True)
    before = {tuple(v) for v in np.round(m.occupied_points()[0], 2)}
    poses = {k: e["pose"] for k, e in m.kf.items()}
    assert not m.maybe_rebuild(poses)
    assert m.maybe_rebuild({k: (p[0] + 1.0, p[1], p[2], p[3]) for k, p in poses.items()})
    after = {tuple(v) for v in np.round(m.occupied_points()[0] - [1.0, 0, 0], 2)}
    assert len(before & after) > 0.8 * len(before)


def test_vertical_lock():
    w = box_world(ROOM, [0] * 5)
    m, rng = drive(w, np.arange(2, 6, 0.3)), np.random.default_rng(1)
    L, lock = m.layer(), V.VerticalLock()
    for _ in range(20):
        s = lidar.scan(w, (4, 3, 0, 0), rng=rng)
        lock.correct(L, s["xyz"] + [0, 0, 0.06 + lock.off], 4, 3, 0.06 + lock.off)
    assert abs(0.06 + lock.off) < 0.04           # heights in the map are 0.05 m voxels


def test_tour_dp_is_optimal():
    rng = np.random.default_rng(0)
    for _ in range(10):
        n = 5
        st, T, w = rng.uniform(1, 20, n), rng.uniform(1, 20, (n, n)), rng.uniform(0, 1, n)

        def cost(q):
            t, J = st[q[0]], w[q[0]] * st[q[0]]
            for a, b in zip(q[:-1], q[1:]):
                t += T[a, b]
                J += w[b] * t
            return J
        seq, c = tour_dp(st, T, w)
        assert abs(cost(seq) - c) < 1e-9 and abs(c - min(map(cost, itertools.permutations(range(n))))) < 1e-9


def test_levels_and_floor_clues():
    lv = Levels(0.0, start_floor=2)
    assert lv.update(np.full(200, 0.5)) == [] and lv.update(np.full(200, 3.1)) == [3] and lv.update(np.full(200, -2.9)) == [1]
    assert list(lv.floor_of([0.2, 1.4, 1.8, -2.0])) == [2, 2, 3, 1]
    b = Belief3D((0, 0), 0.0, start_floor=1)
    c = dict(direction_deg=0, distance_m=10.0, certainty="high", count=1)
    k = b.add_clue({**c, "floor_rel": 1}, 0, 0, 0.0, 1)
    assert b.clues[k]["target_floor"] == 2 and b.pools()[0][1:] == (0.9, 2)
    assert abs(b.beliefs()[0][1].sum() - 0.1) < 1e-6                  # the rest of the mass waits in the pool
    b.levels.add(3.0)
    b.sync_floors()
    m = b.beliefs()[0][1]
    assert b.pools() == [] and m[1].sum() > 0.85
    ij = np.argwhere(m[1] > m[1].max() * 0.5).mean(0)
    assert abs((ij[0] + b.g0[0]) * 0.2 - 10) < 2 and abs((ij[1] + b.g0[1]) * 0.2) < 1       # 10 m ahead (+x)
    flat = Belief3D((0, 0), 0.0, use_floor=False)
    flat.add_clue({**c, "floor": 2}, 0, 0, 0.0, 1)
    assert flat.pools() == []


def test_spread_only_through_stairs():
    b = Belief3D((0, 0), 0.0, size_m=12.0)
    b.levels.add(3.0)
    b.sync_floors()
    b.add_clue(dict(direction_deg=0, distance_m=3.0, floor=1, certainty="high"), 0, 0, 0.0, 1)
    b.spread(1.0, 0.0)
    m0 = b.post[0][1].sum()
    b.spread(60.0, 0.1)
    assert abs(b.post[0][1].sum() - m0) < 1e-9 and abs(b.post[0].sum() - 1) < 1e-9
    i, j = np.unravel_index(b.post[0][0].argmax(), b.post[0][0].shape)
    for _ in range(50):
        b.spread(1.0, 0.1, links=[((0, i, j), (1, i, j))])
    assert b.post[0][1].sum() > m0 + 1e-4 and abs(b.post[0].sum() - 1) < 1e-9


def test_goal_is_never_behind_recognised_glass():
    """Once the robot has passed along the pane, all of it is marked and nothing behind it is a goal. (Before that the
    floor behind is seen through the glass and counts as reachable: the map alone does not stop the robot.)"""
    pane = (6, 0, 0, 6.02, 6, 2.5)
    w = box_world(ROOM + [pane], [0] * 5 + [W.GLASS])
    m, det, rng = V.VoxelMap(min_scans=1), G.GlassDetector(), np.random.default_rng(0)
    for y in np.r_[np.arange(0.6, 5.5, 0.15), np.arange(5.4, 3.0, -0.15)]:
        s = lidar.scan(w, (4.7, y, 0.0, 0.0), mode="strongest", rng=rng)
        m.add_pose(4.7, y, 0.0)
        det.process(m, s["xyz"], s["intensity"], s["ring"], s["az"], s["ret"], s["origin"], 0.0)
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    P.update_map(m, (4.7, 3, 0, 0))
    g, path = P.next_goal((4.7, 3, 0, 0), 0.0)
    assert g is not None and path[:, 0].max() < 6.0
    assert math.hypot(path[0][0] - 4.7, path[0][1] - 3) < 0.6


def test_landing_is_reached_while_climbing():
    """Climbing with the body pitched, the landing is joined before the robot stands on it; a shaft there is not."""
    n, h, t = 12, 0.16, 0.30
    st = [(5 + i * t, 2, -.05, 5 + (i + 1) * t, 4, (i + 1) * h) for i in range(n)]
    top, xe = n * h, 5 + n * t
    for slab in (True, False):
        B = [(0, 0, -0.2, 16, 6, 0)] + st + ([(xe, 0, top - .15, 16, 6, top)] if slab else [])
        w = box_world(B, [0] * len(B))
        m, rng, z = V.VoxelMap(min_scans=1), np.random.default_rng(0), 0.0
        for x in np.arange(15, 2, -0.3):             # the robot came past below: it knows the underside of the slab
            s = lidar.scan(w, (x, 1.0, 0.0, 0.0), rng=rng)
            m.add_scan(s["xyz"], s["origin"])
        for x in np.arange(2, xe - 0.2, 0.15):
            z = w.support(x, 3.0, z)
            s = lidar.scan(w, (x, 3.0, z, 0.0, w.pitch(x, 3.0, z, 0.0)), rng=rng)
            m.add_pose(x, 3.0, z)
            m.add_scan(s["xyz"], s["origin"])
        p = reach(m.layer(), x, 3.0, z)
        far = p[(p[:, 0] > xe + 0.2) & (p[:, 2] > top - 0.3)]
        assert (len(far) > 5) == slab


def test_rebuilt_beams_give_no_false_panes():
    """Two neighbouring beams in one angle bin at a corner are no dual return (dual=False, as in voxel_node.py)."""
    w = box_world(ROOM + [(5, 2, 0, 5.4, 2.4, 2.0), (6, 3.5, 0, 6.3, 3.8, 2.0)], [0] * 7)
    rng = np.random.default_rng(0)
    n = {}
    for dual in (True, False):
        det = G.GlassDetector(dual=dual)
        for x in np.arange(2, 4, 0.1):
            s = lidar.scan(w, (x, 3.0, 0.0, 0.0), az_step=0.18, mode="strongest", rng=rng)
            det.detect(s["xyz"], s["intensity"], s["ring"], s["az"] // 2, s["ret"], s["origin"], 0.0)
        n[dual] = len(det.panes)
    assert n[False] == 0


def test_no_way_down_the_side_of_a_stair_or_stage():
    """Noise on the side face must not become a step half way down (0.33 m: two stair steps; 0.45 m: a stage)."""
    for h, boxes in ((0.33, [(4, 2, 0, 4.3, 4, .165), (4.3, 2, 0, 7, 4, .33)]),
                     (0.45, [(3.1, 2, 0, 3.4, 4, .15), (3.4, 2, 0, 3.7, 4, .30), (3.7, 2, 0, 7, 4, .45)])):
        w = box_world(ROOM + boxes, [0] * (5 + len(boxes)))
        for seed in (1, 3, 5):
            m, rng = V.VoxelMap(min_scans=1), np.random.default_rng(seed)
            for y in (1.0, 5.0):
                for x in np.arange(1.5, 8.5, 0.35):
                    s = lidar.scan(w, (x, y, 0.0, 0.0), rng=rng)
                    m.add_pose(x, y, 0.0)
                    m.add_scan(s["xyz"], s["origin"])
            z = 0.0
            for x in np.arange(1.5, 6, 0.2):
                z = w.support(x, 3.0, z)
                s = lidar.scan(w, (x, 3.0, z, 0.0, w.pitch(x, 3.0, z, 0.0)), rng=rng)
                m.add_scan(s["xyz"], s["origin"])
            L = m.layer()
            p = L.node_xyz()
            a, b = p[L.e_src], p[L.e_dst]
            # everything that can be reached from the top without using the steps (x > 4.6)
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import dijkstra
            k = (a[:, 0] > 4.6) & (b[:, 0] > 4.6)
            G = coo_matrix((np.ones(k.sum()), (L.e_src[k], L.e_dst[k])), shape=(L.N, L.N)).tocsr()
            n = L.nearest_node(5.7, 3.0, h)
            assert n >= 0
            q = p[np.isfinite(dijkstra(G, indices=n))]
            assert len(q) > 40 and q[:, 2].min() > h - 0.12, (h, seed)


def test_corner_of_ramp_and_stage_is_rim():
    """Where a ramp (x < 5) meets a wider stage, no standable cell centre hangs over the corner."""
    n, d = 16, 0.12
    for off in (0.0, 0.05, 0.11, 0.15):
        ramp = [(4, 1 + off + i * d, 0, 5, 1 + off + (i + 1) * d, (i + 1) * 0.035) for i in range(n)]
        y1 = 1 + off + n * d
        w = box_world([(0, 0, -0.2, 10, 8, 0)] + ramp + [(2, y1, 0, 8, 7, n * 0.035)], [0] * (n + 2))
        m, rng = V.VoxelMap(min_scans=1), np.random.default_rng(0)
        for x, y, yaw in [(4.5, q, math.pi / 2) for q in np.arange(0.4, 4.6, 0.15)] + [(6.5, q, 1.6) for q in np.arange(.5, 2, .2)]:
            z = w.support(x, y, 0.6)
            s = lidar.scan(w, (x, y, z, yaw, w.pitch(x, y, z, yaw)), rng=rng)
            m.add_scan(s["xyz"], s["origin"])
            if x < 5:
                m.add_pose(x, y, z)
        p = m.layer().node_xyz()
        up = p[(p[:, 2] > 0.4) & (p[:, 0] > 2) & (p[:, 0] < 8)]
        bad = [q for q in up if w.support(q[0], q[1], q[2] + 0.1) < q[2] - 0.3]
        assert len(up) > 100 and not bad, (off, np.round(bad, 2))


def test_given_up_goal_and_goals_behind_it_are_skipped():
    """12-21 hallway run: the robot walked at one goal between chairs for 190 s and came back to it 7 times. A given-up
    goal, and goals whose path runs through it, stay out for fail_s (twice as long the second time)."""
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(1.0, 3.2, 0.2))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    pose = (3.0, 3.0, 0.0, 0.0)
    P.update_map(m, pose)
    g1, _ = P.next_goal(pose, 0.0)
    assert g1 is not None
    assert P.give_up(g1, 0.0) == P.fail_s
    g2, path = P.next_goal(pose, 1.0)
    assert g2 is not None and math.hypot(g2[0] - g1[0], g2[1] - g1[1]) >= P.fail_r
    far = np.hypot(path[:, 0] - pose[0], path[:, 1] - pose[1]) > 1.2
    assert (np.hypot(path[far, 0] - g1[0], path[far, 1] - g1[1]) >= 0.6 * P.fail_r).all()
    assert P.forgive() == 1 and P.failed == []                        # nothing reachable: try it again
    g3, _ = P.next_goal(pose, 3.0)
    assert g3 is not None
    P.dead_after = 3
    assert P.give_up(g1, 4.0) == 2 * P.fail_s                       # same place again: twice as long
    assert math.isinf(P.give_up(g1, 6.0))                             # the history stays: dead_after-th time = never again


def test_goal_is_held_while_the_robot_walks_to_it():
    """The goal stays put (within hold_r) as the robot walks toward it, instead of following the cluster's nearest node."""
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(1.0, 3.2, 0.2))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    pose = (2.0, 3.0, 0.0, 0.0)
    P.update_map(m, pose)
    g1, path = P.next_goal(pose, 0.0)
    for k in (2, 4, 6):
        q = path[min(k, len(path) - 1)]
        pose = (float(q[0]), float(q[1]), 0.0, math.atan2(g1[1] - q[1], g1[0] - q[0]))
        g, path2 = P.next_goal(pose, float(k))
        assert math.hypot(g[0] - g1[0], g[1] - g1[1]) < P.hold_r


def test_mirror_mask_floor_vs_hole():
    """Glossy floor (NX 12-21 basement): a return below the floor whose ray crosses floor already hit is a reflection;
    one over a hole within r_keep is a real drop; farther out it is left unknown."""
    M = V.VoxelMap(min_scans=1)
    s = np.array([0.0, 0.0, 0.45])
    xs, ys = np.meshgrid(np.arange(0.4, 2.6, 0.05), np.arange(-0.5, 0.5, 0.05))
    floor = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, -0.02)]
    floor = floor[~((floor[:, 0] > 1.5) & (floor[:, 0] < 2.0) & (floor[:, 1] > 0.0))]      # a hole at x 1.5-2, y > 0
    M.add_scan(floor, s)

    def below(cx, cy, depth=0.6):
        """a point `depth` under the floor whose ray crosses the floor at (cx, cy)"""
        t = (s[2] + depth) / s[2]
        return s + t * (np.array([cx, cy, 0.0]) - s)
    pts = np.array([below(1.0, -0.2), below(2.2, -0.3), below(1.75, 0.25), below(5.0, 0.0), [1.0, 0.0, -0.05]])
    m = M.mirror_mask(pts, s, 0.0)
    assert m.tolist() == [True, True, False, True, False]   # mirror, mirror, hole kept, far left out, floor noise kept


def test_room_explored_then_done_and_path_home():
    """A room driven through and looked at all round has no goal worth a trip left ('exploration complete'), and the
    path back to the start runs on the motion graph and ends near it."""
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(1.0, 9.2, 0.2))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    P.look_r360 = 6.0                                            # the whole room seen (closed walls, 10 x 6 m)
    for x in np.arange(1.0, 9.2, 0.5):
        for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            pose = (float(x), 3.0, 0.0, yaw)
            P.update_map(m, pose)
            P.look(pose)
    g, _ = P.next_goal((9.0, 3.0, 0.0, 0.0), 0.0)
    assert g is None, (g, P.info)
    g, path = P.path_to((9.0, 3.0, 0.0, math.pi), (1.0, 3.0, 0.0))
    assert g is not None and math.hypot(g[0] - 1.0, g[1] - 3.0) < 0.5 and len(path) > 10


def test_goal_given_up_twice_is_never_chosen_again():
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(2, 6, 0.3))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    pose = (2.0, 3.0, 0.0, 0.0)
    P.update_map(m, pose)
    g, _ = P.next_goal(pose, 0.0)
    assert g is not None
    t = 0.0
    for k in range(2):                                               # given up there twice, forgiven in between
        dur = P.give_up(tuple(g), t)
        assert math.isinf(dur) == (k == 1)
        P.forgive()
        t += 1.0
    assert P.dead and not P.failed
    g2, _ = P.next_goal(pose, t)
    assert g2 is None or np.hypot(g2[0] - g[0], g2[1] - g[1]) >= P.fail_r


def test_spot_reached_twice_and_still_open_is_never_chosen_again():
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(2, 6, 0.3))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    pose = (2.0, 3.0, 0.0, 0.0)
    P.update_map(m, pose)
    g, _ = P.next_goal(pose, 0.0)
    assert g is not None
    P.note_arrival(g)
    P.note_arrival(g)                                                # same goal: counted once
    g2, _ = P.next_goal(pose, 1.0)
    assert g2 is not None and np.hypot(g2[0] - g[0], g2[1] - g[1]) < 1.0   # once: still worth going
    P.note_arrival(tuple(np.add(g, (0.0, 0.4, 0.0))))                # stood there again (another goal instance)
    g3, _ = P.next_goal(pose, 2.0)
    assert g3 is None or np.hypot(g3[0] - g[0], g3[1] - g[1]) >= 1.0


def test_wide_frontier_only_when_nothing_is_left():
    """frontier_far is tried only when frontier_r finds nothing, and frontier_r is back to its value afterwards."""
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    P.frontier_r, P.frontier_far = 0.0, 1.0
    seen = []

    def fake(pose, t, _again=False):
        seen.append(P.frontier_r)
        P.info = {"why": "none at %.1f" % P.frontier_r}
        return ((5.0, 3.0, 0.0), [(2.0, 3.0, 0.0)]) if P.frontier_r >= 1.0 else (None, [])
    P._next_goal = fake
    g, _ = P.next_goal((2.0, 3.0, 0.0, 0.0), 0.0)
    assert g == (5.0, 3.0, 0.0) and seen == [0.0, 1.0] and P.frontier_r == 0.0 and P.info.get("wide")
    P.frontier_far = 0.0                                             # off: the narrow answer stands
    seen.clear()
    g, _ = P.next_goal((2.0, 3.0, 0.0, 0.0), 1.0)
    assert g is None and seen == [0.0] and P.info["why"] == "none at 0.0"


def test_wide_look_still_holds_the_goal_it_chose():
    """The narrow look clears self.goal when it finds nothing; the wide look must see the goal it chose last time, or the
    40 % keep rule never applies and the goal flips every plan (NX 12-22 basement: north-south-north in 2 s)."""
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    P.frontier_r, P.frontier_far = 0.0, 1.0
    held = []

    def fake(pose, t, _again=False):
        P.info = {}
        if P.frontier_r < 1.0:
            P.goal = None                                            # what the real narrow look does on 'no candidates'
            return None, []
        held.append(P.goal)
        P.goal = (5.0, 3.0, 0.0)
        return P.goal, [(2.0, 3.0, 0.0), P.goal]
    P._next_goal = fake
    P.next_goal((2.0, 3.0, 0.0, 0.0), 0.0)
    P.next_goal((2.5, 3.0, 0.0, 0.0), 1.0)
    assert held == [None, (5.0, 3.0, 0.0)]


def test_unknown_cells_left_after_standing_there_are_done():
    """Stood at a goal and the unknown cells around it stayed unknown 2 s later: they are done for good, and only those
    (known floor the camera has not looked at stays open)."""
    from clue.search2d import CELL, UNK
    w = box_world(ROOM, [0] * 5)
    m = drive(w, np.arange(2, 6, 0.3))
    P = VoxelPlanner(Belief3D((2, 3), 0.0))
    P.exhaust_r, P.exhaust_all = 3.5, True                             # reaches the unknown band along the walls
    pose = (2.0, 3.0, 0.0, 0.0)
    P.update_map(m, pose)
    g, _ = P.next_goal(pose, 0.0)
    assert g is not None
    P.b.t = 0.0
    P.note_arrival(g)
    P.next_goal(pose, 1.0)
    assert not P.exh.any()                                             # not yet: the sensors get 2 s to look
    P.next_goal(pose, 3.0)
    f = int(P.b.fidx(np.array([g[2]]))[0])
    i, j = np.nonzero(P.exh[f])
    assert len(i) > 0 and (P.b.known[f][i, j] == UNK).all()
    x, y = (i + P.b.g0[0] + 0.5) * CELL, (j + P.b.g0[1] + 0.5) * CELL
    assert np.hypot(x - g[0], y - g[1]).max() < 3.5 + CELL


CORR = [(0, 0, -0.2, 20, 3, 0), (0, -.1, 0, 20, 0, 2.5), (0, 3, 0, 20, 3.1, 2.5), (-.1, 0, 0, 0, 3, 2.5),
        (20, 0, 0, 20.1, 3, 2.5)]


def corridor_planner(**kw):
    w = box_world(CORR, [0] * 5, start=(2.0, 1.5, 0.0, 0.0))
    m = drive(w, np.arange(1.0, 3.2, 0.2), y=1.5)
    P = VoxelPlanner(Belief3D((2, 1.5), 0.0))
    for k, v in kw.items():
        setattr(P, k, v)
    pose = (3.0, 1.5, 0.0, 0.0)
    P.update_map(m, pose)
    P.look(pose)
    return P, pose


def test_goal_in_the_corridor_middle_and_ahead():
    """12-22 basement: the goal was the frontier node nearest in time, at a wall, or a pocket of 3-5 cells behind. With
    centre_s the goal of the corridor ahead is its node furthest from the walls; rel_gain leaves pockets for later."""
    P, pose = corridor_planner(centre_s=3.0, rel_gain=0.25, wall_band=0.4, min_gain=10, goal_clear=0.3)
    g, path = P.next_goal(pose, 0.0)
    assert g is not None, P.info
    assert g[0] > pose[0] and abs(g[1] - 1.5) < 0.5, (g, P.info)


def test_wall_band_cells_are_no_gain():
    """Open cells within wall_band of a wall do not count as a goal's gain (the glossy floor at a wall's foot)."""
    P0, pose = corridor_planner()
    P0.next_goal(pose, 0.0)
    P1, _ = corridor_planner(wall_band=0.4)
    P1.next_goal(pose, 0.0)
    assert 0 < P1.info["G"].sum() < P0.info["G"].sum(), (P0.info["G"], P1.info["G"])


def test_no_goal_at_a_wall_foot():
    """goal_clear: a stray node at a wall's foot (here outside a sparsely seen wall) neither is a goal nor owns the open
    space beside it, so the corridor ahead is one big cluster."""
    P0, pose = corridor_planner()
    P0.next_goal(pose, 0.0)
    assert any(abs(q[1] - 1.5) > 1.4 for q in P0.info["order"])          # without: a goal at the wall line
    P1, _ = corridor_planner(goal_clear=0.3)
    P1.next_goal(pose, 0.0)
    assert all(abs(q[1] - 1.5) < 1.2 for q in P1.info["order"]) and P1.info["G"].max() > P0.info["G"][0]
