"""deploy/local_height.py, stair_cmd.py, local_height_node helpers: no robot, no ROS graph."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "deploy"), str(R / "sim")]
import local_height as LH  # noqa: E402
from stair_cmd import DOWN, UP, StairCommand, known_ahead  # noqa: E402


def surface(f, x0, x1, n=40000, seed=0):
    r = np.random.default_rng(seed)
    x, y = r.uniform(x0, x1, n), r.uniform(-1, 1, n)
    return np.stack([x, y, f(x)], 1)


def test_grid_layout_matches_training():
    lm = (R / "sim/go2_lab/local_map.py").read_text()
    assert "X0, X1, Y0, Y1, RES = -0.5, 1.0, -0.4, 0.4, 0.1" in lm and "NX, NY = 16, 9" in lm
    assert LH.GRID.shape == (144, 2) and np.allclose(LH.GRID[1] - LH.GRID[0], [0.1, 0])      # x runs fastest
    m = LH.NearField()
    for k in range(4):
        m.add(surface(lambda x: np.where(x > 0.45, 0.14, 0.0), -1, 1.5, seed=k), (0, 0, 0.3))
    g = m.grid((0, 0, 0.3), 0.0)
    h, ok = g[:144].reshape(9, 16), g[144:].reshape(9, 16)
    assert ok.all() and np.allclose(h[:, :9], -0.3, atol=0.02) and np.allclose(h[:, 11:], -0.16, atol=0.02)


def test_grid_turns_with_the_robot():
    m = LH.NearField()
    p = surface(lambda x: np.where(x > 0.45, 0.14, 0.0), -1, 1.5)
    for k in range(4):
        m.add(p[:, [1, 0, 2]], (0, 0, 0.3))                         # step along +y
    h = m.grid((0, 0, 0.3), math.pi / 2)[:144].reshape(9, 16)
    assert np.allclose(h[:, 11:], -0.16, atol=0.02) and np.allclose(h[:, :9], -0.3, atol=0.02)


def test_overhead_is_not_ground_and_unseen_is_unknown():
    m = LH.NearField()
    for k in range(4):
        m.add(np.r_[surface(lambda x: 0 * x, -1, 0.6, seed=k), surface(lambda x: 0 * x + 0.55, -1, 0.6, seed=9 + k)], (0, 0, 0.3))
    g = m.grid((0, 0, 0.3), 0.0)
    h, ok = g[:144].reshape(9, 16), g[144:].reshape(9, 16)
    assert np.allclose(h[:, :10], -0.3, atol=0.02)                   # the beam 0.55 m up is ignored
    assert not ok[:, 12:].any() and not h[:, 12:].any()


def test_window_rolls_and_forgets():
    m = LH.NearField()
    for k in range(4):
        m.add(surface(lambda x: 0 * x, -1, 1, seed=k), (0, 0, 0.3))
    m.add(np.zeros((0, 3)), (30, 0, 0.3))
    assert not m.grid((30, 0, 0.3), 0)[144:].any()
    m.add(np.zeros((0, 3)), (0, 0, 0.3))
    assert not m.grid((0, 0, 0.3), 0)[144:].any()


def test_rays_remove_a_person_who_left():
    m, o = LH.NearField(), np.array([0.3, 0, 0.4])
    f = surface(lambda x: 0 * x, -1, 1.6)
    leg = np.random.default_rng(1).uniform([0.65, -0.1, 0.0], [0.8, 0.1, 0.4], (3000, 3))
    for _ in range(4):
        m.add(np.r_[f, leg], (0, 0, 0.3))
    assert m.grid((0, 0, 0.3), 0)[:144].reshape(9, 16)[4, 12] > -0.2
    back = np.random.default_rng(2).uniform([1.5, -0.6, 0.0], [1.6, 0.6, 0.9], (4000, 3))
    for _ in range(25):
        m.add(np.r_[f, back], (0, 0, 0.3)); m.carve(np.r_[f, back], o, (0, 0, 0.3))
    h = m.grid((0, 0, 0.3), 0)[:144].reshape(9, 16)
    assert h[4, 12] < -0.2 and abs(h[4, 10] + 0.3) < 0.03


def test_shadow_takes_the_lower_height():
    Z = np.full((9, 16), np.nan)
    Z[:, :5], Z[:, 7:] = 0.0, -0.14
    F = LH.fill_shadow(Z)
    assert np.allclose(F[:, 5:7], -0.14)
    Z[:, 7:11] = np.nan
    assert np.isnan(LH.fill_shadow(Z)[:, 6]).all()                   # too wide a hole stays unknown


def stair_path(up=True, yaw=0.0, n=9, riser=0.16, tread=0.3, x0=1.5):
    s = np.arange(0, x0 + n * tread + 1.5, 0.2)
    z = np.clip(np.floor((s - x0) / tread) + 1, 0, n) * riser * (1 if up else -1)
    return np.stack([s * math.cos(yaw), s * math.sin(yaw), z], 1)


@pytest.mark.parametrize("up", [True, False])
@pytest.mark.parametrize("yaw0,y0", [(0.0, 0.0), (0.6, 0.15), (-0.5, -0.2)])
def test_walks_the_flight_straight(up, yaw0, y0):
    """Unicycle with the walker's measured speed on stairs (about half the command): stays on a 1.2 m wide flight."""
    P, C = stair_path(up, 0.7), StairCommand()
    c7, s7 = math.cos(0.7), math.sin(0.7)
    x, y, yaw, seen = 0.5 * c7 - y0 * s7, 0.5 * s7 + y0 * c7, 0.7 + yaw0, set()
    for _ in range(600):
        along, off = x * c7 + y * s7, -x * s7 + y * c7
        c = C.update(P, (x, y, yaw), 1.0)
        if c is None:
            if along > 4:
                break
            c = np.array([0.4, 0, 1.0 * math.remainder(0.7 - yaw, 2 * math.pi), 0.3, 0])      # the navigation's part
        else:
            seen.add(C.state)
            assert c[3] == np.float32(0.34) and c[4] == 0 and abs(c[2]) <= 0.61
            if 1.4 < along < 1.5 + 2.7:
                assert abs(math.remainder(yaw - 0.7, 2 * math.pi)) < 0.25 and abs(off) < 0.35
        yaw += 0.8 * c[2] * 0.1
        x += 0.1 * (0.5 * c[0] * math.cos(yaw) - 0.5 * c[1] * math.sin(yaw))
        y += 0.1 * (0.5 * c[0] * math.sin(yaw) + 0.5 * c[1] * math.cos(yaw))
    assert along > 4 and seen == {UP if up else DOWN}


def test_flat_path_leaves_the_navigation_alone_and_no_map_no_stairs():
    C = StairCommand()
    flat = np.stack([np.arange(0, 4, .2), np.zeros(20), np.zeros(20)], 1)
    assert C.update(flat, (0, 0, 0), 1.0) is None
    P = stair_path()
    for k in (None, 0.2):
        c = C.update(P, (1.2, 0, 0), k)
        assert c[0] == 0 and not C.entered
    assert C.update(P, (1.2, 0, 0), 1.0)[0] > 0.4 and C.entered
    assert C.update(P, (2.2, 0, 0), None)[0] == 0 and "lost" in C.why
    g = np.zeros(288); g[144:] = 1
    assert known_ahead(g) == 1.0


def test_depth_image_to_points():
    pytest.importorskip("rclpy")
    import local_height_node as N
    K, p = np.array([420.0, 0, 424, 0, 420, 240, 0, 0, 1]), 0.227
    v, u = np.mgrid[0:480, 0:848]
    d = np.stack([np.ones_like(u, float), -(u - 424) / 420, -(v - 240) / 420], -1) @ LH.rot_rpy(0, p, 0).T
    t = np.where(d[..., 2] < -1e-3, (0.055 + 0.30) / -d[..., 2].clip(max=-1e-3), 0)      # floor 0.30 m under the base
    q = N.depth_points((t * 1000).clip(0, 60000).astype(np.uint16), K, (848, 480), p)
    assert len(q) > 300 and np.abs(q[:, 2] + 0.30).max() < 0.01 and q[:, 0].min() < 0.85
    PO = N.Poses()
    for i in range(5):
        PO.add(i * 0.1, (0.1 * i, 0, 0.342), 3.1 + 0.05 * i, 0.0, 0.0)       # passes +-pi
    b, _, yaw = PO.at(0.25)
    assert abs(b[0] - (0.25 - 0.02557 * 1)) < 0.06 and abs(yaw - 3.225) < 1e-6 and PO.at(0.6) is None
