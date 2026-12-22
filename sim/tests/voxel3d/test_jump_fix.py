"""voxel_node.jump_check (SLAM jump after an odometry gap, dead-reckoned with the walker's velocity + IMU yaw), run on
synthetic streams: the functions are taken from the node source (the node itself needs ROS)."""
import ast
import collections
import math
import types
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[3] / "deploy" / "voxel_node.py"


def node_fns(fix=0.3):
    tree = ast.parse(SRC.read_text())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("set_T", "corr_odom", "jump_check")]
    said = []
    ns = dict(math=math, np=np, S=dict(T=(0, 0, 0, 0), T_tf=(0, 0, 0, 0), C=(0, 0, 0, 0), odo_last=None),
              DR=collections.deque(maxlen=1500), args=types.SimpleNamespace(jump_fix=fix),
              say=said.append, log=types.SimpleNamespace(info=said.append))
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(SRC), "exec"), ns)
    return ns, said


def walk(ns, jump=(0.0, 0.0, 0.0), djaw=0.0, gap=(10.0, 13.0), v=0.4, wz=0.05, T=20.0):
    """Walk at v (body x) turning at wz; odometry at 10 Hz is missing over gap, after it SLAM is off by jump / djaw
    (rotated about the robot). Returns the corrected odometry at the end and the true pose."""
    x = y = yaw = 0.0
    off = np.zeros(3)
    rot = 0.0
    t, dt = 0.0, 0.02
    jumped = False
    while t < T:
        ns["DR"].append((t, v, 0.0, yaw, 0.0))
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += wz * dt
        t += dt
        if t >= gap[1] and not jumped:
            jumped = True
            off, rot = np.array(jump, float), djaw
        if abs(t * 10 - round(t * 10)) < 1e-6 and not (gap[0] <= t < gap[1]):
            c, s = math.cos(rot), math.sin(rot)
            px, py = c * x - s * y + off[0], s * x + c * y + off[1]
            ns["jump_check"](t, np.array([px, py, off[2]]), yaw + rot)
            last = ns["corr_odom"]((px, py, off[2]))
    return last, (x, y, 0.0)


def test_gap_jump_is_taken_out():
    ns, said = node_fns()
    got, true = walk(ns, jump=(1.5, -2.0, 0.8))
    assert math.hypot(got[0] - true[0], got[1] - true[1]) < 0.05 and abs(got[2]) < 0.05
    assert any("SLAM jumped" in s for s in said)


def test_yaw_is_left_to_slam():
    """a translation jump is taken out, the yaw is not touched (late first message while turning looked like 20 deg)"""
    ns, said = node_fns()
    got, true = walk(ns, jump=(1.0, 1.0, 0.0), wz=0.3)
    assert ns["S"]["C"][3] == 0
    assert math.hypot(got[0] - true[0], got[1] - true[1]) < 0.05


def test_gap_without_jump_changes_nothing():
    ns, said = node_fns()
    walk(ns)
    assert ns["S"]["C"] == (0, 0, 0, 0) and not any("SLAM jumped" in s for s in said)


def test_small_dead_reckoning_error_is_no_jump():
    """the walker's velocity estimate is off by ~20 %: a 3 s gap at 0.4 m/s must not read as a jump"""
    ns, said = node_fns()
    walk(ns, jump=(0.2, 0.0, 0.0))
    assert ns["S"]["C"] == (0, 0, 0, 0)


def test_no_walker_data_no_correction():
    ns, said = node_fns()
    ns["DR"].append((-1.0, 0, 0, 0, 0))
    S = ns["S"]
    ns["jump_check"](0.0, np.zeros(3), 0.0)
    ns["jump_check"](3.0, np.array([3.0, 0, 0]), 0.0)          # gap, no /hipan/debug in it
    assert S["C"] == (0, 0, 0, 0)
