"""quick checks (a few seconds):  python -m pytest gs/tests -q     full chain with known answers: synth.py + compare.py, see README"""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from gs_io import Camera, Trajectory, frame_times  # noqa: E402
from make_dataset import voxel_mean  # noqa: E402
from rec_cam import Depay  # noqa: E402


def rtp(seq, ts, payload, marker=0):
    return struct.pack("!BBHII", 0x80, 96 | marker << 7, seq & 0xFFFF, ts & 0xFFFFFFFF, 1) + payload


def packets(n=8, seq=65530, ts=2 ** 32 - 3 * 6300):
    """key frame (STAP-A with SPS / PPS, then FU-A), other frames FU-A in 3 parts; seq and ts wrap on the way."""
    out, frames = [], []
    for i in range(n):
        nal = bytes([0x65 if i % 4 == 0 else 0x41]) + bytes([i + 1]) * 300
        f = []
        if i % 4 == 0:
            f.append(b"\x18" + b"".join(struct.pack("!H", len(x)) + x for x in (b"\x67abc", b"\x68de")))
        for k in range(3):
            f.append(bytes([(nal[0] & 0xE0) | 28, (k == 0) << 7 | (k == 2) << 6 | (nal[0] & 31)]) + nal[1 + 100 * k:101 + 100 * k])
        for k, p in enumerate(f):
            out.append((i, rtp(seq, ts + 6300 * i, p, k == len(f) - 1)))
            seq += 1
        frames.append(nal)
    return out, frames


def run(pk):
    d = Depay()
    return [f for k, (_, p) in enumerate(pk) if (f := d.push(p, k))]


def test_depay_complete_over_both_wraps():
    pk, nals = packets()
    got = run(pk)
    assert len(got) == 8 and all(g["data"].endswith(b"\0\0\0\1" + n) for g, n in zip(got, nals))
    assert [g["key"] for g in got] == [1, 0, 0, 0] * 2 and not any(g["lost"] for g in got)
    assert set(np.diff([g["rtp"] for g in got])) == {6300}


def test_depay_marks_the_frame_after_a_loss():
    pk, _ = packets()
    i = [k for k, (f, _) in enumerate(pk) if f == 2]
    for drop in (i[1], i[0], i[2]):                        # middle, first, marker packet of frame 2
        got = run(pk[:drop] + pk[drop + 1:])
        lost = {g["rtp"] // 6300: g["lost"] for g in got}
        assert sum(lost.values()) == 1 and not any(g["lost"] for g in got[:2])


def test_frame_times_ignore_jitter_and_drift():
    rng = np.random.default_rng(0)
    cap = np.arange(0, 120, 0.07)
    recv = cap + 0.08 + rng.exponential(0.01, len(cap))
    t = frame_times(recv, cap * 1.00005 + 7)
    assert np.abs((t - cap) - 0.08).max() < 0.003
    with pytest.raises(ValueError):
        frame_times(recv, np.zeros(len(cap)))


def odom(t, yaw, p):
    return np.c_[t, p, Rotation.from_euler("z", yaw).as_quat()]


@pytest.mark.parametrize("stamped", [True, False])
def test_loop_closure_with_older_keyframes(stamped):
    t = np.arange(100, 130, 0.1)
    p = np.c_[0.2 * (t - 100), 0 * t, 0 * t]
    tr = Trajectory(odom(t, 0 * t, p))
    k = np.arange(80, 129, 1.5)                            # SLAM ran for 20 s before the recording
    true = np.c_[0.2 * (k - 100), 0.01 * (k - 100), 0 * k]
    pgo = dict(path=odom(k, 0 * k, true)[:, 1:], stamp=k if stamped else 0 * k, seen_t=np.maximum(k, 100.05))
    text = tr.correct(pgo)
    assert ("stamps," in text) == stamped
    T = tr.at([110.0, 125.0])
    assert np.abs(T[:, 1, 3] - [0.1, 0.25]).max() < 0.02 and np.abs(T[:, 0, 3] - [2, 5]).max() < 0.02


def test_gyro_fills_in_between_poses():
    f = lambda t: 0.1 * np.sin(2 * np.pi * 3 * t)
    ti, to = np.arange(0, 5, 0.002), np.arange(0.05, 4.9, 0.1)
    imu = np.zeros((len(ti), 7))
    imu[:, 0], imu[:, 3] = ti, 0.1 * 2 * np.pi * 3 * np.cos(2 * np.pi * 3 * ti) + 0.01
    q = np.linspace(0.2, 4.7, 400)
    err = [np.abs(Trajectory(odom(to, f(to), np.zeros((len(to), 3))), i).rot(q).as_euler("ZYX")[:, 0] - f(q)).max() for i in (None, imu)]
    assert err[0] > 0.03 and err[1] < 0.001


@pytest.mark.parametrize("kind,D", [("fisheye", [-0.03, 0.01, -0.01, 0.002]), ("radtan", [-0.2, 0.04, 0.001, 0.0005, 0])])
def test_camera_round_trip(kind, D):
    c = Camera([[640, 0, 650], [0, 640, 350], [0, 0, 1]], D, kind)
    uv = np.array([[100, 80], [640, 360], [1200, 650.0]])
    assert np.abs(c.project(c.rays(uv) * 3) - uv).max() < 0.05


def test_voxel_mean():
    P, n = voxel_mean(np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [-1, 5, 2.0]]), 0.05)
    assert len(P) == 2 and sorted(n) == [1, 2]
