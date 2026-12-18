"""A made-up session with known answers: textured room, fisheye camera on a shaking trunk, LiDAR, gyro, SLAM with drift.

    python gs/tests/synth.py <out dir>       -> <out>/board (camera only), <out>/drive (full session), <out>/truth.json"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calib_intrinsics import NX_SQ, NY_SQ, board  # noqa: E402
from gs_io import STEP, T_BC_URDF, Camera, se3  # noqa: E402

SIZE = (1280, 720)
CAM = Camera([[640.0, 0, 651.0], [0, 643.0, 352.0], [0, 0, 1]], [-0.03, 0.012, -0.008, 0.002], "fisheye", SIZE)
T_BC = se3(Rotation.from_euler("xyz", [0.8, 6.0, -1.2], degrees=True).as_matrix() @ T_BC_URDF[:3, :3],
           T_BC_URDF[:3, 3] + [0.006, -0.004, 0.008])
DT = -0.085                                               # capture is 85 ms before the fastest reception
SQ = 45.0
BOXES = [((-3.2, -2.6, 0), (3.4, 2.8, 2.7)), ((1.6, 1.2, 0), (2.4, 2.2, 1.1)), ((-2.6, -2.2, 0), (-1.9, -0.8, 1.6)),
         ((1.9, -2.0, 0), (2.5, -1.3, 0.8)), ((-2.5, 1.7, 0), (-1.2, 2.3, 0.75))]          # room (seen from inside), furniture


def texture(rng, n=1024):
    a = sum(gaussian_filter(rng.standard_normal((n, n, 3)), (s, s, 0), mode="wrap") * s for s in (2, 6, 20))
    a = (a - a.min((0, 1))) / np.ptp(a, axis=(0, 1))
    for _ in range(220):
        x, y, w, h = rng.integers(0, n, 2).tolist() + rng.integers(15, 90, 2).tolist()
        a[y:y + h, x:x + w] = 0.35 * a[y:y + h, x:x + w] + 0.65 * rng.random(3)
    return (a * 255).astype(np.uint8)


def cast(o, d):
    """first hit of rays o + s d: distance, box id, face id."""
    best, bid, fid = np.full(len(d), np.inf), np.zeros(len(d), int), np.zeros(len(d), int)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        for b, (lo, hi) in enumerate(BOXES):
            t0, t1 = (np.array(lo) - o) * inv, (np.array(hi) - o) * inv
            tn, tf = np.minimum(t0, t1), np.maximum(t0, t1)
            if b == 0:
                s, f = tf.min(1), tf.argmin(1)
                hit = s > 0
            else:
                s, f = tn.max(1), tn.argmax(1)
                hit = (s <= tf.min(1)) & (s > 0)
            m = hit & (s < best)
            best[m], bid[m], fid[m] = s[m], b, f[m] + 3 * (d[m, f[m]] > 0)
    return best, bid, fid


def render(T_wc, rays, tex):
    d = rays @ T_wc[:3, :3].T
    s, b, f = cast(T_wc[:3, 3], d)
    X = T_wc[:3, 3] + s[:, None] * d
    ax = f % 3
    uv = np.where((ax == 0)[:, None], X[:, [1, 2]], np.where((ax == 1)[:, None], X[:, [0, 2]], X[:, [0, 1]]))
    k = (b * 6 + f) % len(tex)
    ij = (np.floor(uv * 190 + 37 * (b * 6 + f)[:, None]).astype(int)) % 1024
    return tex[k, ij[:, 1], ij[:, 0]].reshape(SIZE[1], SIZE[0], 3)


def motion(t):
    """true trunk pose: turns in place, body roll / pitch, then walking; gait shake on top."""
    t = np.asarray(t, float)
    a = np.clip((t - 2) / 2, 0, 1)
    yaw = a * 0.75 * np.sin(2 * np.pi * t / 7)
    roll = a * np.radians(7) * np.sin(2 * np.pi * t / 5.3) + np.radians(1.0) * np.sin(2 * np.pi * 2.7 * t) * a
    pitch = a * np.radians(6) * np.sin(2 * np.pi * t / 4.1 + 1) + np.radians(0.8) * np.sin(2 * np.pi * 3.1 * t) * a
    g = np.clip((t - 14) / 3, 0, 1)
    x, y = g * 1.3 * np.sin(2 * np.pi * (t - 14) / 16), g * 1.0 * np.sin(2 * np.pi * (t - 14) / 11)
    z = 0.32 + 0.006 * np.sin(2 * np.pi * 2.7 * t) * a
    return Rotation.from_euler("ZYX", np.stack([yaw, pitch, roll], -1)), np.stack([x, y, z * np.ones_like(t)], -1)


def write_cam(out, images, t_cap, rng):
    out.mkdir(parents=True, exist_ok=True)
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt, codec.bit_rate = *SIZE, "yuv420p", 5_000_000
    codec.framerate = 14
    codec.gop_size = 28
    codec.options = {"preset": "veryfast", "tune": "zerolatency", "bf": "0"}
    delay = -DT + rng.exponential(0.006, len(t_cap)) + 0.05 * (rng.random(len(t_cap)) < 0.03)
    off, n = 0, 0
    with open(out / "cam.h264", "wb") as fv, open(out / "cam_frames.csv", "w") as fc:
        fc.write("idx,recv_ns,rtp,offset,size,key,lost\n")
        for im in list(images) + [None]:
            for p in codec.encode(None if im is None else av.VideoFrame.from_ndarray(im, format="bgr24")):
                b = bytes(p)
                fc.write("%d,%d,%d,%d,%d,%d,0\n" % (n, round((1.7e9 + t_cap[n] + delay[n]) * 1e9),
                                                    round(t_cap[n] * 1.00003 * 90000) + 12345, off, len(b), p.is_keyframe))
                fv.write(b)
                off += len(b)
                n += 1


def board_images(rng, rays, n=150):
    px = 20
    img = board(SQ).generateImage((NX_SQ * px * 10, NY_SQ * px * 10), marginSize=0)
    s = px * 10 / SQ
    for k in range(n):
        u = np.array([rng.uniform(60, 1220), rng.uniform(40, 680)])
        c = CAM.rays(u[None])[0] * rng.uniform(260, 620)
        R = Rotation.from_euler("xyz", rng.uniform([-40, -40, -25], [40, 40, 25]), degrees=True).as_matrix()
        o = c - R @ [NX_SQ * SQ / 2, NY_SQ * SQ / 2, 0]
        den = rays @ R[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            X = rays * ((o @ R[:, 2]) / den)[:, None]
        q = ((X - o) @ R[:, :2]).reshape(SIZE[1], SIZE[0], 2).astype(np.float32) * s - 0.5
        q[(X[:, 2] <= 0).reshape(SIZE[1], SIZE[0])] = -1e4
        im = cv2.remap(cv2.GaussianBlur(img, (0, 0), 1.5), q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=200)
        yield cv2.cvtColor(np.clip(im * 0.9 + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _init(*a):
    globals()["_A"] = a


def _render(M):
    return render(M, *_A)


def make(out, seconds=36, seed=0):
    rng, out = np.random.default_rng(seed), Path(out)
    v, u = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    rays = CAM.rays(np.stack([u.ravel(), v.ravel()], 1))
    write_cam(out / "board", board_images(rng, rays), np.arange(150) / 14.3 + 100, rng)

    tex = np.stack([texture(rng) for _ in range(8)])
    t0 = 100.0
    t_cap = np.arange(0, seconds, 1 / 14.3)
    R, p = motion(t_cap)
    Ms = [se3(r, q) @ T_BC for r, q in zip(R.as_matrix(), p)]
    with Pool(6, _init, (rays, tex)) as pool:
        write_cam(out / "drive", pool.imap(_render, Ms, chunksize=8), t_cap + t0, rng)

    ti = np.arange(-1, seconds + 1, 0.002)
    Ri = motion(ti)[0]
    w = (Ri[:-1].inv() * Ri[1:]).as_rotvec() / 0.002
    bias = np.array([0.003, -0.002, 0.004])
    imu = np.c_[ti[:-1] + 0.001 + t0 + 1.7e9, w + bias + rng.normal(0, 0.02, w.shape), np.zeros_like(w)]
    imu.astype("<f8").tofile(out / "drive/imu.bin")
    to = np.arange(-0.9, seconds + 0.9, 0.1)
    Ro, po = motion(to)
    drift = np.clip(to / seconds, 0, 1)                   # SLAM drift: 0.2 m and 3 deg at the end, removed by the pose graph
    D = np.array([se3(Rotation.from_euler("z", 3 * d, degrees=True).as_matrix(), [0.2 * d, -0.1 * d, 0]) for d in drift])
    T_true = np.array([se3(r, q) for r, q in zip(Ro.as_matrix(), po)])
    T_od = D @ T_true
    T_od[:, :3, 3] += rng.normal(0, 0.004, po.shape)
    pose = lambda T: np.c_[T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_quat()]
    np.c_[to + t0 + 1.7e9, pose(T_od)].astype("<f8").tofile(out / "drive/odom.bin")
    kf = np.arange(5, len(to) - 5, 12)
    np.savez(out / "drive/pgo.npz", path=pose(T_true[kf]), stamp=to[kf] + t0 + 1.7e9, seen_t=to[kf] + t0 + 1.7e9 + 0.1,
             seen_pose=pose(T_od[kf]))

    el, az = np.radians(np.arange(-15, 16, 2.0)), np.radians(np.arange(0, 360, 0.2))
    d = np.stack([np.outer(np.cos(el), np.cos(az)), np.outer(np.cos(el), np.sin(az)), np.outer(np.sin(el), np.ones_like(az))], -1).reshape(-1, 3)
    off = 0
    with open(out / "drive/clouds.bin", "wb") as f, open(out / "drive/clouds.csv", "w") as fc:
        fc.write("t,offset,n\n")
        for k in range(9, len(to) - 9, 5):
            T = T_true[k]
            o = T[:3, :3] @ [0.171, 0, 0.0908] + T[:3, 3]
            s = cast(o, d @ T[:3, :3].T)[0] + rng.normal(0, 0.01, len(d))
            a = np.zeros(len(d), np.dtype([("p", "<i2", 3), ("i", "u1")]))
            a["p"] = np.round((d * s[:, None] + [0.171, 0, 0.0908]) / STEP)
            f.write(a.tobytes())
            fc.write("%.6f,%d,%d\n" % (to[k] + t0 + 1.7e9, off, len(a)))
            off += len(a)
    (out / "truth.json").write_text(json.dumps(dict(K=CAM.K.tolist(), D=CAM.D.tolist(), T_BC=T_BC.tolist(), dt=DT)))


if __name__ == "__main__":
    make(sys.argv[1])
