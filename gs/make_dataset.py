#!/usr/bin/env python3
"""Recorded session + calibration -> 3DGS training folder in metres (COLMAP text layout, no COLMAP run needed).

    python make_dataset.py data/<name> [--calib calib/headcam.json] [--out out/<name>/gs] [--fps 3] [--voxel 0.03]

    images/*.jpg                 sharp key frames, undistorted to a pinhole camera
    sparse/0/{cameras,images,points3D}.txt     SLAM poses (loop closures included), LiDAR points coloured from the images
    transforms.json              the same for nerfstudio
Train:  python ~/gaussian-splatting/train.py -s <out> -m <model dir> --eval"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gs_io import Session, Trajectory, load_calib, sharpness


def voxel_mean(P, v):
    k = np.floor(P / v).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return np.stack([np.bincount(inv, P[:, i]) / n for i in range(3)], 1), n


def pick_frames(t, ok, T, sharp, fps, min_move, min_turn, max_rate, rate):
    """the sharpest intact frame of every 1 / fps window, if the camera moved since the last one taken."""
    out, last = [], None
    win = np.floor((t - t[0]) * fps).astype(int)
    for w in np.unique(win):
        c = np.flatnonzero((win == w) & ok & (rate < max_rate))
        if not len(c):
            continue
        i = c[np.argmax(sharp[c])]
        if last is not None:
            d = np.linalg.inv(T[last]) @ T[i]
            if np.linalg.norm(d[:3, 3]) < min_move and Rotation.from_matrix(d[:3, :3]).magnitude() < np.radians(min_turn):
                continue
        out.append(i)
        last = i
    return np.array(out, int)


def colour(P, frames, size, K, r_max=10.0):
    """mean image colour of every point over the frames that see it (a coarse depth image decides what is hidden)."""
    acc, n = np.zeros((len(P), 3)), np.zeros(len(P))
    c = 8                                                 # px of the depth image per pixel of the photo
    for T_wc, im in frames:
        Tc = np.linalg.inv(T_wc)
        X = P @ Tc[:3, :3].T + Tc[:3, 3]
        i = np.flatnonzero((X[:, 2] > 0.2) & (X[:, 2] < r_max))
        uv = X[i, :2] / X[i, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        m = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < size[0] - 1) & (uv[:, 1] < size[1] - 1)
        i, uv = i[m], uv[m]
        z = X[i, 2]
        cell = (uv[:, 1] // c).astype(int) * (size[0] // c + 1) + (uv[:, 0] // c).astype(int)
        zb = np.full((size[1] // c + 1) * (size[0] // c + 1), np.inf)
        np.minimum.at(zb, cell, z)
        vis = z < zb[cell] * 1.03 + 0.05
        i, uv = i[vis], np.round(uv[vis]).astype(int)
        acc[i] += im[uv[:, 1], uv[:, 0], ::-1]
        n[i] += 1
    return acc / np.maximum(n, 1)[:, None], n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--calib", default="calib/headcam.json")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--voxel", type=float, default=0.03, help="LiDAR point spacing, m")
    ap.add_argument("--focal", type=float, default=0.6, help="pinhole focal length / image width (smaller = wider view)")
    ap.add_argument("--max_rate", type=float, default=0.6, help="skip frames while turning faster, rad/s (motion blur)")
    ap.add_argument("--no_pgo", action="store_true")
    a = ap.parse_args()
    s, (cam, T_BC, dt) = Session(a.session), load_calib(a.calib)
    out = Path(a.out or Path("out") / Path(a.session).name / "gs")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sparse/0").mkdir(parents=True, exist_ok=True)
    [p.unlink() for p in (out / "images").glob("*.jpg")]
    traj = Trajectory(s.odom, s.imu)
    if s.pgo is not None and not a.no_pgo:
        print(traj.correct(s.pgo))
    else:
        print("no loop-closure correction")
    t = s.frame_times() + dt
    ok = s.intact() & traj.covers(t - 0.05) & traj.covers(t + 0.05)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[ok] = traj.at(t[ok]) @ T_BC
    rate = np.full(len(t), np.inf)
    rate[ok] = (traj.rot(t[ok] - 0.05).inv() * traj.rot(t[ok] + 0.05)).magnitude() / 0.1
    sharp = np.zeros(len(t))
    for i, im in s.images(np.flatnonzero(ok)):
        sharp[i] = sharpness(im)
    key = pick_frames(t, ok & (sharp > 0), T, sharp, a.fps, 0.08, 5.0, a.max_rate, rate)
    if len(key) < 10:
        raise SystemExit("only %d key frames: is the camera covered by the odometry times? (dt = %.3f s)" % (len(key), dt))
    size = cam.size
    K, (mx, my) = cam.undistort_maps(a.focal * size[0], size)
    r = cam.rays([[0, size[1] / 2], [size[0] / 2, 0]])
    need = [size[0] / 2 / a.focal / size[0], size[1] / 2 / a.focal / size[0]]
    if need[0] > abs(r[0, 0] / r[0, 2]) or need[1] > abs(r[1, 1] / r[1, 2]):
        print("! the pinhole view is wider than the lens: black borders, raise --focal")
    small, images = {}, []
    for i, im in s.images(key):
        und = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
        cv2.imwrite(str(out / "images" / ("%05d.jpg" % i)), und, [cv2.IMWRITE_JPEG_QUALITY, 96])
        small[i] = und
        images.append(i)
    P = []
    for j in np.flatnonzero(traj.covers(s.cloud_t)):
        xyz, _ = s.cloud(j)
        own = (np.abs(xyz[:, 0]) < 0.5) & (np.abs(xyz[:, 1]) < 0.3) & (xyz[:, 2] > -0.55) & (xyz[:, 2] < 0.3)
        xyz = xyz[~own & (np.linalg.norm(xyz, axis=1) < 25)]
        Tj = traj.at(s.cloud_t[j])[0]
        P.append(xyz @ Tj[:3, :3].T + Tj[:3, 3])
    P, n = voxel_mean(np.concatenate(P), a.voxel)
    P = P[n >= 2]
    rgb, seen = colour(P, [(T[i], small[i]) for i in images], size, K)
    P, rgb = P[seen > 0], rgb[seen > 0]
    with open(out / "sparse/0/cameras.txt", "w") as f:
        f.write("1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (*size, K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5))
    fr = []
    with open(out / "sparse/0/images.txt", "w") as f:
        for m, i in enumerate(images):
            Tc = np.linalg.inv(T[i])
            q = Rotation.from_matrix(Tc[:3, :3]).as_quat()
            f.write("%d %.9f %.9f %.9f %.9f %.6f %.6f %.6f 1 %05d.jpg\n\n" % (m + 1, q[3], q[0], q[1], q[2], *Tc[:3, 3], i))
            fr.append(dict(file_path="images/%05d.jpg" % i, transform_matrix=(T[i] @ np.diag([1, -1, -1, 1.0])).tolist()))
    with open(out / "sparse/0/points3D.txt", "w") as f:
        for m, (p, c) in enumerate(zip(P, np.round(rgb).astype(int))):
            f.write("%d %.4f %.4f %.4f %d %d %d 0\n" % (m + 1, *p, *c))
    with open(out / "points.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(P)).encode())
        v = np.zeros(len(P), [("p", "<f4", 3), ("c", "u1", 3)])
        v["p"], v["c"] = P, np.round(rgb)
        f.write(v.tobytes())
    (out / "transforms.json").write_text(json.dumps(dict(
        camera_model="OPENCV", w=size[0], h=size[1], fl_x=K[0, 0], fl_y=K[1, 1], cx=K[0, 2] + 0.5, cy=K[1, 2] + 0.5,
        ply_file_path="points.ply", frames=fr), indent=1))
    print("%d of %d frames, %d coloured LiDAR points -> %s" % (len(images), len(t), len(P), out))


if __name__ == "__main__":
    main()
