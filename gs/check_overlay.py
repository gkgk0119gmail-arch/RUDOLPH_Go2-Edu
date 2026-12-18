#!/usr/bin/env python3
"""LiDAR points drawn on camera frames, coloured by distance: the eye check of both calibrations (edges must line up).

    python check_overlay.py data/<name> [--calib calib/headcam.json] [--n 8] [--drpy 0,0,0] [--ddt 0]

Half of the frames are the calmest ones (show a wrong rotation), half are from the fastest turns (show a wrong time offset)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gs_io import Session, Trajectory, load_calib


def draw(im, cam, P, r_max=8.0):
    """P: points in the camera frame."""
    ang = np.degrees(np.arctan2(np.linalg.norm(P[:, :2], axis=1), P[:, 2]))
    P = P[(P[:, 2] > 0.2) & (ang < 75) & (np.linalg.norm(P, axis=1) < r_max)]
    P = P[np.argsort(-P[:, 2])]
    uv = cam.project(P)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < im.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < im.shape[0])
    c = cv2.applyColorMap(np.clip(P[:, 2] / r_max * 255, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
    out = (im * 0.75).astype(np.uint8)
    for (u, v), col in zip(uv[ok], c[ok]):
        cv2.circle(out, (int(u), int(v)), 2, col.tolist(), -1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--calib", default="calib/headcam.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--drpy", default="0,0,0", help="extra trunk roll, pitch, yaw of the camera, deg (to try by hand)")
    ap.add_argument("--ddt", type=float, default=0.0, help="extra time offset, s")
    a = ap.parse_args()
    cam, T_BC, dt = load_calib(a.calib)
    T_BC[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in a.drpy.split(",")], degrees=True).as_matrix() @ T_BC[:3, :3]
    s = Session(a.session)
    traj = Trajectory(s.odom, s.imu)
    t = s.frame_times() + dt + a.ddt
    near = np.abs(s.cloud_t[:, None] - t[None]).argmin(0)
    good = np.flatnonzero(s.intact() & traj.covers(t - 0.05) & traj.covers(t + 0.05) & (np.abs(s.cloud_t[near] - t) < 0.05))
    if not len(good):
        raise SystemExit("no camera frame within 50 ms of a saved scan")
    rate = (traj.rot(t[good] - 0.05).inv() * traj.rot(t[good] + 0.05)).magnitude() / 0.1
    calm, fast = good[rate <= np.median(rate)], good[np.argsort(-rate)[:max(3 * a.n, 1)]]
    pick = np.unique(np.r_[calm[np.linspace(0, len(calm) - 1, (a.n + 1) // 2).astype(int)], fast[::max(1, len(fast) // max(a.n // 2, 1))][:a.n // 2]])
    out = Path("out") / Path(a.session).name
    out.mkdir(parents=True, exist_ok=True)
    for i, im in s.images(pick):
        xyz, _ = s.cloud(near[i])
        T = np.linalg.inv(traj.at(t[i])[0] @ T_BC) @ traj.at(s.cloud_t[near[i]])[0]
        w = rate[np.flatnonzero(good == i)[0]]
        img = draw(im, cam, xyz @ T[:3, :3].T + T[:3, 3])
        cv2.putText(img, "frame %d  turning %.2f rad/s" % (i, w), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(str(out / ("overlay_%05d.jpg" % i)), img)
    print("wrote %d overlays to %s" % (len(pick), out))


if __name__ == "__main__":
    main()
