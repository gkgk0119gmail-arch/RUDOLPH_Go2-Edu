#!/usr/bin/env python3
"""Camera -> trunk rotation and camera time offset from a drive, no board needed (after calib_intrinsics.py).

    python calib_cam_imu.py data/<name> [--calib calib/headcam.json] [--fix_lever]

1. tracks corners between frames, rotation of the camera between them -> angular rate, compared with the gyro:
   |rate| gives the time offset dt (no mounting angle needed), then the rate vectors give a first mounting rotation.
2. refines rotation, dt (and the camera position, held near the URDF value) on the epipolar error of all tracks, with the motion
   between the frames taken from SLAM + gyro.
The drive must turn left / right, roll / pitch the body AND walk forward / sideways: with yaw only, the mounting yaw is free.
The printed +- values are the fit's own (they show what the drive could not determine), not a measured accuracy:
check the result with check_overlay.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from gs_io import T_BC_URDF, Camera, Session, Trajectory, se3

N_TR = 25                                                 # tracks used per frame pair
LEVER_SD = 0.01                                           # trust in the URDF camera position, m


def track(session, cam, gap=2, far=8, max_anchors=700, n_pts=250):
    """corners followed frame by frame from anchor images: pairs (i, j, rays in i, rays in j) with j = i + gap (for the rates)
    and j = i + far (enough walking between them to show the direction of travel)."""
    ok, t = session.intact(), session.frame_times()
    every = max(2, (len(ok) - far) // max_anchors)
    active, near, wide, g0, last = [], [], [], None, None
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for j, im in session.images():
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if last is None or j != last + 1 or t[j] - t[last] > 0.25:
            active = []
        for c in active:
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g, c["p"], None, **lk)
            pb, s2, _ = cv2.calcOpticalFlowPyrLK(g, g0, p1, None, **lk)
            good = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((pb - c["p"]).reshape(-1, 2), axis=1) < 0.5)
            c["p"], c["r"] = p1[good], c["r"][good]
            if j - c["i"] in (gap, far) and len(c["r"]) >= 40:
                (near if j - c["i"] == gap else wide).append((c["i"], j, c["r"], cam.rays(c["p"].reshape(-1, 2))))
        active = [c for c in active if j - c["i"] < far and len(c["r"]) >= 40]
        if j % every == 0:
            p = cv2.goodFeaturesToTrack(g, n_pts, 0.01, 15)
            if p is not None:
                active.append(dict(i=j, p=p, r=cam.rays(p.reshape(-1, 2))))
        g0, last = g, j
    return t, near, wide


def pair_rotation(f0, f1, f_px):
    """camera rotation R (x1 = R x0 + t) and inlier mask."""
    a, b = f0[:, :2] / f0[:, 2:], f1[:, :2] / f1[:, 2:]
    wide = (f0[:, 2] > 0.35) & (f1[:, 2] > 0.35)
    if wide.sum() < 30:
        return None, None
    E, m = cv2.findEssentialMat(a[wide], b[wide], np.eye(3), cv2.USAC_MAGSAC, 0.999, 1.0 / f_px)
    if E is None or E.shape != (3, 3) or m.sum() < 25:
        return None, None
    _, R, _, _ = cv2.recoverPose(E, a[wide], b[wide], np.eye(3), mask=m.copy())
    inl = np.zeros(len(f0), bool)
    inl[np.flatnonzero(wide)[m.ravel() > 0]] = True
    return R, inl


def gyro_mean(traj, t0, t1):
    """mean trunk rate over [t0, t1] as the rotation vector / time, in the trunk frame at t0."""
    return (traj.rot(t0).inv() * traj.rot(t1)).as_rotvec() / (t1 - t0)[:, None]


def solve(t, pairs, wide, traj, f_px, T0=T_BC_URDF, fix_lever=False, dt_range=0.6, verbose=True):
    w_c, keep, inl = [], [], []
    for k, (i, j, f0, f1) in enumerate(pairs):
        R, m = pair_rotation(f0, f1, f_px)
        if R is not None:
            w_c.append(Rotation.from_matrix(R.T).as_rotvec() / (t[j] - t[i]))
            keep.append(k)
            inl.append(m)
    w_c = np.array(w_c).reshape(-1, 3)
    ti, tj = np.array([t[pairs[k][0]] for k in keep]), np.array([t[pairs[k][1]] for k in keep])

    def corr(dt):
        ok = traj.covers(ti + dt) & traj.covers(tj + dt)
        if ok.sum() < 50:
            return -1.0
        a, b = np.linalg.norm(gyro_mean(traj, ti[ok] + dt, tj[ok] + dt), axis=1), np.linalg.norm(w_c[ok], axis=1)
        good = b < 6
        return float(np.corrcoef(a[good], b[good])[0, 1])
    if len(w_c) < 80:
        raise SystemExit("only %d usable frame pairs: the drive is too short or the picture has too little texture" % len(w_c))
    grid = np.arange(-dt_range, dt_range + 1e-9, 0.02)
    c = np.array([corr(d) for d in grid])
    fine = np.arange(-0.03, 0.0301, 0.002) + grid[int(np.argmax(c))]
    cf = np.array([corr(d) for d in fine])
    dt = float(fine[int(np.argmax(cf))])
    if cf.max() < 0.6 or abs(dt) > dt_range - 0.03:
        raise SystemExit("camera and gyro rates do not match (best correlation %.2f at %.0f ms): turn more in the drive, and "
                         "check that SLAM was running" % (cf.max(), dt * 1000))
    ok = traj.covers(ti + dt) & traj.covers(tj + dt)
    w_b = np.zeros_like(w_c)
    w_b[ok] = gyro_mean(traj, ti[ok] + dt, tj[ok] + dt)
    use = ok & (np.linalg.norm(w_b, axis=1) > 0.15)
    for _ in range(5):                                    # rate vectors: w_b = R_BC w_c
        R0, _ = Rotation.align_vectors(w_b[use], w_c[use])
        r = np.linalg.norm(w_b - R0.apply(w_c), axis=1)
        use = ok & (np.linalg.norm(w_b, axis=1) > 0.15) & (r < 3 * np.median(r[use]) + 0.02)
    if verbose:
        print("rates: %d pairs, dt %.0f ms (correlation %.3f), mounting rotation from rates: %.1f deg from the URDF" % (
            len(w_c), dt * 1000, cf.max(), np.degrees((R0 * Rotation.from_matrix(T0[:3, :3]).inv()).magnitude())))
    ev = np.sqrt(np.linalg.eigvalsh(np.cov(w_b[use].T)))

    # epipolar refinement
    rng, pid, A, B, TI, TJ = np.random.default_rng(0), [], [], [], [], []
    both = [(pairs[k], np.flatnonzero(inl[n])) for n, k in enumerate(keep) if ok[n]]
    for w in wide:
        c = [t[w[0]] + dt, t[w[1]] + dt]
        if traj.covers(c).all():
            m = pair_rotation(w[2], w[3], f_px)[1]
            if m is not None:
                both.append((w, np.flatnonzero(m)))
    for (i, j, f0, f1), s in both:
        s = rng.choice(s, min(N_TR, len(s)), replace=False)
        A.append(f0[s]), B.append(f1[s]), pid.append(np.full(len(s), len(TI)))
        TI.append(t[i]), TJ.append(t[j])
    A, B, pid, TI, TJ = np.concatenate(A), np.concatenate(B), np.concatenate(pid), np.array(TI), np.array(TJ)

    def residual(x):
        Tbc = se3((Rotation.from_rotvec(x[:3]) * R0).as_matrix(), T0[:3, 3] + x[4:7])
        T_ji = np.linalg.inv(traj.at(TJ + x[3]) @ Tbc) @ (traj.at(TI + x[3]) @ Tbc)
        R, p = T_ji[pid, :3, :3], T_ji[pid, :3, 3]
        q = np.einsum("nij,nj->ni", R, A)                 # ray of frame i seen from frame j
        d = np.linalg.norm(p, axis=1)
        n = np.cross(p, q)                                # epipolar plane normal
        nn = np.linalg.norm(n, axis=1) + 1e-12
        e = np.einsum("ni,ni->n", B, n) / nn * f_px       # distance to the epipolar plane, px
        e = e * np.clip(d / 0.02, 0, 1)                   # below 2 cm of motion the plane is not defined
        # tracks of one pair share their error, so N_TR tracks count as one measurement against the position prior
        return np.r_[np.clip(e, -20, 20), x[4:7] / (1e-6 if fix_lever else LEVER_SD) * np.sqrt(N_TR)]
    x0 = np.r_[0, 0, 0, dt, 0, 0, 0]
    sol = least_squares(residual, x0, loss="soft_l1", f_scale=1.0, x_scale=[0.01, 0.01, 0.01, 0.005, 0.01, 0.01, 0.01],
                        diff_step=1e-4)
    e0, e1 = residual(x0)[:len(A)], residual(sol.x)[:len(A)]
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * max(np.median(np.abs(e1)) * 1.48, 0.1) ** 2
    sd = np.sqrt(np.diag(cov) * N_TR)
    R = (Rotation.from_rotvec(sol.x[:3]) * R0)
    off = (Rotation.from_matrix(T0[:3, :3]).inv() * R).as_rotvec(degrees=True)
    if verbose:
        print("epipolar error (median): %.2f -> %.2f px on %d tracks of %d pairs" % (np.median(abs(e0)), np.median(abs(e1)), len(A), len(TI)))
        print("rotation from the URDF, camera axes x / y / z: %.2f / %.2f / %.2f deg, +- %.2f / %.2f / %.2f (trunk roll / pitch / yaw)" % (
            *off, *np.degrees(sd[:3])))
        print("dt %.1f ms +- %.1f,  camera position moved by %.1f / %.1f / %.1f mm" % (sol.x[3] * 1e3, sd[3] * 1e3, *(sol.x[4:7] * 1e3)))
        print("trunk rate spread, weakest to strongest axis: %.2f / %.2f / %.2f rad/s" % tuple(ev))
        if ev[0] < 0.05:
            print("! almost no rotation about one axis: add roll / pitch to the drive, one mounting angle is weakly determined")
        if np.degrees(sd[:3]).max() > 0.5:
            print("! a mounting angle is uncertain by more than 0.5 deg: repeat the drive with more variety")
    return se3(R.as_matrix(), T0[:3, 3] + sol.x[4:7]), float(sol.x[3]), dict(
        corr=float(cf.max()), epi_px=float(np.median(abs(e1))), sd_deg=np.degrees(sd[:3]).tolist(), sd_dt_ms=float(sd[3] * 1e3),
        rate_spread=ev.tolist(), pairs=len(TI))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--calib", default="calib/headcam.json")
    ap.add_argument("--gap", type=int, default=2, help="frames between the two images of a pair")
    ap.add_argument("--fix_lever", action="store_true", help="keep the camera position of the URDF exactly")
    a = ap.parse_args()
    cam, s = Camera.load(a.calib), Session(a.session)
    traj = Trajectory(s.odom, s.imu)
    t, near, wide = track(s, cam, a.gap)
    T, dt, info = solve(t, near, wide, traj, cam.K[0, 0], fix_lever=a.fix_lever)
    d = json.loads(Path(a.calib).read_text())
    d.update(T_BC=T.tolist(), dt=dt, extr=info, extr_source=str(a.session))
    Path(a.calib).write_text(json.dumps(d, indent=1))
    print("wrote", a.calib)


if __name__ == "__main__":
    main()
