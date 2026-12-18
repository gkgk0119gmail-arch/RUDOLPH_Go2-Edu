"""Shared code of the splat tools: session loading, clocks, trajectory, camera model (desktop side, numpy / scipy / cv2 / av).

Frames: W = SLAM world (gravity up), B = trunk IMU (FAST-LIO body), C = camera, OpenCV axes (x right, y down, z forward).
T_AB maps B coordinates to A. Camera times in a session are 'raw' until the calibrated offset is added:
    time on the IMU / odometry clock = frame_times + dt
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

W, H = 1280, 720
STEP = 0.005                                              # rec_ros.py cloud unit
# URDF: base -> front_camera (0.32715, -0.00003, 0.04297), base -> imu (-0.02557, 0, 0.04232), no rotation
T_BC_URDF = np.eye(4)
T_BC_URDF[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
T_BC_URDF[:3, 3] = [0.35272, -0.00003, 0.00065]


def se3(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def pose7_to_T(p):
    p = np.atleast_2d(p)
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = Rotation.from_quat(p[:, 3:7]).as_matrix(), p[:, :3]
    return T


# ---------------------------------------------------------------- camera model
class Camera:
    """kind 'fisheye' (cv2.fisheye, 4 coefficients) or 'radtan' (cv2 pinhole + 5 coefficients)."""

    def __init__(self, K, D, kind="fisheye", size=(W, H)):
        self.K, self.D, self.kind, self.size = np.asarray(K, float), np.asarray(D, float).ravel(), kind, tuple(size)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["K"], d["D"], d["kind"], d["size"])

    def project(self, P):
        """camera-frame points [n, 3] (z > 0) -> pixels [n, 2]."""
        P = np.asarray(P, float).reshape(-1, 1, 3)
        if not len(P):
            return np.zeros((0, 2))
        f = cv2.fisheye.projectPoints if self.kind == "fisheye" else cv2.projectPoints
        return f(P, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)

    def rays(self, uv):
        """pixels [n, 2] -> unit rays [n, 3]."""
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        if self.kind == "fisheye":
            n = cv2.fisheye.undistortPoints(uv, self.K, self.D).reshape(-1, 2)
        else:
            crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)         # the default 5 rounds are too few
            n = cv2.undistortPointsIter(uv, self.K, self.D, None, None, crit).reshape(-1, 2)
        r = np.c_[n, np.ones(len(n))]
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def undistort_maps(self, f, size):
        """maps to an ideal pinhole image with focal length f (px), principal point in the middle."""
        Kn = np.array([[f, 0, size[0] / 2 - 0.5], [0, f, size[1] / 2 - 0.5], [0, 0, 1.0]])
        fn = cv2.fisheye.initUndistortRectifyMap if self.kind == "fisheye" else cv2.initUndistortRectifyMap
        m = fn(self.K, self.D, np.eye(3), Kn, tuple(size), cv2.CV_32FC1)
        return Kn, m


# ---------------------------------------------------------------- session
class Session:
    def __init__(self, path, ros=True):
        self.dir = Path(path)
        rows = list(csv.DictReader(open(self.dir / "cam_frames.csv")))
        self.frames = {k: np.array([int(r[k]) for r in rows], np.int64)
                       for k in ("recv_ns", "rtp", "offset", "size", "key", "lost")}
        if not ros:
            return
        self.imu = self._bin("imu.bin", 7)
        self.odom = self._bin("odom.bin", 8)
        c = np.genfromtxt(self.dir / "clouds.csv", delimiter=",", skip_header=1).reshape(-1, 3)
        self.cloud_t, self.cloud_off, self.cloud_n = c[:, 0], c[:, 1].astype(int), c[:, 2].astype(int)
        p = self.dir / "pgo.npz"
        self.pgo = dict(np.load(p)) if p.exists() else None

    def _bin(self, name, n):
        a = np.fromfile(self.dir / name, "<f8")
        a = a[:len(a) // n * n].reshape(-1, n)
        a = a[np.isfinite(a).all(1)]
        a = a[np.argsort(a[:, 0], kind="stable")]
        return a[np.r_[True, np.diff(a[:, 0]) > 1e-6]]

    def cloud(self, i):
        """scan i in B: xyz [n, 3] m, intensity [n]."""
        dt = np.dtype([("p", "<i2", 3), ("i", "u1")])
        a = np.fromfile(self.dir / "clouds.bin", dt, self.cloud_n[i], offset=int(self.cloud_off[i]) * dt.itemsize)
        return a["p"] * STEP, a["i"]

    def images(self, want=None):
        """yields (index, BGR). Frames after a packet loss are broken until the next key frame: they are skipped."""
        import av
        want = None if want is None else set(int(i) for i in want)
        last = len(self.frames["size"]) if want is None else (max(want) + 1 if want else 0)
        codec = av.CodecContext.create("h264", "r")
        codec.options = {"flags": "low_delay"}
        ok = self.intact()
        with open(self.dir / "cam.h264", "rb") as f:
            for i in list(range(last)) + [None]:
                if i is None:
                    out = codec.decode(None)
                else:
                    pkt = av.Packet(f.read(int(self.frames["size"][i])))
                    pkt.pts = pkt.dts = i
                    try:
                        out = codec.decode(pkt)
                    except av.FFmpegError:
                        continue
                for fr in out:
                    if fr.pts is not None and ok[fr.pts] and (want is None or fr.pts in want):
                        yield int(fr.pts), fr.to_ndarray(format="bgr24")

    def intact(self):
        ok, good = np.zeros(len(self.frames["key"]), bool), False
        for i, (k, l) in enumerate(zip(self.frames["key"], self.frames["lost"])):
            good = (l == 0 or bool(k)) and (good or bool(k))
            ok[i] = good
        return ok

    def frame_times(self):
        return frame_times(self.frames["recv_ns"] * 1e-9, self.frames["rtp"] / 90000.0)


def frame_times(recv, rtp):
    """Smooth frame times on the NX clock: the rtp clock (no jitter) mapped by a line onto the fastest receptions.

    Network delay is only ever added, so the line runs along the lower edge of recv - rtp. The constant delay that is left
    (capture + encoding) is what calib_cam_imu.py measures as dt."""
    recv, rtp = np.asarray(recv, float), np.asarray(rtp, float)
    x = rtp - rtp[0]
    if len(x) < 10 or np.any(np.diff(x) <= 0):
        raise ValueError("the camera's rtp clock does not increase: cannot build frame times")
    y = recv - recv[0] - x
    rate = np.polyfit(x, recv - recv[0], 1)[0]
    if abs(rate - 1) > 0.01:
        raise ValueError("rtp clock runs at %.3f of the NX clock: not a 90 kHz capture clock" % rate)
    bins = np.minimum((x / 5.0).astype(int), max(int(x[-1] / 5.0) - 1, 0))      # lowest delay in every 5 s
    lo = np.array([np.flatnonzero(bins == b)[np.argmin(y[bins == b])] for b in np.unique(bins)])
    a, b = np.polyfit(x[lo], y[lo], 1) if x[-1] > 20 else (0.0, 0.0)
    return recv[0] + x * (1 + a) + b + np.percentile((y - a * x - b)[lo], 10)


# ---------------------------------------------------------------- trajectory
class Trajectory:
    """B pose in W at any time: FAST-LIO poses (10 Hz), the rotation in between from the gyro (the trunk shakes at 2-4 Hz).

    correct() adds the loop closures: the pose-graph keyframes move the odometry, interpolated over time."""

    def __init__(self, odom, imu=None):
        self.t = odom[:, 0]
        self.T = pose7_to_T(odom[:, 1:])
        self.slerp = Slerp(self.t, Rotation.from_matrix(self.T[:, :3, :3]))
        self.fix = None
        self.gyro = None
        if imu is not None and len(imu) > 10:
            t = imu[:, 0]
            dR = Rotation.from_rotvec(0.5 * (imu[1:, 1:4] + imu[:-1, 1:4]) * np.diff(t)[:, None]).as_matrix()
            R = np.empty((len(t), 3, 3))
            R[0] = np.eye(3)
            for i in range(len(dR)):
                R[i + 1] = R[i] @ dR[i]
            self.gyro = Slerp(t, Rotation.from_matrix(R))
            self.gyro_t = t

    def rot(self, t):
        R = self.slerp(t)
        if self.gyro is None:
            return R
        k = np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2)
        t0, t1 = self.t[k], self.t[k + 1]
        ok = (t0 >= self.gyro_t[0]) & (t1 <= self.gyro_t[-1])
        if not ok.any():
            return R
        k, t0, t1, tt = k[ok], t0[ok], t1[ok], t[ok]
        G0inv = self.gyro(t0).inv()
        R0, R1 = Rotation.from_matrix(self.T[k, :3, :3]), Rotation.from_matrix(self.T[k + 1, :3, :3])
        end = (R0 * G0inv * self.gyro(t1)).inv() * R1                 # what the gyro misses by the next pose
        w = ((tt - t0) / (t1 - t0))[:, None]
        q = R.as_quat()
        q[ok] = (R0 * G0inv * self.gyro(tt) * Rotation.from_rotvec(end.as_rotvec() * w)).as_quat()
        return Rotation.from_quat(q)

    def covers(self, t):
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2)
        return (t >= self.t[0]) & (t <= self.t[-1]) & (self.t[k + 1] - self.t[k] < 0.5)

    def at(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = self.rot(t).as_matrix()
        for i in range(3):
            T[:, i, 3] = np.interp(t, self.t, self.T[:, i, 3])
        if self.fix is not None:
            ft, fr, fp = self.fix
            tc = np.clip(t, ft[0], ft[-1])
            F = np.tile(np.eye(4), (len(t), 1, 1))
            F[:, :3, :3] = fr(tc).as_matrix()
            F[:, :3, 3] = np.stack([np.interp(tc, ft, fp[:, i]) for i in range(3)], 1)
            T = F @ T
        return T

    def correct(self, pgo):
        """returns a short text about what was applied."""
        P, st = pgo["path"], pgo["stamp"]
        inside = (st >= self.t[0]) & (st <= self.t[-1])         # keyframes from before the recording are in the path too
        src = "keyframe stamps"
        if inside.sum() < 2:                     # stamps not filled in by the PGO node: use when each keyframe first came
            st, src = pgo["seen_t"], "arrival times (the PGO path has no usable stamps)"
            inside = (st >= self.t[0]) & (st <= self.t[-1])
            inside &= np.r_[np.diff(st) > 0.05, True]           # many at once = older ones, only the newest has this time
        use = np.flatnonzero(inside)
        use = use[np.r_[True, np.diff(st[use]) > 1e-3]] if len(use) else use
        if len(use) < 2:
            return "no loop-closure correction (%d usable keyframes)" % len(use)
        F = pose7_to_T(P[use]) @ np.linalg.inv(Trajectory.at(self, st[use]))
        self.fix = (st[use], Slerp(st[use], Rotation.from_matrix(F[:, :3, :3])), F[:, :3, 3])
        d = np.linalg.norm(F[:, :3, 3] - F[0, :3, 3], axis=1)
        return "loop-closure correction from %d keyframes, %s, correction changes by up to %.2f m" % (len(use), src, d.max())


def load_calib(path):
    """camera + extrinsic + time offset written by the two calibration tools into one json."""
    d = json.loads(Path(path).read_text())
    cam = Camera(d["K"], d["D"], d["kind"], d["size"])
    if "T_BC" not in d:
        print("! no extrinsic calibration in %s: using the URDF camera position and dt = 0" % path)
    return cam, np.array(d.get("T_BC", T_BC_URDF.tolist())), float(d.get("dt", 0.0))


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.CV_32F).var())
