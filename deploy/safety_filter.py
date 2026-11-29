"""Collision guard between the pilot (remote sticks or the nav student) and the HiPAN low level (NX: py3.8, numpy 1.17).

Blocks only what the robot cannot pass (same rule as the sim check, sim/go2_lab/hipan_nav.py SafetyFilter):
  * floor clutter up to 0.14 m (the low student's trained step height) -> walkable, nothing happens
  * overhead gap >= 0.51 m -> nothing happens; 0.31-0.51 m -> the body height is capped at gap - 0.20 m (creep, no stop)
  * gap < 0.31 m, or a ground obstacle in [0.14, 0.31) m (walls) -> speed towards it goes to 0 within 0.1 m,
    linear slow-down from 0.5 m
  * unknown cells are passable (never seen = no reason to stop), turning in place and motion away are never touched
Sim (3 world seeds x 480 robots, v6c): nav + 2 m carrot 87.4 -> 88.9 % success, a blind path pilot's falls 18 -> 12 %.

Map: deploy/clearance_map.py ClearanceGrid on FAST-LIO /cloud_registered, SHORT memory (last --memory_s, 5 s): an
obstacle must be seen in >= 3 of those scans; people who walk away are forgotten (a saved map keeps their trails on the
robot's own path, which is why replaying a saved PCD is no test of this filter). The XT16 does not see low things next
to the body; 5 s at 0.5 m/s still remembers them from 2.5 m away. No "trajectory = free" rule here (a person may stand
on the old path). Floor = body z - 0.042 (IMU above base) - the low policy's own height estimate (/hipan/debug est[3]; 0.30 in HOLD).
Map tilt: FAST-LIO's world frame is the IMU attitude at SLAM start (started lying: 2026-11-29 the map was ~4 deg off
gravity, the floor 0.2 m off at 3 m and every sector "blocked"). Points and poses are levelled with C = R_true R_lio^T,
R_true = the robot IMU's roll / pitch (gravity) with LIO's yaw, averaged while standing (HOLD) only.

Output /hipan/safety (Float32MultiArray) = [scale(16), hcap(16), hcap_here]: sector i = body-frame direction
2 pi i / 16 (0 = forward, counter-clockwise). The C++ node applies it with -p safety:=shadow|on.

    python3 safety_filter.py                 # node (10 Hz), logs to logs/safety_<time>.npz
    python3 safety_filter.py --replay MAP.pcd POSES.txt   # offline: false slow-downs / stops along a walked path
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from clearance_map import BLOCK, CREEP, GAP_CROUCH, ClearanceGrid

S_SECT = 16
LOOK, STOP, TOP = 0.5, 0.10, 0.20
FX = np.linspace(-0.30, 0.40, 8)
FY = np.linspace(-0.16, 0.16, 5)
FX, FY = [a.ravel() for a in np.meshgrid(FX, FY, indexing="ij")]
OFFS = np.linspace(0.0, LOOK, 6)
H_HOLD = 0.30  # node HOLD stand height (sim default pose); the policy estimate is 0 there
IMU_Z = 0.042  # FAST-LIO body = Go2 trunk IMU, 0.042 m above base_link (URDF imu_joint)
WIN = 1.6  # m around the robot that has to be classified (footprint reach 0.4 + look 0.5 + margin)


def quat_mat(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rpy_mat(r, p, yw):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(yw), math.sin(yw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def orthonormal(M):
    u, _, vt = np.linalg.svd(M)
    return u @ vt


def passable_gap(cls, gap):
    """Per cell: 0 = blocked, overhead gap (m) for creep cells, 9 = free / unknown."""
    g = np.full(cls.shape, 9.0)
    g[cls == CREEP] = gap[cls == CREEP]
    g[cls == BLOCK] = 0.0
    return g


def sector_limits(grid, x, y, yaw):
    """[scale(S), hcap(S), hcap_here] for a robot at (x, y, yaw) on a ClearanceGrid."""
    w = int(round(WIN / grid.res))
    r, c = grid.cell(x, y)
    r0, r1, c0, c1 = max(r - w, 0), min(r + w + 1, grid.n), max(c - w, 0), min(c + w + 1, grid.n)
    cls, gap = grid.classes((r0, r1, c0, c1))
    g = passable_gap(cls, gap)
    th = 2 * np.pi * np.arange(S_SECT) / S_SECT
    dx, dy = np.cos(th), np.sin(th)                                     # body frame
    bx = FX[None, None, :] + OFFS[None, :, None] * dx[:, None, None]    # [S, O, F]
    by = FY[None, None, :] + OFFS[None, :, None] * dy[:, None, None]
    cy, sy = math.cos(yaw), math.sin(yaw)
    wx, wy = x + cy * bx - sy * by, y + sy * bx + cy * by
    rr = ((wy - grid.y0) / grid.res).astype(np.int64) - r0
    cc = ((wx - grid.x0) / grid.res).astype(np.int64) - c0
    inside = (rr >= 0) & (rr < r1 - r0) & (cc >= 0) & (cc < c1 - c0)
    gv = np.where(inside, g[np.clip(rr, 0, r1 - r0 - 1), np.clip(cc, 0, c1 - c0 - 1)], 9.0)
    gmin = gv.min(2)                                                     # [S, O]
    blocked = gmin < GAP_CROUCH
    blocked[:, 0] = False                                                # the spot it stands on: never a freeze
    first = np.where(blocked, OFFS[None, :], 1e3).min(1)
    scale = np.clip((first - STOP) / (LOOK - STOP), 0.0, 1.0)
    ok = np.where(gmin < GAP_CROUCH, 9.0, gmin)                          # blocked cells stop, they never crouch
    hcap = np.maximum(ok.min(1) - TOP, 0.12)
    here = max(float(ok[:, 0].min()) - TOP, 0.12)
    return scale, np.minimum(hcap, 9.0), min(here, 9.0)


class ShortMemory:
    """Scans older than memory_s are forgotten, EXCEPT bins the XT16 cannot see right now (within blind_r of the sensor
    and below blind_z above the floor): those are kept until the robot has moved so that they are visible again (a
    synthetic run without this drove into a 0.25 m box it had stopped in front of, once the box had been in the blind
    zone for 5 s). A cell's low part is dropped with its upper part, so a person who walked off is forgotten."""

    def __init__(self, grid, memory_s=2.0, blind_r=1.6, blind_z=0.30):
        from collections import deque

        self.g, self.mem, self.memory_s, self.blind_r, self.blind_z = grid, deque(), memory_s, blind_r, blind_z

    def add(self, keys, now, sensor_xy):
        if keys is not None and len(keys):
            self.mem.append((now, keys))
        g = self.g
        while self.mem and now - self.mem[0][0] > self.memory_s:
            _, k = self.mem.popleft()
            cell, b = k // g.nb, k % g.nb
            r, c = cell // g.n, cell % g.n
            x, y = g.x0 + (c + 0.5) * g.res, g.y0 + (r + 0.5) * g.res
            z = (b + 0.5) * g.bin_h - g.lo                         # above the trajectory floor
            blind = (np.hypot(x - sensor_xy[0], y - sensor_xy[1]) < self.blind_r) & (z < self.blind_z)
            g.remove_scan(k[~blind])
            if blind.any():
                # a cell whose upper (visible) part this scan saw but the map no longer holds = the object left
                # (a person): drop its low part too. Low-only objects (boxes) and walls (upper part still seen) stay.
                tall = np.unique(cell[(z >= self.blind_z)])
                if len(tall):
                    up = g.hits.reshape(g.n * g.n, g.nb)[tall][:, int(round((self.blind_z + g.lo) / g.bin_h)):]
                    gone = tall[(up >= g.min_scans).sum(1) == 0]
                    left = blind & np.isin(cell, gone)
                    g.remove_scan(k[left])
                    blind &= ~left
                if blind.any():
                    self.mem.append((now, k[blind]))              # re-checked after another memory_s


def replay(pcd, poses_txt, every=3, floor_below=None):
    """Walk a recorded trajectory over its own map: any slow-down / stop in the walking direction is a false one
    (the robot did walk there). Pseudo-scans = map points within 8 m of each pose (frozen map noise in every scan:
    pessimistic)."""
    from clearance_map import ClearanceGrid as G

    pts = read_pcd(pcd)
    P = np.loadtxt(poses_txt)
    xyz = P[:, 1:4] if P.shape[1] >= 8 else P[:, :3]
    if floor_below is None:  # the recording's own walker height: floor = mode of the points 1-3 m around the poses
        rel = []
        for i in range(0, len(xyz), max(len(xyz) // 20, 1)):
            d = np.hypot(pts[:, 0] - xyz[i, 0], pts[:, 1] - xyz[i, 1])
            h, e = np.histogram(pts[(d > 1) & (d < 3), 2] - xyz[i, 2], bins=np.arange(-1, 0.2, 0.025))
            rel.append(e[h.argmax()] + 0.0125)
        floor_below = -float(np.median(rel))
        print("floor %.3f m below the pose (map)" % floor_below)
    grid = G(size_m=160, res=0.1, center_xy=tuple(xyz[:, :2].mean(0)), min_scans=3, use_trail=False)
    for i in range(0, len(xyz), every):
        x, y, z = xyz[i]
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        sel = pts[d < 8.0]
        grid.add_pose(x, y, z, 0.0, z - floor_below)
        grid.add_scan(sel[np.random.rand(len(sel)) < 0.5])
    rows = []
    for i in range(1, len(xyz) - 1):
        v = xyz[i + 1, :2] - xyz[i - 1, :2]
        if np.hypot(*v) < 0.05:
            continue
        yaw = math.atan2(v[1], v[0])                                     # travel direction = sector 0
        t = time.time()
        sc, hc, _ = sector_limits(grid, xyz[i, 0], xyz[i, 1], yaw)
        rows.append((sc[0], hc[0], (time.time() - t) * 1e3))
    a = np.array(rows)
    print("poses %d  false stop (scale 0) %d  false slow (<1) %d  height capped %d (min cap %.2f)  %.1f ms/call" % (
        len(a), (a[:, 0] == 0).sum(), (a[:, 0] < 1).sum(), (a[:, 1] < 0.30).sum(), a[:, 1].min(), a[:, 2].mean()))
    return a


def read_pcd(path):
    with open(path, "rb") as f:
        head = {}
        while True:
            ln = f.readline().decode("ascii", "ignore").strip()
            k, _, v = ln.partition(" ")
            head[k] = v.split()
            if k == "DATA":
                break
        fields, size, cnt = head["FIELDS"], [int(s) for s in head["SIZE"]], [int(c) for c in head.get("COUNT", ["1"] * len(head["FIELDS"]))]
        n = int(head["POINTS"][0])
        if head["DATA"][0] == "ascii":
            a = np.loadtxt(f, max_rows=n)
            return a[:, [fields.index(k) for k in "xyz"]].astype(np.float32)
        step = sum(s * c for s, c in zip(size, cnt))
        raw = np.frombuffer(f.read(n * step), np.uint8).reshape(n, step)
        off = np.cumsum([0] + [s * c for s, c in zip(size, cnt)])[:-1]
        return np.stack([raw[:, off[fields.index(k)]:off[fields.index(k)] + 4].copy().view("<f4")[:, 0] for k in "xyz"], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", nargs=2, metavar=("PCD", "POSES"))
    ap.add_argument("--map_size", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--memory_s", type=float, default=2.0)
    args = ap.parse_args()
    if args.replay:
        replay(*args.replay)
        return

    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Float32MultiArray

    rclpy.init()
    node = rclpy.create_node("hipan_safety")
    st = dict(pose=None, grid=None, h=None, applied=None, mem=None, rp=None, C=np.eye(3), nC=0)
    log = {k: [] for k in ("t", "pose", "scale", "hcap", "here", "ms", "applied")}

    def on_dbg(m):
        # [state, cmd(5), est(5: vx vy vz h roll), roll, pitch, yaw, ...]; est h is 0 outside the policy (HOLD)
        d = m.data
        if len(d) < 13:
            return
        state = int(d[0])
        st["h"] = float(d[9]) if d[9] > 0.05 else (H_HOLD if state == 2 else None)
        # IMU roll / pitch (gravity) only while standing still (HOLD): walking, the 50 Hz IMU and the 10 Hz LIO pose
        # are out of phase and the estimate ran off to 4-5 deg on a level map (2026-11-29 second drive)
        st["rp"] = (float(d[11]), float(d[12])) if state == 2 else None

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = quat_mat(q.x, q.y, q.z, q.w)
        if st["rp"] is not None:  # map tilt: LIO attitude vs the robot's gravity-referenced IMU roll / pitch
            yaw_l = math.atan2(R[1, 0], R[0, 0])
            C = rpy_mat(st["rp"][0], st["rp"][1], yaw_l) @ R.T
            k = min(st["nC"], 200)
            st["C"] = orthonormal((k * st["C"] + C) / (k + 1))   # running mean: the tilt is fixed at SLAM start
            st["nC"] += 1
        C = st["C"]
        x, y, z = C @ np.array([p.x, p.y, p.z])
        Rl = C @ R
        yaw = math.atan2(Rl[1, 0], Rl[0, 0])
        if st["grid"] is None:
            st["grid"] = ClearanceGrid(size_m=args.map_size, res=0.1, center_xy=(x, y), min_scans=3, use_trail=False)
        st["pose"] = (x, y, z, yaw)
        st["grid"].add_pose(x, y, z, yaw, None if st["h"] is None else z - IMU_Z - st["h"])

    def on_cloud(m):
        if st["grid"] is None or st["pose"] is None:
            return
        off = {f.name: f.offset for f in m.fields}
        dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                       "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
        a = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
        xyz = np.stack([a["x"], a["y"], a["z"]], 1) @ st["C"].T   # levelled (map tilt removed)
        if st["mem"] is None:
            st["mem"] = ShortMemory(st["grid"], args.memory_s)
        keys = st["grid"].add_scan(xyz[np.isfinite(xyz).all(1)], sensor_xy=st["pose"][:2])
        st["mem"].add(keys, time.time(), st["pose"][:2])

    def on_applied(m):
        st["applied"] = list(m.data)

    node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 10)
    node.create_subscription(Odometry, "/Odometry", on_odom, 10)
    node.create_subscription(PointCloud2, "/cloud_registered", on_cloud, 5)
    node.create_subscription(Float32MultiArray, "/hipan/safety_applied", on_applied, 10)
    pub = node.create_publisher(Float32MultiArray, "/hipan/safety", 10)
    print("safety filter: /cloud_registered + /Odometry -> /hipan/safety (%d sectors, stop %.2f m, look %.2f m)" % (S_SECT, STOP, LOOK), flush=True)
    t_last, t_print, acts = 0.0, 0.0, 0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.time()
            if st["pose"] is None or now - t_last < 1.0 / args.rate:
                continue
            t_last = now
            x, y, _, yaw = st["pose"]
            t0 = time.time()
            sc, hc, here = sector_limits(st["grid"], x, y, yaw)
            ms = (time.time() - t0) * 1e3
            pub.publish(Float32MultiArray(data=[float(v) for v in sc] + [float(v) for v in hc] + [float(here)]))
            ap_ = st["applied"]
            if ap_ is not None and (ap_[12] < 0.999 or ap_[10] < ap_[5] - 1e-4):
                acts += 1
            for k, v in (("t", now), ("pose", st["pose"]), ("scale", sc), ("hcap", hc), ("here", here), ("ms", ms),
                         ("applied", ap_ if ap_ is not None else [np.nan] * 14)):
                log[k].append(v)
            if now - t_print > 1.0:
                t_print = now
                blk = [i for i in range(S_SECT) if sc[i] < 1]
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, st["C"][2, 2]))))
                msg = "sectors limited %s  hcap fwd %.2f here %.2f  %.0f ms  map tilt %.1f deg" % (blk or "-", min(hc[0], 9), here, ms, tilt)
                if ap_ is not None:
                    msg += "  | node mode %d raw v %.2f %.2f h %.2f -> v %.2f %.2f h %.2f  (would act %d ticks)" % (
                        ap_[0], ap_[2], ap_[3], ap_[5], ap_[7], ap_[8], ap_[10], acts)
                print(msg, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        out = Path(__file__).parent / "logs" / time.strftime("safety_%Y%m%d_%H%M%S.npz")
        out.parent.mkdir(exist_ok=True)
        np.savez(out, **{k: np.array(v, dtype=float) for k, v in log.items() if len(v)})
        print("log ->", out)


if __name__ == "__main__":
    main()
