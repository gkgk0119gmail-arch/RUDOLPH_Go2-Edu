"""Closed loop through the real explorer node: deploy/voxel_node.py --live (unchanged, as on the NX) + this fake robot on
the box worlds (world.py). The robot publishes what the NX publishes and walks to /goal_pose the way the learned nav does.

    python -m voxel3d.ros_loop --kind glass --seed 0 --time 240 --domain 91 --chairs 8 --out /tmp/run.json

fake robot -> node   /cloud_registered_body (XT16 model, body frame, 10 Hz), /Odometry (camera_init, 10 Hz + one per scan),
                     /pgo/path (a keyframe per metre / 0.5 rad), /hipan/debug (walker: state 3, cmd, est v, h 0.30, 50 Hz),
                     /rudolph/depth_body (D435i model: 56 x 40 rays, 13 deg down, <= 4 m, 3 Hz; node runs --depth_replay)
node -> fake robot   /goal_pose (the 1 m carrot, 5 Hz), /rudolph/status
nav model            the learned nav as seen on the robot: turn toward the goal (|wz| <= 0.8), forward <= 0.5 m/s scaled by
                     the heading error, slows and turns away from what the depth camera sees within 0.6 m, command
                     smoothing 0.6, stands when it reaches the goal (0.25 m) or no goal came for 2 s (--goal_timeout 2).
body                 0.70 x 0.36 m: three discs (front / middle / rear) must be clear; blocked -> slides along x or y of
                     the world, else stays (the walker's estimated speed drops -> the node's bump detector sees it).
metrics              coverage (GT walkable cells seen by the depth camera / LiDAR within 4 m in line of sight), walked m,
                     stuck s (goal, no motion), spin s (turning on the spot), idle s (no goal), goal jumps (> 1 m),
                     node events (gave up / bump / nothing reachable / SLAM).
Wall-clock time: the node uses time.time(). Run several in parallel with different --domain.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SIM, DEPLOY = HERE.parents[1], HERE.parents[2] / "deploy"
sys.path.insert(0, str(SIM))

from voxel3d import lidar, world as W  # noqa: E402

IMU_IN_BASE = np.array([-0.02557, 0.0, 0.04232])
LIDAR_IN_BASE = np.array([0.1454, 0.0, 0.1331])
CAM_IN_BASE = np.array([0.32, 0.0, 0.055])
BASE_H = 0.30
CAM_PITCH = 0.227
DISCS = (-0.22, 0.0, 0.22)           # body discs along x [m]
DISC_R = 0.19


def add_chairs(w, n, rng):
    """Office chairs in the rooms: seat 0.45-0.50 m on four 4 cm legs 0.40 m apart (the real robot's 12-21 trap)."""
    if n <= 0:
        return
    z0 = w.start[2]
    cells = w.walk_cells[w.start_floor]
    boxes, mats, albs = [w.boxes], [w.mat], [w.albedo]
    k, tries = 0, 0
    while k < n and tries < 500:
        tries += 1
        x, y = cells[int(rng.integers(len(cells)))]
        if math.hypot(x - w.start[0], y - w.start[1]) < 2.5:
            continue
        if not (W.WALL_T < y < w.bounds[3] - W.WALL_T) or 6.0 - 0.3 < y < 8.0 + 0.3:   # not in the corridor
            continue
        s, leg, top = 0.40, 0.04, float(rng.uniform(0.45, 0.50))
        new = [(x, y, top, x + s + leg, y + s + leg, top + 0.06)]
        for dx, dy in ((0, 0), (s, 0), (0, s), (s, s)):
            new.append((x + dx, y + dy, z0, x + dx + leg, y + dy + leg, z0 + top))
        new = np.array(new, float)
        clash = False
        for b in new:
            m = (w.boxes[:, 0] < b[3]) & (w.boxes[:, 3] > b[0]) & (w.boxes[:, 1] < b[4]) & (w.boxes[:, 4] > b[1]) & \
                (w.boxes[:, 5] > z0 + 0.02) & (w.boxes[:, 2] < b[5])
            clash |= bool(m.any())
        if clash:
            continue
        boxes.append(new)
        mats.append(np.zeros(len(new), int))
        albs.append(np.full(len(new), 0.4))
        w.boxes, w.mat, w.albedo = np.concatenate(boxes), np.concatenate(mats), np.concatenate(albs)
        boxes, mats, albs = [w.boxes], [w.mat], [w.albedo]
        k += 1
    w._scenes = None


class Robot:
    def __init__(self, w):
        self.w = w
        self.x, self.y, self.zf, self.yaw = w.start[0], w.start[1], w.start[2], w.start[3]
        self.cmd = np.zeros(3)            # vx vy wz (body)
        self.est = np.zeros(2)
        self.goal, self.goal_t = None, 0.0
        self.back = None                  # (x, y, t) from /rudolph/backout

    def clear(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        low = False
        for d in DISCS:
            px, py = x + c * d, y + s * d
            sup = self.w.support(px, py, self.zf + 0.05, up=0.12)
            if sup is None or abs(sup - self.zf) > 0.12:
                return False
            gap, _ = self.w.body_clear(px, py, self.zf, r=DISC_R)
            if gap < W.GAP_CROUCH + 0.04:                 # the nav crouches (h 0.17) under tables / ducts
                return False
            low = low or gap < W.GAP_STAND - 0.05
        self.low = low
        return True

    def step(self, dt):
        vx, vy, wz = self.cmd
        if getattr(self, "low", False):                   # crouched: half speed
            vx, vy = 0.5 * vx, 0.5 * vy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = (c * vx - s * vy) * dt, (s * vx + c * vy) * dt
        ny = self.yaw + wz * dt
        x0, y0 = self.x, self.y
        if self.clear(self.x + dx, self.y + dy, ny):
            self.x, self.y, self.yaw = self.x + dx, self.y + dy, ny
        elif self.clear(self.x + dx, self.y, ny):
            self.x, self.yaw = self.x + dx, ny
        elif self.clear(self.x, self.y + dy, ny):
            self.y, self.yaw = self.y + dy, ny
        elif self.clear(self.x, self.y, ny):
            self.yaw = ny
        elif self.clear(self.x + dx, self.y + dy, self.yaw):          # the turn is blocked: the legs still step
            self.x, self.y = self.x + dx, self.y + dy
        elif self.clear(self.x + dx, self.y, self.yaw):
            self.x = self.x + dx
        elif self.clear(self.x, self.y + dy, self.yaw):
            self.y = self.y + dy
        mx, my = (self.x - x0) / dt, (self.y - y0) / dt
        self.est = np.array([c * mx + s * my, -s * mx + c * my])

    def base(self):
        return np.array([self.x, self.y, self.zf + BASE_H])

    def R(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def depth_rays(n_c=56, n_r=40, hfov=87.0, vfov=58.0):
    az = np.radians(np.linspace(hfov / 2, -hfov / 2, n_c))
    el = np.radians(np.linspace(vfov / 2, -vfov / 2, n_r))
    E, A = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    cp, sp = math.cos(-CAM_PITCH), math.sin(-CAM_PITCH)        # pitch down
    return d @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]).T


def glossy(o, pts, zf, sc_o, p, rng, max_r=20.0):
    """Specular floor: floor hits at a grazing angle become the mirror image of what the reflected beam meets (below
    the floor), or no return at all. -> (points, kept [N] of the input)"""
    keep = np.ones(len(pts), bool)
    if p <= 0 or len(pts) == 0:
        return pts, keep
    v = pts - o[None]
    L = np.linalg.norm(v, axis=1)
    el = np.degrees(np.arcsin(np.clip(-v[:, 2] / np.maximum(L, 1e-6), -1, 1)))
    fl = (np.abs(pts[:, 2] - zf) < 0.04) & (el > 0) & (el < 15.0) & (rng.random(len(pts)) < p)
    if not fl.any():
        return pts, keep
    i = np.flatnonzero(fl)
    d = v[i] / L[i, None]
    dm = d * np.array([1.0, 1.0, -1.0])
    t_r, _, _ = lidar._first_hit(sc_o, pts[i] + dm * 1e-3, dm, max_r)
    ok = np.isfinite(t_r) & (L[i] + t_r < max_r)
    out = pts.copy()
    out[i[ok]] = o[None] + d[ok] * (L[i[ok]] + t_r[ok])[:, None]
    keep[i[~ok]] = False
    return out[keep], keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="glass")
    ap.add_argument("--glossy", type=float, default=0.0,
                    help="glossy floor (NX 12-21 basement): this share of beams that meet the floor at < 15 deg reflect "
                         "(the return lies below the floor, mirror image) or are lost; 0 = matte")
    ap.add_argument("--floor_fade", type=float, nargs=2, default=None, metavar=("A", "B"),
                    help="depth camera floor returns fade out between A and B m (NX 12-22 glossy basement: 1.5 3.5)")
    ap.add_argument("--slam_err", type=float, nargs=4, default=None, metavar=("P", "L", "J", "Z"),
                    help="SLAM stalls (NX 12-22 basement, a blocking RViz bridge): every ~P s no odometry / scans for L s, "
                         "then the odometry frame is off by N(0, J) m more in x and y and N(0, Z) m in z. The nav works in "
                         "the odometry frame like the real one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chairs", type=int, default=8)
    ap.add_argument("--pcd", default="", help="a real saved map stem (.pcd + _poses.txt) instead of a box world")
    ap.add_argument("--pcd_clear", type=float, default=0.5, help="map obstacles cleared within this of the walked path [m]")
    ap.add_argument("--time", type=float, default=240.0)
    ap.add_argument("--domain", type=int, default=91)
    ap.add_argument("--node_args", default="")
    ap.add_argument("--vmax", type=float, default=0.5)
    ap.add_argument("--goal_timeout", type=float, default=2.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    rng = np.random.default_rng(args.seed + 1000)
    if args.pcd:
        from voxel3d.pcd_world import pcd_world
        w = pcd_world(args.pcd, clear_r=args.pcd_clear)
        args.kind = "pcd:" + Path(args.pcd).name
    else:
        w = W.make_world(args.kind, args.seed, n_victims=0)
        add_chairs(w, args.chairs, rng)
    rob = Robot(w)

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as PathMsg
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Float32MultiArray, String

    rclpy.init()
    node = rclpy.create_node("fake_go2")
    pub_odo = node.create_publisher(Odometry, "/Odometry", 20)
    pub_cloud = node.create_publisher(PointCloud2, "/cloud_registered_body", 5)
    pub_dep = node.create_publisher(PointCloud2, "/rudolph/depth_body", 5)
    pub_dbg = node.create_publisher(Float32MultiArray, "/hipan/debug", 20)
    pub_path = node.create_publisher(PathMsg, "/pgo/path", 2)
    ev = dict(near=0, n_carrot=0, goals=0, jumps=0, gave_up=0, bump=0, nothing=0, home=0, slam=0, off=0, status=[])

    SE = dict(off=np.zeros(3), t0=None, n=0)            # odometry frame = true + off (--slam_err)

    def on_goal(m):
        g = (m.pose.position.x - SE["off"][0], m.pose.position.y - SE["off"][1])
        if rob.goal is not None and math.hypot(g[0] - rob.goal[0], g[1] - rob.goal[1]) > 1.0:
            ev["jumps"] += 1
        if rob.goal is None or math.hypot(g[0] - rob.goal[0], g[1] - rob.goal[1]) > 0.05:
            ev["goals"] += 1
        dg = math.hypot(g[0] - rob.x, g[1] - rob.y)
        ev["near"] += dg < 0.4                    # carrots the nav would take as 'arrived' (< 0.25) or nearly
        ev["n_carrot"] += 1
        if rob.goal is None or math.hypot(g[0] - rob.goal[0], g[1] - rob.goal[1]) > 0.05:
            sup = w.support(g[0], g[1], rob.zf + 0.05, up=0.12)    # a carrot over a drop / hole (no floor there)
            ev["off"] += sup is None or abs(sup - rob.zf) > 0.3
        rob.goal, rob.goal_t = g, time.time()

    def on_status(m):
        s = m.data
        ev["status"].append((round(time.time() - T0, 1), s[:120]))
        for k, key in (("gave up", "gave_up"), ("bump", "bump"), ("nothing reachable", "nothing"),
                       ("exploration complete: nothing", "nothing"), ("exploration complete: walking", "home"), ("SLAM", "slam")):
            if s.startswith(k):
                ev[key] += 1

    node.create_subscription(PoseStamped, "/goal_pose", on_goal, 10)
    node.create_subscription(PoseStamped, "/rudolph/backout", lambda m: setattr(
        rob, "back", (m.pose.position.x - SE["off"][0], m.pose.position.y - SE["off"][1], time.time())), 10)
    node.create_subscription(String, "/rudolph/status", on_status, 20)

    def cloud(pts, stamp):
        m = PointCloud2()
        m.header.frame_id, m.header.stamp = "body", stamp
        m.height, m.width = 1, len(pts)
        m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(("x", "y", "z", "intensity"))]
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 16, 16 * len(pts), True
        m.data = np.ascontiguousarray(pts, np.float32).tobytes()
        return m

    def odom(stamp):
        m = Odometry()
        m.header.frame_id, m.child_frame_id, m.header.stamp = "camera_init", "body", stamp
        p = rob.base() + rob.R() @ IMU_IN_BASE
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = map(float, p + SE["off"])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(rob.yaw / 2), math.cos(rob.yaw / 2)
        pub_odo.publish(m)
        return p

    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    logf = open(args.log, "w") if args.log else subprocess.DEVNULL
    node_py = os.environ.get("VOXEL_NODE_PY", str(DEPLOY / "voxel_node.py"))   # e.g. a wrapper that snapshots the planner
    proc = subprocess.Popen([sys.executable, node_py, "--live", "--depth_replay"] +
                            args.node_args.split(), cwd=str(DEPLOY), env=env, stdout=logf, stderr=subprocess.STDOUT)
    drays = depth_rays()
    cells = w.walk_cells[w.start_floor]
    seen = np.zeros(len(cells), bool)
    kf = []
    stats = dict(walked=0.0, stuck=0.0, spin=0.0, idle=0.0, spin_aim=0.0, spin_block=0.0, spin_back=0.0)
    why = "aim"
    dt = 0.02
    T0 = time.time()
    nxt = dict(odo=0.0, scan=0.5, dep=0.6, dbg=0.0, cov=1.0, kf=0.0)
    still_t = 0.0
    traj = []
    try:
        time.sleep(3.0)                 # node start-up
        T0 = time.time()
        t_last = T0
        while time.time() - T0 < args.time:
            rclpy.spin_once(node, timeout_sec=0.0)
            now = time.time()
            if now - t_last < dt:
                time.sleep(0.002)
                continue
            step = now - t_last
            t_last = now
            t = now - T0
            # ---- nav model
            g = rob.goal
            if g is not None and (now - rob.goal_t > args.goal_timeout or math.hypot(g[0] - rob.x, g[1] - rob.y) < 0.25):
                rob.goal = g = None
            why = "aim"
            if g is None:
                want = np.zeros(3)
                stats["idle"] += step
            else:
                e = math.remainder(math.atan2(g[1] - rob.y, g[0] - rob.x) - rob.yaw, 2 * math.pi)
                wz = float(np.clip(1.5 * e, -0.8, 0.8))
                vx = args.vmax * max(0.0, math.cos(e)) ** 3 * min(1.0, math.hypot(g[0] - rob.x, g[1] - rob.y) / 0.5 + 0.3)
                # depth avoidance: a body-wide lane straight ahead (three rays from the base, 0.2 m apart) sets the
                # speed, so it walks through a doorway it is lined up with; a +-30 deg fan from the camera steers
                # away when the lane is blocked
                op, sc_o, _, _ = lidar.scenes(w)
                c, s_ = math.cos(rob.yaw), math.sin(rob.yaw)
                fwd, lat = np.array([c, s_, 0.0]), np.array([-s_, c, 0.0])
                ob = rob.base() + np.array([0, 0, CAM_IN_BASE[2] - 0.12])
                tl, _, _ = lidar._first_hit(sc_o, np.stack([ob + k * lat for k in (-0.2, 0.0, 0.2)]),
                                            np.tile(fwd, (3, 1)), 1.5)
                lane = float(np.min(np.minimum(tl, 1.5))) - 0.41          # body front 0.41 m ahead of the base
                if lane < 0.45:
                    vx = min(vx, max(0.0, (lane - 0.12) * 1.5))
                if lane < 0.3:
                    why = "block"
                    o = rob.base() + rob.R() @ CAM_IN_BASE
                    a = np.radians(np.linspace(-30, 30, 7)) + rob.yaw
                    d = np.stack([np.cos(a), np.sin(a), np.zeros(7)], 1)
                    th, _, _ = lidar._first_hit(sc_o, o - np.array([0, 0, 0.12]), d, 1.5)
                    th = np.minimum(th, 1.5)
                    side = float(np.mean(th[4:]) - np.mean(th[:3]))       # left free - right free
                    wz = float(np.clip(wz + 0.6 * np.sign(side), -0.8, 0.8))
                want = np.array([vx, 0.0, wz])
            if rob.back is not None and now - rob.back[2] < 0.5:      # the node's back-out: step back along the trail
                bx, by = rob.back[0] - rob.x, rob.back[1] - rob.y
                c, s_ = math.cos(rob.yaw), math.sin(rob.yaw)
                dx, dy = c * bx + s_ * by, -s_ * bx + c * by
                phi = math.atan2(-dy, -dx)
                want = np.array([-0.25 * max(0.0, math.cos(phi)), float(np.clip(0.3 * dy, -0.2, 0.2)),
                                 float(np.clip(0.8 * phi, -0.5, 0.5))])
                stats["idle"] -= step if g is None else 0.0
                why = "back"
            rob.cmd = rob.cmd + 0.6 * (want - rob.cmd)
            x0, y0 = rob.x, rob.y
            rob.step(step)
            sp = math.hypot(rob.x - x0, rob.y - y0) / step
            stats["walked"] += sp * step
            if g is not None and sp < 0.05:
                still_t += step
                if still_t > 3.0:
                    stats["stuck"] += step
            else:
                still_t = 0.0
            if abs(rob.cmd[2]) > 0.3 and sp < 0.1:
                stats["spin"] += step
                stats["spin_" + why] += step
            if t >= nxt.setdefault("traj", 0.0):
                nxt["traj"] = t + 0.5
                traj.append((round(t, 1), round(rob.x, 2), round(rob.y, 2), None if rob.goal is None else
                             (round(rob.goal[0], 2), round(rob.goal[1], 2))))
            stamp = node.get_clock().now().to_msg()
            if args.slam_err:
                P_, L_, J_, Z_ = args.slam_err
                if SE["t0"] is None:
                    SE["t0"] = t + P_ * (0.5 + rng.random())
                if t >= SE["t0"] + L_:                      # the stall ends: SLAM comes back somewhere else
                    SE["off"] = SE["off"] + np.array([rng.normal(0, J_), rng.normal(0, J_), rng.normal(0, Z_)])
                    SE["t0"], SE["n"] = t + P_ * (0.5 + rng.random()), SE["n"] + 1
                    ev.setdefault("slam_log", []).append([round(t, 1)] + [round(float(v), 2) for v in SE["off"]])
                if t >= SE["t0"]:                           # stalled: no odometry, no scans, no depth
                    nxt["odo"], nxt["scan"], nxt["dep"] = t + 0.1, t + 0.1, t + 1 / 3.0
            # ---- sensors
            if t >= nxt["dbg"]:
                nxt["dbg"] = t + 0.02
                d = np.zeros(80, np.float32)
                d[0] = 3
                d[1:4], d[4] = rob.cmd, BASE_H
                d[6:8], d[9] = rob.est, BASE_H
                d[13] = math.atan2(math.sin(rob.yaw), math.cos(rob.yaw))      # IMU yaw (the Go2's rpy[2])
                pub_dbg.publish(Float32MultiArray(data=d.tolist()))
            if t >= nxt["odo"]:
                nxt["odo"] = t + 0.1
                odom(stamp)
            if t >= nxt["scan"]:
                nxt["scan"] = t + 0.1
                imu = odom(stamp)
                lo = rob.base() + rob.R() @ LIDAR_IN_BASE
                s = lidar.scan(w, (lo[0], lo[1], rob.zf, rob.yaw), az_step=0.36, mode="strongest", max_r=20.0,
                               rng=rng, h_sensor=lo[2] - rob.zf)
                xyz, inten = s["xyz"], s["intensity"]
                if args.glossy > 0:
                    _, sc_o, _, _ = lidar.scenes(w)
                    xyz, k = glossy(lo, xyz, rob.zf, sc_o, args.glossy, rng)
                    inten = inten[k]
                p = (xyz - imu) @ rob.R()
                pub_cloud.publish(cloud(np.c_[p, inten], stamp))
            if t >= nxt["dep"]:
                nxt["dep"] = t + 1 / 3.0
                o = rob.base() + rob.R() @ CAM_IN_BASE
                dr = drays @ rob.R().T
                op, sc_o, gl, sc_g = lidar.scenes(w)
                th, _, _ = lidar._first_hit(sc_o, o, dr, 4.0)
                ok = np.isfinite(th) & (th > 0.25)
                pw = o + dr[ok] * th[ok, None]
                if args.glossy > 0:
                    pw, _ = glossy(o, pw, rob.zf, sc_o, args.glossy, rng, max_r=6.0)
                if args.floor_fade:
                    # NX 12-22 basement bag: D435i floor returns median 1.3 m, 90 % within 2.5 m, none past 3.4 m
                    a, b = args.floor_fade
                    rr = np.hypot(pw[:, 0] - o[0], pw[:, 1] - o[1])
                    fl = np.abs(pw[:, 2] - rob.zf) < 0.04
                    pw = pw[~fl | (rng.random(len(pw)) < np.clip((b - rr) / (b - a), 0.0, 1.0))]
                pb = (pw - rob.base()) @ rob.R() - IMU_IN_BASE
                pub_dep.publish(cloud(np.c_[pb, np.zeros(len(pb))], stamp))
                # coverage: walkable cells within 4 m in the camera's view, in line of sight
                v = cells - np.array([o[0], o[1]])
                r = np.hypot(v[:, 0], v[:, 1])
                ang = np.abs(np.remainder(np.arctan2(v[:, 1], v[:, 0]) - rob.yaw + np.pi, 2 * np.pi) - np.pi)
                cand = np.flatnonzero(~seen & (r < 4.0) & (r > 0.3) & (ang < math.radians(43)))
                if len(cand):
                    tgt = np.c_[cells[cand], np.full(len(cand), rob.zf + 0.05)]
                    dv = tgt - o
                    L = np.linalg.norm(dv, axis=1)
                    th2, _, _ = lidar._first_hit(sc_o, o, dv / L[:, None], 4.5)
                    seen[cand[th2 >= L - 0.15]] = True
            if t >= nxt["kf"]:
                nxt["kf"] = t + 1.0
                p = rob.base()
                if not kf or math.hypot(p[0] - kf[-1][0], p[1] - kf[-1][1]) > 1.0 or \
                        abs(math.remainder(rob.yaw - kf[-1][3], 2 * math.pi)) > 0.5:
                    kf.append((p[0], p[1], p[2], rob.yaw))
                pm = PathMsg()
                pm.header.frame_id, pm.header.stamp = "camera_init", stamp
                for q in kf:
                    ps = PoseStamped()
                    ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, q[:3])
                    ps.pose.orientation.z, ps.pose.orientation.w = math.sin(q[3] / 2), math.cos(q[3] / 2)
                    pm.poses.append(ps)
                pub_path.publish(pm)
            if t >= nxt["cov"]:
                nxt["cov"] = t + 30.0
                print("t %4.0f  cov %.2f  walked %.1f  stuck %.0f  spin %.0f  idle %.0f  goals %d jumps %d  gave_up %d "
                      "bump %d nothing %d" % (t, seen.mean(), stats["walked"], stats["stuck"], stats["spin"],
                                              stats["idle"], ev["goals"], ev["jumps"], ev["gave_up"], ev["bump"],
                                              ev["nothing"]), flush=True)
    finally:
        proc.send_signal(2)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
    res = dict(kind=args.kind, slam_stalls=SE["n"], seed=args.seed, chairs=args.chairs, time=args.time, cov=float(seen.mean()),
               **{k: round(v, 1) for k, v in stats.items()}, **{k: ev[k] for k in ev if k != "status"},
               status=ev["status"][-40:], traj=traj, end=(round(rob.x, 2), round(rob.y, 2)))
    print(json.dumps({k: v for k, v in res.items() if k != "status"}))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
