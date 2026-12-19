"""Height grid around the feet for the stair walker v8dp, 10 Hz (ROS2; NX). NOT yet run on the robot.

    python3 local_height_node.py            # publishes /hipan/local_map; only a walker started with the v8dp weights reads it
in : /cloud_registered_body + /Odometry (FAST-LIO), /camera/depth/image_rect_raw + camera_info (D435i), /hipan/debug (IMU
     roll / pitch, base height: gravity level and the ground under the feet at the start)
out: /hipan/local_map      Float32MultiArray[288], see local_height.py. Nothing is sent when odometry or depth is stale: the
                           walker then goes on without a map after 0.35 s (and must not climb)
     /hipan/local_points   the known cells, odometry frame (rviz)
"""
import argparse
import bisect
import math
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray

from local_height import GRID, NearField, rot_rpy

IMU_IN_BASE = np.array([-0.02557, 0.0, 0.04232])                     # FAST-LIO body = IMU
LID_IN_BASE = np.array([0.1454, 0.0, 0.1331])
CAM_IN_BASE = np.array([0.32, 0.0, 0.055])
OPT = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])                # optical frame (z ahead, x right) -> camera_link


def quat_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Poses:
    """Odometry history with gravity-level attitude: yaw from FAST-LIO, roll / pitch from the Go2 IMU."""

    def __init__(self):
        self.t, self.p = [], []

    def add(self, t, pos, yaw, roll, pitch):
        if self.t and t <= self.t[-1]:
            return
        if self.p:
            yaw = self.p[-1][3] + math.remainder(yaw - self.p[-1][3], 2 * math.pi)                  # unwrapped
        self.t.append(t)
        self.p.append(np.array([*pos, yaw, roll, pitch]))
        if len(self.t) > 40:
            del self.t[0], self.p[0]

    def at(self, t, ahead=0.12):
        """Pose at time t -> (base position, R base -> odom, yaw) or None; up to ``ahead`` s past the newest = extrapolated."""
        if len(self.t) < 2 or t < self.t[0] or t > self.t[-1] + ahead:
            return None
        i = min(max(bisect.bisect_left(self.t, t), 1), len(self.t) - 1)
        a = (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
        q = self.p[i - 1] + a * (self.p[i] - self.p[i - 1])
        R = rot_rpy(q[4], q[5], q[3])
        return q[:3] - R @ IMU_IN_BASE, R, q[3]


def depth_points(d, K, size, pitch, rows=48, cols=64, zmin=0.28, zmax=3.0, left_pad=0.0):
    """uint16 depth [mm] -> points in the base frame (a coarse pixel grid, median-free: the map needs 3 hits per bin)."""
    v = np.linspace(2, d.shape[0] - 3, rows).astype(int)
    u = np.linspace(2 + left_pad * d.shape[1], d.shape[1] - 3, cols).astype(int)
    z = d[v[:, None], u[None]].astype(float) * 1e-3
    sx, sy = d.shape[1] / size[0], d.shape[0] / size[1]
    x = (u[None] - K[2] * sx) / (K[0] * sx) * z
    y = (v[:, None] - K[5] * sy) / (K[4] * sy) * z
    ok = (z > zmin) & (z < zmax)
    return np.stack([x[ok], y[ok], z[ok]], 1) @ (rot_rpy(0, pitch, 0) @ OPT).T + CAM_IN_BASE


def crop_body(p):
    """Trunk and legs out (base frame). The forward legs swing to x ~ 0.45."""
    return p[~((np.abs(p[:, 0]) < 0.50) & (np.abs(p[:, 1]) < 0.28) & (p[:, 2] > -0.45) & (p[:, 2] < 0.25))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth_topic", default="/camera/depth/image_rect_raw")
    ap.add_argument("--cam_pitch", type=float, default=0.227, help="D435i down tilt [rad]")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--no_lidar", action="store_true")
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node("local_height")
    lock, PO, M = threading.Lock(), Poses(), NearField()
    S = dict(cloud=None, depth=None, K=None, dbg=None, seeded=False, t_ok=0.0, ms=[], warn=0.0)
    sec = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731

    def on_dbg(m):
        if len(m.data) > 12:
            S["dbg"] = (time.time(), int(m.data[0]), float(m.data[9]), float(m.data[11]), float(m.data[12]))

    def on_odom(m):
        p, q = m.pose.pose.position, quat_R(m.pose.pose.orientation)
        d = S["dbg"]
        rp = (d[3], d[4]) if d and time.time() - d[0] < 0.1 else (math.atan2(q[2, 1], q[2, 2]), -math.asin(max(-1, min(1, q[2, 0]))))
        with lock:
            PO.add(sec(m.header), (p.x, p.y, p.z), math.atan2(q[1, 0], q[0, 0]), *rp)

    n.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 5)
    n.create_subscription(Odometry, "/Odometry", on_odom, 20)
    n.create_subscription(PointCloud2, "/cloud_registered_body", lambda m: S.__setitem__("cloud", m), 2)
    n.create_subscription(Image, a.depth_topic, lambda m: S.__setitem__("depth", m), 2)
    n.create_subscription(CameraInfo, a.depth_topic.rsplit("/", 1)[0] + "/camera_info",
                          lambda m: S.__setitem__("K", (np.array(m.k), (m.width, m.height))), 2)
    pub = n.create_publisher(Float32MultiArray, "/hipan/local_map", 2)
    pts_pub = n.create_publisher(PointCloud2, "/hipan/local_points", 1)

    def feed(pb, t):
        with lock:
            po = PO.at(t)
        if po is None or not len(pb):
            return False
        base, R, _ = po
        S["org"] = base
        return base, pb @ R.T + base, R

    def tick():
        t0 = time.time()
        cl, S["cloud"] = S["cloud"], None
        dp, S["depth"] = S["depth"], None
        with lock:
            now = PO.at(PO.t[-1]) if len(PO.t) > 1 else None
            fresh = bool(PO.t) and abs(n.get_clock().now().nanoseconds * 1e-9 - PO.t[-1]) < 0.4
        if now is None or not fresh:
            return
        if not S["seeded"]:                                           # standing: the ground under the feet, never seen by a sensor
            d = S["dbg"]
            if d is None or d[1] not in (2, 3):
                return
            M.seed(now[0], now[0][2] - (d[2] if 0.1 < d[2] < 0.4 else 0.30))
            S["seeded"] = True
        if cl is not None and not a.no_lidar:
            off = {f.name: f.offset for f in cl.fields}
            q = np.frombuffer(bytes(cl.data), np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                              "offsets": [off[k] for k in "xyz"], "itemsize": cl.point_step}), count=cl.width * cl.height)
            p = np.stack([q["x"], q["y"], q["z"]], 1).astype(float)
            p = p[np.isfinite(p).all(1) & (np.abs(p[:, :2]).max(1) < 3.0)] + IMU_IN_BASE
            r = feed(crop_body(p), sec(cl.header))
            if r:
                M.add(r[1], r[0])
                M.carve(r[1], r[0] + r[2] @ LID_IN_BASE, r[0])
        if dp is not None and S["K"] is not None:
            d = np.frombuffer(bytes(dp.data), np.uint16).reshape(dp.height, dp.width)
            r = feed(crop_body(depth_points(d, S["K"][0], S["K"][1], a.cam_pitch)), sec(dp.header))
            if r:
                M.add(r[1], r[0])
                M.carve(r[1], r[0] + r[2] @ CAM_IN_BASE, r[0])
                S["t_ok"] = t0
        if t0 - S["t_ok"] > 0.4:                                      # without depth the near cells are unseen or old
            if t0 - S["warn"] > 2:
                S["warn"] = t0
                n.get_logger().warn("no usable depth: no height map sent")
            return
        g = M.grid(now[0], now[2])
        pub.publish(Float32MultiArray(data=g.tolist()))
        S["ms"].append((time.time() - t0) * 1e3)
        if len(S["ms"]) >= 50:
            n.get_logger().info("grid known %.0f %%, %.0f ms mean, %.0f ms max" % (100 * g[144:].mean(), np.mean(S["ms"]), max(S["ms"])))
            S["ms"] = []
        ok = g[144:] > 0
        c, s = math.cos(now[2]), math.sin(now[2])
        q = np.stack([now[0][0] + c * GRID[ok, 0] - s * GRID[ok, 1], now[0][1] + s * GRID[ok, 0] + c * GRID[ok, 1], now[0][2] + g[:144][ok]], 1).astype(np.float32)
        m = PointCloud2(height=1, width=len(q), point_step=12, row_step=12 * len(q), is_dense=True, data=q.tobytes(),
                        fields=[PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, k in enumerate("xyz")])
        m.header.frame_id, m.header.stamp = "camera_init", n.get_clock().now().to_msg()
        pts_pub.publish(m)

    n.create_timer(1.0 / a.hz, tick)
    n.get_logger().info("local height map -> /hipan/local_map at %.0f Hz" % a.hz)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
