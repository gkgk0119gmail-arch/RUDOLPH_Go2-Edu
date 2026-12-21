#!/usr/bin/env python3
"""Gravity-level frame for the SLAM map: TF level -> map (or -> camera_init without go2_pgo).

FAST-LIO's map frame (camera_init) is the IMU frame at SLAM start, not level, and its attitude also drifts while the robot
walks: NX 2026-12-21 20:28, robot started lying (body pitched 3.3 deg), 10 s after standing up the odometry's attitude was
8 deg off the Go2 IMU's gravity (body-frame scans + Go2 IMU gave a floor flat to 0.1 deg, so the LiDAR extrinsic is fine).
The RViz map looked tilted and the explorer's goal arrows (levelled by the Go2 IMU, z = 0 on the floor) sat under or over
the SLAM floor.

Here: up vector u = R_odom * R_imu^T * z (gravity 'up' seen in camera_init, the Go2 IMU's roll / pitch are gravity
referenced), median over the last --window s with the body upright; R = shortest rotation taking u to +z (no yaw).
TF level -> map = (R, z offset): level z = 0 on the floor (from the walker's body height on /hipan/debug while walking,
else --z0 = IMU height above the floor lying). RViz Fixed Frame 'level'; voxel_node publishes its maps in 'level'.

    python3 level_tf.py [--window 120] [--z0 0.11]
"""
import argparse
import collections
import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

ap = argparse.ArgumentParser()
ap.add_argument("--window", type=float, default=120.0, help="median of the up vector over this many seconds")
ap.add_argument("--z0", type=float, default=0.11, help="IMU height above the floor at SLAM start (robot lying) [m]")
ap.add_argument("--imu_above_base", type=float, default=0.042)
ap.add_argument("--rate", type=float, default=10.0)
args, _ = ap.parse_known_args()


def quat_R(q):
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_z(u):
    """Shortest rotation taking unit vector u to +z."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(u, z), float(np.dot(u, z))
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def R_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


rclpy.init()
node = rclpy.create_node("rudolph_level_tf")
log = node.get_logger()
be = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
imus = collections.deque(maxlen=400)                     # (t, R_imu)
ups = collections.deque()                                # (t, u in camera_init, odom z)
floor = collections.deque(maxlen=600)                    # (t, camera_init z of the floor under the body)
S = dict(h=None, h_t=-1.0, state=-1, R=None, said=0.0)
tf_buf = Buffer()
TransformListener(tf_buf, node)
br = TransformBroadcaster(node)


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def on_imu(m):
    imus.append((stamp(m), quat_R(m.orientation)))


def on_dbg(m):
    d = m.data
    if len(d) > 12:                                      # [state, cmd 5, est 5 (vx vy vz h roll), roll, pitch, ...]
        S["state"], S["h"] = int(d[0]), float(d[9]) if d[9] > 0.05 else 0.3
        S["h_t"] = node.get_clock().now().nanoseconds * 1e-9


def on_odom(m):
    if not imus:
        return
    t = stamp(m)
    ti, Ri = min(imus, key=lambda a: abs(a[0] - t))
    if abs(ti - t) > 0.05 or Ri[2, 2] < math.cos(math.radians(30)):   # stale, or body not upright (fallen, lifted)
        return
    Ro = quat_R(m.pose.pose.orientation)
    u = Ro @ (Ri.T @ np.array([0.0, 0.0, 1.0]))
    p = m.pose.pose.position
    ups.append((t, u, np.array([p.x, p.y, p.z])))
    while ups and t - ups[0][0] > args.window:
        ups.popleft()
    now = node.get_clock().now().nanoseconds * 1e-9
    if S["state"] == 3 and S["h"] is not None and now - S["h_t"] < 0.5:   # walking: the floor is h + IMU offset below
        floor.append((t, np.array([p.x, p.y, p.z]) - (args.imu_above_base + S["h"]) * u))


def publish():
    if len(ups) < 5:
        return
    U = np.array([a[1] for a in ups])
    u = np.median(U, 0)
    u /= np.linalg.norm(u)
    R = rot_to_z(u)                                      # camera_init -> level (rotation part)
    if floor:
        zf = float(np.median([(R @ f)[2] for _, f in floor]))
    else:
        zf = -args.z0                                    # lying at SLAM start: camera_init origin z0 above the floor
    parent_child = ("level", "map")
    Rm = R
    try:                                                 # go2_pgo: map -> camera_init is planar (x, y, z, yaw)
        tr = tf_buf.lookup_transform("map", "camera_init", rclpy.time.Time()).transform
        q = tr.rotation
        Rmc = quat_R(q)
        Rm = R @ Rmc.T                                   # map -> level: undo the planar yaw, then level
        off = R @ (-(Rmc.T @ np.array([tr.translation.x, tr.translation.y, tr.translation.z])))
    except Exception:
        parent_child = ("level", "camera_init")
        off = np.zeros(3)
    m = TransformStamped()
    m.header.stamp = node.get_clock().now().to_msg()
    m.header.frame_id, m.child_frame_id = parent_child
    m.transform.translation.x, m.transform.translation.y = float(off[0]), float(off[1])
    m.transform.translation.z = float(off[2] - zf)
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = R_quat(Rm)
    br.sendTransform(m)
    now = node.get_clock().now().nanoseconds * 1e-9
    if now - S["said"] > 30.0:
        S["said"] = now
        log.info("SLAM map tilt %.1f deg (from %d samples), floor at camera_init z %.2f%s -> TF %s -> %s"
                 % (math.degrees(math.acos(min(1.0, u[2]))), len(ups), zf, "" if floor else " (start guess)",
                    *parent_child))


node.create_subscription(Imu, "/go2/imu", on_imu, be)
node.create_subscription(Odometry, "/Odometry", on_odom, 20)
node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 10)
node.create_timer(1.0 / args.rate, publish)
log.info("level_tf: TF level -> map (gravity from the Go2 IMU, window %.0f s)" % args.window)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
