"""Smoke test of deploy/local_height_node.py without a robot: fake FAST-LIO, D435i and /hipan/debug topics of a robot walking up
a stair; the published grid is scored against the stair. Needs ROS2 and real time, off the robot's network:

    source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
    (cd deploy && python3 local_height_node.py) &  python3 sim/tests/voxel3d/ros_local_height.py --secs 25
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray

R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "sim"), str(R / "deploy")]
import local_height as LH  # noqa: E402
from local_height_node import CAM_IN_BASE, IMU_IN_BASE, LID_IN_BASE, OPT  # noqa: E402
from voxel3d import lidar, near_stairs as NS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--secs", type=float, default=25)
ap.add_argument("--down", action="store_true")
a = ap.parse_args()
up = not a.down
w, H, L = NS.make(up, 0.16)
sc = lidar.scenes(w)[1]
W_, H_, F = 212, 120, 105.0
v, u = np.mgrid[0:H_, 0:W_]
DC = np.stack([(u.ravel() - 106) / F, (v.ravel() - 60) / F, np.ones(u.size)], 1) @ (LH.rot_rpy(0, 0.227, 0) @ OPT).T
DL = lidar._rays(0.72, 0.0)[0]
rclpy.init()
n = rclpy.create_node("fake_walker")
got = []
n.create_subscription(Float32MultiArray, "/hipan/local_map", lambda m: got.append((time.time(), np.array(m.data))), 2)
po, pc = n.create_publisher(Odometry, "/Odometry", 10), n.create_publisher(PointCloud2, "/cloud_registered_body", 2)
pd, pi = n.create_publisher(Image, "/camera/depth/image_rect_raw", 2), n.create_publisher(CameraInfo, "/camera/depth/camera_info", 2)
pb = n.create_publisher(Float32MultiArray, "/hipan/debug", 5)
yaw = 0.0 if up else math.pi
x, z, t0, res, k, rng = (-1.6 if up else L + 1.6), (0.0 if up else H), time.time(), [], 0, np.random.default_rng(0)
hist, cov = [], []
while time.time() - t0 < a.secs:
    tk = time.time()
    if tk - t0 > 3:
        x += math.cos(yaw) * 0.35 * 0.1
    c = math.cos(yaw)
    zf, zr = NS.ground(w, x + c * .19, 0, z), NS.ground(w, x - c * .19, 0, z)
    z, pitch = (zf + zr) / 2, -math.atan2(zf - zr, .38)
    base, Rt = np.array([x, 0, z + .34]), LH.rot_rpy(0, pitch, yaw)
    st = n.get_clock().now().to_msg()
    o = Odometry(); o.header.stamp, o.header.frame_id = st, "camera_init"
    q = base + Rt @ IMU_IN_BASE
    o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, q)
    cp, sp, cy, sy = math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    r = o.pose.pose.orientation; r.w, r.x, r.y, r.z = cp * cy, -sp * sy, sp * cy, cp * sy
    d = [0.0] * 80; d[0], d[9], d[12] = 3.0, 0.34, pitch
    pb.publish(Float32MultiArray(data=d)); po.publish(o)
    t, _, _ = lidar._first_hit(sc, base + Rt @ LID_IN_BASE, DL @ Rt.T, 12.0)
    ok = np.isfinite(t)
    p = (LID_IN_BASE + (t[ok] + rng.normal(0, .015, ok.sum()))[:, None] * DL[ok] - IMU_IN_BASE).astype(np.float32)
    m = PointCloud2(height=1, width=len(p), point_step=12, row_step=12 * len(p), data=p.tobytes(),
                    fields=[PointField(name=s, offset=4 * i, datatype=7, count=1) for i, s in enumerate("xyz")])
    m.header.stamp, m.header.frame_id = st, "body"; pc.publish(m)
    nr = np.linalg.norm(DC, axis=1)
    t, _, _ = lidar._first_hit(sc, base + Rt @ CAM_IN_BASE, (DC / nr[:, None]) @ Rt.T, 6.0)
    zz = np.where(np.isfinite(t), t / nr, 0); zz = np.where(zz > 0, zz + rng.normal(0, .003 + .004 * zz ** 2), 0)
    im = Image(height=H_, width=W_, encoding="16UC1", step=2 * W_, data=(zz.clip(0) * 1000).astype(np.uint16).tobytes()); im.header.stamp = st
    ci = CameraInfo(width=W_, height=H_, k=[F, 0., 106., 0., F, 60., 0., 0., 1.]); pd.publish(im); pi.publish(ci)
    hist.append((time.time(), x, z + .34))
    ng = len(got)
    while time.time() - tk < 0.1:
        rclpy.spin_once(n, timeout_sec=0.005)
    if len(got) > ng and tk - t0 > 3:
        g = got[-1][1]
        tr = np.array([NS._gt(w, x + c * gx, c * gy, base[2]) for gx, gy in LH.GRID]) - base[2]
        ok = g[144:] > 0
        cov.append(ok.mean()); res.append(np.abs(g[:144] - tr)[ok])
e = np.concatenate(res)
print("maps %d in %.0f s, known %.0f %%, error median %.1f cm, > 5 cm %.0f %%" % (len(got), a.secs, 100 * np.mean(cov), 100 * np.median(e), 100 * (e > .05).mean()))
