"""Smoke test of deploy/voxel_node.py without a robot: fake FAST-LIO topics from a box world, the fake robot follows
the node's /rudolph/voxel_path (the real one gets /goal_pose and has its own local planner). Not a unit test (needs ROS2 and real time). Keep it off the robot's network:

    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
    (cd deploy && python3 voxel_node.py --live --min_scans 2) &
    python3 sim/tests/voxel3d/ros_smoke.py --kind edge --seed 1 --secs 60
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float32MultiArray, String

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voxel3d import lidar, world as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="edge")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--secs", type=float, default=60.0)
a = ap.parse_args()
w = W.make_world(a.kind, a.seed)
x0, y0, z0, yaw = w.start
x, y, z = x0, y0, z0
H, LID = 0.342, np.array([0.17, 0.0, 0.09])              # IMU above the feet, LiDAR in the IMU frame
rclpy.init()
n = rclpy.create_node("fake_robot")
got, goal = dict(terrain=0, cloud=0, path=0, goal=0, status=[]), [None]


def count(k):
    def f(m):
        got[k] += 1
    return f


def on_path(m):
    got["path"] += 1
    P = np.array([(q.pose.position.x + x0, q.pose.position.y + y0) for q in m.poses])
    goal[0] = P[int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y))):]


n.create_subscription(OccupancyGrid, "/rudolph/terrain", count("terrain"), 2)
n.create_subscription(PointCloud2, "/rudolph/voxel_cloud", count("cloud"), 2)
n.create_subscription(PathMsg, "/rudolph/voxel_path", on_path, 2)
n.create_subscription(PoseStamped, "/goal_pose", count("goal"), 2)
n.create_subscription(String, "/rudolph/status", lambda m: got["status"].append(m.data), 10)
p_o, p_c = n.create_publisher(Odometry, "/Odometry", 10), n.create_publisher(PointCloud2, "/cloud_registered_body", 5)
p_d, p_j = n.create_publisher(Float32MultiArray, "/hipan/debug", 5), n.create_publisher(String, "/rudolph/clue_json", 5)
rng, t0, k, walked, blocked, sent = np.random.default_rng(0), time.time(), 0, 0.0, 0, False
dt = 0.2
while time.time() - t0 < a.secs:
    tick = time.time()
    v = 0.0
    moved = False
    while goal[0] is not None and len(goal[0]) > 1 and math.hypot(goal[0][0][0] - x, goal[0][0][1] - y) < 0.15:
        goal[0] = goal[0][1:]
    if goal[0] is not None:
        dx, dy = goal[0][0][0] - x, goal[0][0][1] - y
        e = math.remainder(math.atan2(dy, dx) - yaw, 2 * math.pi)
        yaw += float(np.clip(e, -dt, dt))
        if abs(e) < 0.4 and math.hypot(dx, dy) > 0.1:
            nx, ny = x + 0.6 * dt * math.cos(yaw), y + 0.6 * dt * math.sin(yaw)
            nz = w.support(nx, ny, z)
            v = 0.6
            if nz is None or nz < z - W.FALL_DZ:
                print("FALL at", x, y)
                break
            if w.body_clear(nx, ny, nz, r=0.12)[0] >= W.GAP_CROUCH:
                walked += 0.6 * dt
                moved = True
                x, y, z = nx, ny, nz
            else:
                blocked += 1
    st = n.get_clock().now().to_msg()
    o = Odometry()
    o.header.stamp, o.header.frame_id = st, "camera_init"
    q = o.pose.pose
    q.position.x, q.position.y, q.position.z = x - x0, y - y0, z - z0
    q.orientation.z, q.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    p_o.publish(o)
    c, s = math.cos(yaw), math.sin(yaw)
    p_d.publish(Float32MultiArray(data=[3.0, v, 0.0, 0.0, 0.3, 0.0, v if moved else 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, yaw]))
    # the scan is taken at the LiDAR's own position, then written in the IMU (body) frame
    sc = lidar.scan(w, (x + c * LID[0], y + s * LID[0], z, yaw), mode="strongest", rng=rng, h_sensor=H + LID[2])
    d = sc["xyz"] - np.array([x, y, z + H])
    b = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2], sc["intensity"]].astype(np.float32)
    m = PointCloud2()
    m.header.stamp, m.header.frame_id = st, "body"
    m.height, m.width, m.point_step, m.row_step = 1, len(b), 16, 16 * len(b)
    m.fields = [PointField(name=f, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, f in enumerate(("x", "y", "z", "intensity"))]
    m.data = b.tobytes()
    p_c.publish(m)
    if not sent and time.time() - t0 > 8:
        sent = True
        p_j.publish(String(data='{"utterance":"clue","anchor":"reporter","certainty":"high","count":1,"direction_deg":0,'
                                '"distance_m":10,"floor":null,"floor_rel":null,"semantic":[]}'))
    while time.time() - tick < dt:
        rclpy.spin_once(n, timeout_sec=0.01)
    k += 1
print("scans sent", k, "walked %.1f m, %d blocked ticks" % (walked, blocked), {q: v for q, v in got.items()})
