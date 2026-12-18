#!/usr/bin/env python3
"""Record what the splat needs from SLAM (runs on the NX, ROS 2 Foxy, rclpy + numpy). No rosbag: plain arrays.

    imu.bin        float64 [t, gx, gy, gz, ax, ay, az]             /go2/imu, trunk IMU frame, ~500 Hz
    odom.bin       float64 [t, x, y, z, qx, qy, qz, qw]            /Odometry (FAST-LIO, trunk IMU pose), ~10 Hz
    clouds.bin     int16 x, y, z in 5 mm steps + uint8 intensity   /cloud_registered_body, --scan_hz scans per second
    clouds.csv     t, offset (points), n
    pgo.npz        path [k, 7] (last /pgo/path), stamp [k], seen_t [k], seen_pose [k, 7] (time / pose when keyframe k first came)
All times are seconds on the NX clock (LiDAR uses receive time, see config/hesai_xt16_config.yaml use_timestamp_type 1).

    python3 rec_ros.py <out_dir> [--scan_hz 2] [--seconds 60]
"""
import argparse
import os
import signal
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2

STEP = 0.005


def sec(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def pose7(p):
    q = p.orientation
    return [p.position.x, p.position.y, p.position.z, q.x, q.y, q.z, q.w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scan_hz", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f = {k: open(os.path.join(a.out, k), "wb") for k in ("imu.bin", "odom.bin", "clouds.bin")}
    fc = open(os.path.join(a.out, "clouds.csv"), "w")
    fc.write("t,offset,n\n")
    S = dict(imu=0, odom=0, scan=0, pts=0, t_scan=-1e9, t_save=0.0, path=None, stamp=None, seen_t=[], seen=[])
    stop = []

    def on_imu(m):
        g, c = m.angular_velocity, m.linear_acceleration
        f["imu.bin"].write(np.array([sec(m.header), g.x, g.y, g.z, c.x, c.y, c.z], "<f8").tobytes())
        S["imu"] += 1

    def on_odom(m):
        f["odom.bin"].write(np.array([sec(m.header)] + pose7(m.pose.pose), "<f8").tobytes())
        S["odom"] += 1

    def on_scan(m):
        t = sec(m.header)
        if 0 <= t - S["t_scan"] < 1.0 / a.scan_hz - 0.02:
            return
        S["t_scan"] = t
        off = {x.name: x.offset for x in m.fields}
        names = [n for n in ("x", "y", "z", "intensity") if n in off]
        dt = np.dtype({"names": names, "formats": ["<f4"] * len(names), "offsets": [off[n] for n in names],
                       "itemsize": m.point_step})
        p = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
        xyz = np.stack([p["x"], p["y"], p["z"]], 1)
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz) < 60).all(1)
        out = np.zeros(int(ok.sum()), np.dtype([("p", "<i2", 3), ("i", "u1")]))
        out["p"] = np.round(xyz[ok] / STEP)
        if "intensity" in names:
            out["i"] = np.clip(np.nan_to_num(p["intensity"][ok]), 0, 255)
        f["clouds.bin"].write(out.tobytes())
        fc.write("%.6f,%d,%d\n" % (t, S["pts"], len(out)))
        S["pts"] += len(out)
        S["scan"] += 1

    def save_path():
        if S["path"] is not None:
            tmp = os.path.join(a.out, "pgo_tmp.npz")
            np.savez(tmp, path=S["path"], stamp=S["stamp"], seen_t=np.array(S["seen_t"]), seen_pose=np.array(S["seen"]))
            os.replace(tmp, os.path.join(a.out, "pgo.npz"))

    def on_path(m):
        P = np.array([pose7(p.pose) for p in m.poses], float).reshape(-1, 7)
        if len(P) < len(S["seen"]):
            S["seen_t"], S["seen"] = [], []
            node.get_logger().warn("the PGO path got shorter: SLAM was restarted, this recording is not usable as one map")
        for k in range(len(S["seen"]), len(P)):
            S["seen_t"].append(time.time())
            S["seen"].append(P[k])
        S["path"], S["stamp"] = P, np.array([sec(p.header) for p in m.poses])

    rclpy.init()
    for sig in (signal.SIGINT, signal.SIGTERM):       # after init: rclpy installs its own SIGINT handler
        signal.signal(sig, lambda *_: stop.append(1))
    node = rclpy.create_node("gs_recorder")
    node.create_subscription(Imu, "/go2/imu", on_imu, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/Odometry", on_odom, qos_profile_sensor_data)
    node.create_subscription(PointCloud2, "/cloud_registered_body", on_scan, qos_profile_sensor_data)
    node.create_subscription(Path, "/pgo/path", on_path, 2)
    t0 = time.time()
    while rclpy.ok() and not stop and not (a.seconds and time.time() - t0 > a.seconds):
        rclpy.spin_once(node, timeout_sec=0.2)
        if time.time() - S["t_save"] > 5:
            S["t_save"] = time.time()
            save_path()
            [x.flush() for x in f.values()]
            fc.flush()
    save_path()
    [x.close() for x in f.values()]
    fc.close()
    dt = max(time.time() - t0, 1e-6)
    print("ros: imu %d (%.0f Hz), odom %d (%.1f Hz), scans %d (%.1f MB), pgo keyframes %d" % (
        S["imu"], S["imu"] / dt, S["odom"], S["odom"] / dt, S["scan"], S["pts"] * 7 / 1e6, len(S["seen"])))


if __name__ == "__main__":
    main()
