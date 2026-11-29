"""Shared 2.5D terrain node (NX, ROS2 foxy, python 3.8): FAST-LIO scans + go2_pgo keyframes -> /rudolph/terrain.

    python3 terrain_node.py                     # started with SLAM by the panel (remote.sh start slam)

out: /rudolph/terrain  nav_msgs/OccupancyGrid, frame map, 0.1 m, BLOCK 100 / CREEP 60 / FREE 0 / UNKNOWN -1, every 1 s
     (window around everything seen). Used by run_hipan_nav.py --planner (TerrainPlanner) and rudolph_search.py.
     /rudolph/terrain_cloud  PointCloud2 (x y z intensity), the 2.5D view for rviz, every 2 s: one point per known
     cell at the obstacle top (BLOCK, intensity 0), the overhead gap (CREEP, 1), the floor (FREE, 2).
in : /cloud_registered_body + /Odometry (FAST-LIO, same stamps), /pgo/path (optimized keyframes, map frame),
     TF map -> camera_init (go2_pgo), TF body -> hesai_lidar (static, LiDAR origin for free-space rays),
     /hipan/debug (optional: the low policy's base height -> floor under the robot).
See terrain.py for the cleaning (multi-scan, free-space carving, blobs, trail) and the loop-closure rebuild.
Levelling: FAST-LIO's frame is as tilted as the robot was when SLAM started (lying down: 4-6 deg -> the floor 0.2-0.7 m
off at 3-4 m and ground clutter would read as obstacles). While the low policy stands (/hipan/debug state HOLD /
POLICY) C = R(IMU roll, IMU pitch, LIO yaw) R_lio^T is averaged (same as safety_filter.py); after 100 samples it is
frozen, applied to every point / pose, and the terrain restarts once. Without /hipan/debug: no levelling.
Without go2_pgo (no /pgo/path) everything stays in camera_init coordinates, published as 'map' with T = identity.
"""
import argparse
import collections
import math
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray

from terrain import OCC_VALUES, TerrainMap

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=float, default=80.0, help="terrain square [m] around the start")
ap.add_argument("--scan_hz", type=float, default=5.0, help="scans processed per second (FAST-LIO gives 10)")
ap.add_argument("--period", type=float, default=1.0, help="publish every [s]")
ap.add_argument("--rebuild_every", type=float, default=5.0, help="loop-closure rebuild at most this often [s]")
ap.add_argument("--max_rays", type=int, default=3000, help="free-space rays per scan (CPU)")
ap.add_argument("--odom_frame", default="camera_init")
ap.add_argument("--imu_above_base", type=float, default=0.042, help="FAST-LIO body (trunk IMU) above base_link [m]")
ap.add_argument("--base_h", type=float, default=0.30, help="base height when the policy estimate is missing [m]")
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node("rudolph_terrain")
log = node.get_logger()
from tf2_ros import Buffer, TransformListener  # noqa: E402

tf_buf = Buffer()
tf_lis = TransformListener(tf_buf, node)
S = dict(T=(0.0, 0.0, 0.0, 0.0), kf=np.zeros((0, 4)), h=None, lidar=None, tm=None, n=0, t_scan=0.0,
         kf_clear={},                 # keyframe -> body height above the floor when it was made (crouching changes it)
         kf_max=0, reset=False, t_rebuild=0.0,
         rp=None, C=np.eye(3), Csum=np.zeros((3, 3)), nC=0, C_fixed=False)
odoms = collections.OrderedDict()            # stamp -> (R 3x3, t 3)
scans = collections.deque(maxlen=3)
lock = threading.Lock()


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def quat_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def rpy_mat(r, p, yw):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(yw), math.sin(yw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def on_odom(m):
    p = m.pose.pose.position
    R = quat_R(m.pose.pose.orientation)
    if not S["C_fixed"] and S["rp"] is not None:          # map tilt: LIO attitude vs gravity-referenced IMU
        S["Csum"] += rpy_mat(S["rp"][0], S["rp"][1], math.atan2(R[1, 0], R[0, 0])) @ R.T
        S["nC"] += 1
        if S["nC"] >= 100:
            u, _, vt = np.linalg.svd(S["Csum"] / S["nC"])
            C = u @ vt
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, C[2, 2]))))
            with lock:
                S["C"], S["C_fixed"], S["reset"] = C, True, "levelled"
            log.info("levelled: FAST-LIO frame is %.1f deg off gravity -> corrected, terrain restarts" % tilt)
    with lock:
        odoms[round(stamp(m), 4)] = (S["C"] @ R, S["C"] @ np.array([p.x, p.y, p.z]))
        while len(odoms) > 60:
            odoms.popitem(last=False)


def on_scan(m):
    now = time.time()
    if now - S["t_scan"] < 1.0 / args.scan_hz:
        return
    S["t_scan"] = now
    off = {f.name: f.offset for f in m.fields}
    dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                   "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
    a = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    xyz = xyz[np.isfinite(xyz).all(1)]
    # the robot's own trunk and legs (body = trunk IMU): drop a box around it
    own = (np.abs(xyz[:, 0]) < 0.50) & (np.abs(xyz[:, 1]) < 0.30) & (xyz[:, 2] > -0.55) & (xyz[:, 2] < 0.30)
    scans.append((round(stamp(m), 4), xyz[~own]))


def level_map(P):
    """Map-frame positions (N, 3) levelled with C (C acts in the odometry frame: map = T o odom)."""
    if not S["C_fixed"]:
        return P
    tx, ty, tz, a = S["T"]
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    t = np.array([tx, ty, tz])
    return (P - t) @ (Rz @ S["C"] @ Rz.T).T + t


def on_path(m):
    kf = np.array([(p.pose.position.x, p.pose.position.y, p.pose.position.z, yaw_of(p.pose.orientation))
                   for p in m.poses]).reshape(-1, 4)
    if len(kf):
        kf[:, :3] = level_map(kf[:, :3])
    with lock:
        # SLAM restarted (go2_pgo starts a new path): the old keyframe ids mean other places now -> start over
        if S["kf_max"] > 10 and len(kf) < 0.5 * S["kf_max"]:
            S["reset"] = "SLAM restarted (the PGO path went from long to short)"
        S["kf_max"] = max(S["kf_max"], len(kf)) if not S["reset"] else len(kf)
        S["kf"] = kf


def on_dbg(m):
    if len(m.data) > 9 and m.data[9] > 0.05:
        S["h"] = float(m.data[9])
    if len(m.data) > 12:     # [state, cmd 5, est 5, roll, pitch, yaw, ...]; IMU roll / pitch only while standing
        S["rp"] = (float(m.data[11]), float(m.data[12])) if int(m.data[0]) in (2, 3) else None


node.create_subscription(Odometry, "/Odometry", on_odom, 20)
node.create_subscription(PointCloud2, "/cloud_registered_body", on_scan, 5)
node.create_subscription(PathMsg, "/pgo/path", on_path, 2)
node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 5)
pub = node.create_publisher(OccupancyGrid, "/rudolph/terrain", 1)
pub_cloud = node.create_publisher(PointCloud2, "/rudolph/terrain_cloud", 1)


def cloud_msg(pts, header):
    from sensor_msgs.msg import PointField
    m = PointCloud2()
    m.header = header
    m.height, m.width = 1, len(pts)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(("x", "y", "z", "intensity"))]
    m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 16, 16 * len(pts), True
    m.data = np.ascontiguousarray(pts, np.float32).tobytes()
    return m


def lookups():
    try:
        tr = tf_buf.lookup_transform("map", args.odom_frame, rclpy.time.Time()).transform
        S["T"] = (tr.translation.x, tr.translation.y, tr.translation.z, yaw_of(tr.rotation))
    except Exception:  # noqa: BLE001  (no PGO yet: identity)
        pass
    if S["lidar"] is None:
        try:
            tr = tf_buf.lookup_transform("body", "hesai_lidar", rclpy.time.Time()).transform.translation
            S["lidar"] = np.array([tr.x, tr.y, tr.z])
            log.info("LiDAR origin in body: (%.3f, %.3f, %.3f)" % tuple(S["lidar"]))
        except Exception:  # noqa: BLE001
            pass


def to_map(p):
    tx, ty, tz, a = S["T"]
    c, s = math.cos(a), math.sin(a)
    p = np.atleast_2d(p)
    return np.stack([tx + c * p[:, 0] - s * p[:, 1], ty + s * p[:, 0] + c * p[:, 1], tz + p[:, 2]], 1)


def work():
    """Scan thread: odometry pose of the scan -> map -> TerrainMap, attached to the newest PGO keyframe."""
    while rclpy.ok():
        if not scans:
            time.sleep(0.01)
            continue
        st, xyz = scans.popleft()
        with lock:
            od = odoms.get(st)
            if od is None and odoms:                          # nearest odometry within 50 ms
                k = min(odoms, key=lambda s: abs(s - st))
                od = odoms[k] if abs(k - st) < 0.05 else None
            kf = S["kf"]
        if od is None:
            continue
        R, t = od
        lid = S["lidar"] if S["lidar"] is not None else np.array([0.17, 0.0, 0.12])
        pts = to_map(xyz @ R.T + t)
        sensor = to_map(R @ lid + t)[0]
        body = to_map(t)[0]
        yaw = math.atan2(R[1, 0], R[0, 0]) + S["T"][3]
        if S["reset"]:
            with lock:
                why, S["tm"], S["kf_clear"], S["reset"] = S["reset"], None, {}, False
            log.warn("terrain starts over: %s" % why)
        if S["tm"] is None:
            S["tm"] = TerrainMap(size_m=args.size, center_xy=(body[0], body[1]), max_rays=args.max_rays,
                                 body_h=args.base_h + args.imu_above_base, carve_every=1)  # scans already thinned
            log.info("terrain started at (%.1f, %.1f), %.0f m square" % (body[0], body[1], args.size))
        tm = S["tm"]
        k, kpose = (len(kf) - 1, tuple(kf[-1])) if len(kf) else (-1, (0.0, 0.0, 0.0, 0.0))
        floor = None if S["h"] is None else body[2] - args.imu_above_base - S["h"]
        if k >= 0 and k not in S["kf_clear"]:
            S["kf_clear"][k] = args.imu_above_base + (S["h"] if S["h"] is not None else args.base_h)
        with lock:
            tm.add_robot(body[0], body[1], body[2], yaw, floor)
            tm.add_scan_kf(k, kpose, pts, sensor)
        S["n"] += 1


def publish():
    lookups()
    tm = S["tm"]
    if tm is None:
        return
    with lock:
        kf = S["kf"]
        t0 = time.time()
        trail = [tuple(p) + ((p[2] - S["kf_clear"][i],) if i in S["kf_clear"] else ()) for i, p in enumerate(kf)]
        rebuilt = False
        if time.time() - S["t_rebuild"] > args.rebuild_every:
            rebuilt = tm.maybe_rebuild({i: tuple(p) for i, p in enumerate(kf)}, trail_poses=trail)
            if rebuilt:
                S["t_rebuild"] = time.time()
        dt_rb = time.time() - t0
        w = tm.window()
        if w is None:
            return
        cls, gap = tm.classes(w)
        S["pub_n"] = S.get("pub_n", 0) + 1
        hts = tm.heights(cls, gap, w) if S["pub_n"] % 2 == 0 else None
    r0, r1, c0, c1 = w
    m = OccupancyGrid()
    m.header.frame_id, m.header.stamp = "map", node.get_clock().now().to_msg()
    m.info.resolution, m.info.width, m.info.height = float(tm.res), int(c1 - c0), int(r1 - r0)
    m.info.origin.position.x = float(tm.x0 + c0 * tm.res)
    m.info.origin.position.y = float(tm.y0 + r0 * tm.res)
    m.info.origin.orientation.w = 1.0
    m.data = OCC_VALUES[cls].reshape(-1).tolist()
    pub.publish(m)
    if hts is not None and len(hts):
        pub_cloud.publish(cloud_msg(hts, m.header))
    if rebuilt:
        log.info("loop closure: terrain rebuilt at %d keyframes (%.2f s)" % (len(kf), dt_rb))
    if S["n"] and S["n"] % 50 < 5:
        cnt = np.bincount(cls.ravel(), minlength=4)
        log.info("scans %d, keyframes %d, cells block %d creep %d free %d (%.0f x %.0f m)" % (
            S["n"], len(kf), cnt[0], cnt[1], cnt[2], (c1 - c0) * tm.res, (r1 - r0) * tm.res))


threading.Thread(target=work, daemon=True).start()
node.create_timer(args.period, publish)
log.info("RUDOLPH terrain: /cloud_registered_body + /pgo/path -> /rudolph/terrain (map, 0.1 m)")
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    rclpy.shutdown()
