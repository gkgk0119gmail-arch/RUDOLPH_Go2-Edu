"""HiPAN nav depth student on the real Go2 (10 Hz): D435i depth + low-level state + goal -> /hipan/cmd.

Needs: go2_hipan_low running (POLICY state; LIVE nav needs it started with cmd_source:=topic), FAST-LIO (/Odometry),
RealSense depth 848x480 (start_slam_sim.sh).

    python3 run_hipan_nav.py --goal 3 0              # SHADOW: publishes /hipan/cmd_shadow only (robot on the remote)
    python3 run_hipan_nav.py --goal 3 0 --live       # LIVE: publishes /hipan/cmd
    --goal X Y : metres in the robot's frame at start (x forward, y left). Or click "2D Goal Pose" in rviz (/goal_pose,
                 frame camera_init) at any time.
Stops (stand command) on arrival (--arrive, 0.35 m), stale odometry / depth / low-level state, or Ctrl+C.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import OccupancyGrid, Path as PathMsg
from sensor_msgs.msg import PointCloud2

from hipan_nav_policy import DepthConverter, HipanNavPolicy, goal_feature

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=str(Path(__file__).parent / "weights/hipan_nav_student.npz"))
ap.add_argument("--goal", type=float, nargs=2, help="goal in the start frame (x forward, y left), metres")
ap.add_argument("--live", action="store_true")
ap.add_argument("--v_des", type=float, default=0.5, help="desired speed input (sim: 0.3-0.8 per episode)")
ap.add_argument("--real_pitch", type=float, default=11.6, help="measured D435i pitch down (deg)")
ap.add_argument("--fill_left", type=int, default=12,
                help="fill the D435i left-edge no-depth band over this many student columns (0 = off; it caused a left drift)")
ap.add_argument("--depth_topic", default="/camera/depth/image_rect_raw")
# global path (deploy/clearance_map.py): FAST-LIO cloud -> cleaned 2.5D clearance map -> Dijkstra -> carrot waypoint.
# The student then gets a goal 2 m ahead on the path (as the teacher's PGCL sub-goals), not the far final goal.
ap.add_argument("--planner", action="store_true", help="follow a planned path (needs /cloud_registered)")
ap.add_argument("--carrot", type=float, default=2.0, help="waypoint distance along the path [m]")
ap.add_argument("--carrot_rate", type=float, default=1.5,
                help="max carrot movement [m/s] (re-plans made it jump > 0.7 m 22x/min on 11-29; sim carrots slide); 0 = off")
ap.add_argument("--map_size", type=float, default=80.0, help="planning map square around the start [m]")
ap.add_argument("--terrain", type=int, default=1,
                help="1: plan on the shared, loop-closed, noise-cleaned /rudolph/terrain (terrain_node.py, started with "
                     "SLAM by the panel); falls back to the local grid if it is not there; 0: local grid only")
# Optional safety envelope, OFF by default: the student is run exactly as trained. (First live run: it asked for
# 0.9 m/s + yaw / side-step / height / roll changes and the low-level policy lost balance; the fix belongs in training,
# not here.) If enabled, the clipped / smoothed command is what runs AND what the student sees as its previous command.
# 12-21 15:18: the explorer went quiet ('nothing reachable', then SLAM diverged) and the nav kept walking to the last
# point for 3.5 min, turning on the spot as the runaway odometry swung it around. The voxel explorer sends at 5 Hz.
ap.add_argument("--goal_timeout", type=float, default=0.0,
                help="drop the goal (stand) when no /goal_pose came for this long [s] (0 = keep it; rviz goals come once)")
# voxel explorer (voxel_node.py --backout 1): /rudolph/backout at 5 Hz while it wants the robot ~1 m back along its own
# trail (wedged between chair legs, or standing at a door frame). Stepping backward needs no turn, which a wedged robot
# cannot do; the walker was trained on vx -0.6..-0.2. The policy is bypassed while it lasts.
ap.add_argument("--arrive", type=float, default=0.35, help="stand and drop the goal this near [m] (0.25 before 12-21)")
ap.add_argument("--backout_v", type=float, default=0.25, help="backward speed for /rudolph/backout [m/s] (0 = ignore it)")
ap.add_argument("--vx", type=float, nargs=2, default=[-0.5, 1.0])
ap.add_argument("--vy", type=float, default=0.4)
ap.add_argument("--wz", type=float, default=1.2)
ap.add_argument("--h", type=float, nargs=2, default=[0.12, 0.36])
ap.add_argument("--roll", type=float, default=0.5, help="max |roll| command")
ap.add_argument("--stairs", action="store_true",
                help="stair_cmd.py drives where the voxel path climbs or drops (only with the v8dp walker + local_height_node.py)")
ap.add_argument("--smooth", type=float, default=1.0, help="per-step fraction toward the new command (1 = none)")
args = ap.parse_args()
LO = np.array([args.vx[0], -args.vy, -args.wz, args.h[0], -args.roll], np.float32)
HI = np.array([args.vx[1], args.vy, args.wz, args.h[1], args.roll], np.float32)

pol = HipanNavPolicy(args.weights)
rclpy.init()
node = rclpy.create_node("hipan_nav")
S = dict(odom=None, odom_t=0.0, depth=None, depth_t=0.0, depth_stamp=0.0, dbg=None, dbg_t=0.0, K=None, goal=None,
         goal_t=0.0, jump_t=0.0)


PL = None
if args.planner:
    from clearance_map import LivePlanner

    PL = LivePlanner(size_m=args.map_size, carrot_m=args.carrot)
    if args.terrain:
        # shared terrain (map frame): wait briefly for it; without it keep the local LivePlanner
        from terrain import TerrainPlanner, decode
        from tf2_ros import Buffer, TransformListener

        TERR = {}
        _sub = node.create_subscription(OccupancyGrid, "/rudolph/terrain", lambda m: TERR.setdefault("m", m), 1)
        t_w = time.time()
        while "m" not in TERR and time.time() - t_w < 3.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        node.destroy_subscription(_sub)
        if "m" in TERR:
            PL.alive = False                                   # stop the local planner thread
            PL = TerrainPlanner(carrot_m=args.carrot)
            tf_buf = Buffer()
            tf_lis = TransformListener(tf_buf, node)

            def on_terrain(m):
                PL.set_terrain(decode(m.data).reshape(m.info.height, m.info.width), m.info.origin.position.x,
                               m.info.origin.position.y, m.info.resolution)

            def update_T():
                try:
                    tr = tf_buf.lookup_transform("map", "camera_init", rclpy.time.Time()).transform
                    q = tr.rotation
                    PL.set_T((tr.translation.x, tr.translation.y, tr.translation.z,
                              np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
                except Exception:  # noqa: BLE001  (no PGO: identity)
                    pass

            on_terrain(TERR["m"])
            node.create_subscription(OccupancyGrid, "/rudolph/terrain", on_terrain, 1)
            node.create_timer(0.5, update_T)
            node.get_logger().info("planner: shared terrain /rudolph/terrain (loop-closed, cleaned)")
        else:
            node.get_logger().warn("planner: no /rudolph/terrain in 3 s (terrain_node.py not running?) -> local grid")


def on_odom(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    now = time.time()
    o = S["odom"]
    if o is not None and now - S["odom_t"] < 0.5 and np.hypot(p.x - o[0], p.y - o[1]) > 1.25 * (now - S["odom_t"]) + 0.1:
        S["jump_t"] = now                              # faster than the robot can walk: SLAM jumped or ran away
    S["odom"], S["odom_t"] = (p.x, p.y, yaw), now
    if PL is not None:
        # floor under the robot = body z - the low policy's own base-height estimate (debug est[3])
        h = float(S["dbg"][9]) if S["dbg"] is not None and S["dbg"][9] > 0.05 else None
        # FAST-LIO body = trunk IMU, 0.042 m above base_link: floor = z - 0.042 - h
        PL.set_pose(p.x, p.y, p.z, yaw, None if h is None else p.z - 0.042 - h)


def on_cloud(m):
    off = {f.name: f.offset for f in m.fields}
    dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                   "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
    a = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1)
    PL.push_scan(xyz[np.isfinite(xyz).all(1)])


def on_depth(m):
    S["depth"], S["depth_t"] = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width), time.time()
    S["depth_stamp"] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # camera capture time (driver clock)


def on_dbg(m):
    S["dbg"], S["dbg_t"] = np.array(m.data, np.float32), time.time()


def on_info(m):
    if S["K"] is None:
        S["K"] = (list(m.k), m.width, m.height)


from tf2_ros import Buffer as _GBuf, TransformListener as _GLis  # noqa: E402

GTF = _GBuf()
_GLis(GTF, node)


def goal_xy(m):
    """Goal in the odometry frame (camera_init). RViz '2D Goal Pose' comes in the Fixed Frame: 'level' since 12-21
    (deploy/level_tf.py, SLAM map levelled by the Go2 IMU), 'map' with PGO; the voxel explorer sends camera_init."""
    p, f = m.pose.position, m.header.frame_id
    if f in ("", "camera_init"):
        return p.x, p.y
    try:
        tr = GTF.lookup_transform("camera_init", f, rclpy.time.Time()).transform
    except Exception as e:  # noqa: BLE001
        node.get_logger().warn("goal in frame '%s' but no TF to camera_init (%s): used as is" % (f, e))
        return p.x, p.y
    q, t = tr.rotation, tr.translation
    w, x, y, z = q.w, q.x, q.y, q.z
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    v = R @ np.array([p.x, p.y, p.z]) + np.array([t.x, t.y, t.z])
    return float(v[0]), float(v[1])


def on_goal(m):
    g0 = S["goal"]
    S["goal"], S["goal_t"] = goal_xy(m), time.time()
    if PL is not None:
        PL.set_goal(S["goal"])
    # no GRU reset on a goal update: in training the goal moves under the running memory (PGCL sub-goals, goal
    # switches); a reset made the student hesitate and jerk at every one of the 267 goal changes of the 11-29 run 2
    # (replay: |dvx| 0.21 vs 0.09 at the change, mean vx over 1 s 0.32 vs 0.46). The memory is still cleared while
    # there is no goal, on stale input and on arrival.
    if g0 is None or np.hypot(S["goal"][0] - g0[0], S["goal"][1] - g0[1]) > 0.5:   # the explorer's 5 Hz updates: log the jumps
        node.get_logger().info("new goal: (%.2f, %.2f)" % S["goal"])


node.create_subscription(Odometry, "/Odometry", on_odom, 10)
node.create_subscription(Image, args.depth_topic, on_depth, 2)
node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 10)
node.create_subscription(CameraInfo, "/camera/depth/camera_info", on_info, 2)
STAIR = None
if args.stairs:
    from stair_cmd import StairCommand, known_ahead

    STAIR = StairCommand()
    node.create_subscription(PathMsg, "/rudolph/path_odom", lambda m: S.__setitem__("vpath", (time.time(), np.array(
        [(p.pose.position.x, p.pose.position.y, p.pose.position.z) for p in m.poses]).reshape(-1, 3))), 2)
    node.create_subscription(Float32MultiArray, "/hipan/local_map", lambda m: S.__setitem__("lmap", (
        time.time(), known_ahead(m.data))), 2)
node.create_subscription(PoseStamped, "/goal_pose", on_goal, 2)
node.create_subscription(PoseStamped, "/rudolph/backout", lambda m: S.__setitem__(
    "back", (m.pose.position.x, m.pose.position.y, time.time())), 2)
pub = node.create_publisher(Float32MultiArray, "/hipan/cmd" if args.live else "/hipan/cmd_shadow", 10)
if PL is not None:
    if not hasattr(PL, "set_terrain"):                              # only the local planner needs the scans
        node.create_subscription(PointCloud2, "/cloud_registered", on_cloud, 5)
    pub_path = node.create_publisher(PathMsg, "/hipan/path", 2)
    pub_cmap = node.create_publisher(OccupancyGrid, "/hipan/clearance", 1)


def publish_plan(path_xy):
    """rviz: /hipan/path, and /hipan/clearance (block 100, creep 60, free 0, unknown -1) every ~2 s."""
    from geometry_msgs.msg import PoseStamped as PS

    msg = PathMsg()
    msg.header.frame_id, msg.header.stamp = "camera_init", node.get_clock().now().to_msg()
    for x, y in path_xy[::3]:
        ps = PS()
        ps.header = msg.header
        ps.pose.position.x, ps.pose.position.y, ps.pose.orientation.w = float(x), float(y), 1.0
        msg.poses.append(ps)
    pub_path.publish(msg)
    if PL.cls is not None and n % 20 == 0:
        g = PL.grid
        om = OccupancyGrid()
        om.header = msg.header
        h_, w_ = PL.cls.shape
        r0_, c0_ = PL.cls_off
        om.info.resolution, om.info.width, om.info.height = float(g.res), w_, h_
        om.info.origin.position.x = float(g.x0 + c0_ * g.res)
        om.info.origin.position.y = float(g.y0 + r0_ * g.res)
        om.info.origin.orientation.w = 1.0
        om.data = np.array([100, 60, 0, -1], np.int8)[PL.cls].reshape(-1).tolist()
        pub_cmap.publish(om)

t0 = time.time()
while (S["K"] is None or S["odom"] is None or S["dbg"] is None) and time.time() - t0 < 10:
    rclpy.spin_once(node, timeout_sec=0.05)
if S["K"] is None or S["odom"] is None or S["dbg"] is None:
    raise SystemExit("missing input: camera_info %s odometry %s /hipan/debug %s" % (
        S["K"] is not None, S["odom"] is not None, S["dbg"] is not None))
K, w, h = S["K"]
conv = DepthConverter(K, w, h, real_pitch_deg=args.real_pitch, fill_left=args.fill_left)
if args.goal:
    px, py, yaw = S["odom"]
    gx, gy = args.goal
    S["goal"] = (px + np.cos(yaw) * gx - np.sin(yaw) * gy, py + np.sin(yaw) * gx + np.cos(yaw) * gy)
    if PL is not None:
        PL.set_goal(S["goal"])
node.get_logger().info("%s  depth %dx%d -> 64x112 (pad %d rows)  goal %s" % (
    "LIVE -> /hipan/cmd" if args.live else "SHADOW -> /hipan/cmd_shadow", w, h, conv.pad_rows, S["goal"]))

stand = pol.c_nom.copy()
c_prev = stand.copy()
log = {k: [] for k in ("t", "depth", "x", "a", "raw_cmd", "cmd", "pose", "dist", "state", "lat", "carrot")}
# lat [ms]: capture->received, received->used (age at this tick), compute (depth convert + policy) -> publish
next_t = time.time()
n = 0
try:
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.005)
        if time.time() < next_t:
            continue
        next_t += 0.1
        now = time.time()
        ok = (now - S["odom_t"] < 0.4) and (now - S["depth_t"] < 0.4) and (now - S["dbg_t"] < 0.2)
        if now - S["jump_t"] < 2.0:
            ok = False
            if n % 10 == 0:
                node.get_logger().warn("odometry jumped (SLAM): standing")
        if args.goal_timeout > 0 and S["goal"] is not None and now - S["goal_t"] > args.goal_timeout:
            node.get_logger().warn("no goal for %.1f s (explorer quiet): standing until the next one" % (now - S["goal_t"]))
            S["goal"] = None
            if PL is not None:
                PL.set_goal(None)
        low_state = int(S["dbg"][0]) if S["dbg"] is not None else -1
        bk = S.get("back")
        if ok and low_state == 3 and args.backout_v > 0 and bk is not None and now - bk[2] < 0.5:
            px, py, yaw = S["odom"]
            bx, by = bk[0] - px, bk[1] - py
            dx, dy = np.cos(yaw) * bx + np.sin(yaw) * by, -np.sin(yaw) * bx + np.cos(yaw) * by    # body frame
            phi = np.arctan2(-dy, -dx)                                 # the target seen from the robot's rear
            cmd = stand.copy()
            cmd[0] = -args.backout_v * max(0.0, np.cos(phi))
            cmd[1] = np.clip(0.3 * dy, -0.2, 0.2)
            cmd[2] = np.clip(0.8 * phi, -0.5, 0.5)
            cmd = np.clip(c_prev + args.smooth * (cmd - c_prev), LO, HI).astype(np.float32)
            pub.publish(Float32MultiArray(data=cmd.tolist()))
            c_prev, S["carrot_f"] = cmd, None
            pol.reset()
            if S.get("back_log", 0.0) < now - 1.0:
                S["back_log"] = now
                node.get_logger().info("backing out to (%.2f, %.2f): %.2f m behind, cmd vx %.2f vy %.2f wz %.2f" % (
                    bk[0], bk[1], np.hypot(bx, by), cmd[0], cmd[1], cmd[2]))
            n += 1
            continue
        if not ok or low_state != 3 or S["goal"] is None:
            S["carrot_f"] = None
            # not walking / stale input / no goal: stand still, clear the memory
            if not ok and n % 10 == 0:
                node.get_logger().warn("stale input: odom %.2fs depth %.2fs low %.2fs" % (
                    now - S["odom_t"], now - S["depth_t"], now - S["dbg_t"]))
            pol.reset()
            c_prev = stand.copy()
            pub.publish(Float32MultiArray(data=stand.tolist()))
            n += 1
            continue
        px, py, yaw = S["odom"]
        _, dist = goal_feature(S["goal"][0], S["goal"][1], px, py, yaw)  # arrival: the final goal
        tgt = S["goal"]
        if PL is not None:
            c_xy, path_xy, age = PL.get()
            if c_xy is not None and age < 3.0:
                tgt = np.asarray(c_xy, float)
                if args.carrot_rate > 0 and S.get("carrot_f") is not None:
                    dv = tgt - S["carrot_f"]
                    lim = args.carrot_rate * 0.1
                    nd = float(np.hypot(*dv))
                    if nd > lim:
                        tgt = S["carrot_f"] + dv * (lim / nd)
                S["carrot_f"] = tgt
                publish_plan(path_xy)
            elif n % 10 == 0:
                node.get_logger().warn("no path (%s, %d fails): heading for the goal directly" % (
                    "stale %.1fs" % age if np.isfinite(age) else "none yet", PL.fails))
        gf, _ = goal_feature(tgt[0], tgt[1], px, py, yaw)
        if dist < args.arrive:
            node.get_logger().info("ARRIVED (%.2f m)" % dist)
            S["goal"] = None
            if PL is not None:
                PL.set_goal(None)
            pol.reset()
            pub.publish(Float32MultiArray(data=stand.tolist()))
            continue
        d = S["dbg"]
        low_obs = d[18:80].copy()  # debug: state 1, cmd 5, est 5, rpy 3, contact 4, then obs 62
        low_obs[57:62] = c_prev  # the command being executed (= the nav's own previous command)
        est = d[6:11]
        x = np.concatenate([low_obs, gf, [args.v_des], est]).astype(np.float32)
        t_in, d_rx, d_st = time.time(), S["depth_t"], S["depth_stamp"]
        depth = conv(S["depth"])
        a = pol.step(depth, x)
        raw_cmd = pol.to_command(a)
        cmd = np.clip(c_prev + args.smooth * (np.clip(raw_cmd, LO, HI) - c_prev), LO, HI)
        if STAIR is not None:                                      # the student keeps running (memory), its command is replaced
            vp, lm = S.get("vpath"), S.get("lmap")
            path = vp[1] if vp and now - vp[0] < 6.0 else np.zeros((0, 3))
            sc = STAIR.update(path, (px, py, yaw), lm[1] if lm and now - lm[0] < 0.35 else None)
            if sc is not None:
                cmd = sc.copy()
                cmd[3] = np.clip(cmd[3], c_prev[3] - 0.02, c_prev[3] + 0.02)      # 0.2 m/s: stand up before the first step
                if cmd[3] < 0.31 and not STAIR.entered:
                    cmd[0] = 0.0
                if n % 5 == 0:
                    node.get_logger().info("stairs: %s" % STAIR.why)
        pub.publish(Float32MultiArray(data=cmd.tolist()))
        t_out = time.time()
        lat = [(d_rx - d_st) * 1e3, (t_in - d_rx) * 1e3, (t_out - t_in) * 1e3]
        c_prev = cmd.astype(np.float32)
        for k, v in (("t", now), ("depth", (depth * 255).astype(np.uint8)), ("x", x), ("a", a), ("raw_cmd", raw_cmd), ("cmd", cmd),
                     ("pose", [px, py, yaw]), ("dist", dist), ("state", low_state), ("lat", lat), ("carrot", list(tgt))):
            log[k].append(v)
        n += 1
        if n % 10 == 0:
            L = np.array(log["lat"][-10:])
            node.get_logger().info("latency ms: capture->rx %.0f  rx->use %.0f  compute %.1f" % tuple(L.mean(0)))
            if PL is not None:
                node.get_logger().info("planner: %d scans, plan %.0f ms, waypoint (%.2f, %.2f)" % (
                    PL.n_scans, PL.plan_ms, tgt[0], tgt[1]))
            node.get_logger().info("goal %.2f m (%.2f, %.2f)  cmd vx %.2f vy %.2f wz %.2f h %.2f roll %.2f  (student wanted vx %.2f wz %.2f h %.2f)" % (
                dist, gf[0] * 5, gf[1] * 5, *cmd, raw_cmd[0], raw_cmd[2], raw_cmd[3]))
except KeyboardInterrupt:
    pass
finally:
    pub.publish(Float32MultiArray(data=stand.tolist()))
    out = Path(__file__).parent / "logs" / time.strftime("nav_%Y%m%d_%H%M%S.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, live=args.live, goal=np.array(S["goal"] or [np.nan, np.nan]),
             **{k: np.array(v) for k, v in log.items()})
    print("log ->", out)
    node.destroy_node()
    rclpy.shutdown()
