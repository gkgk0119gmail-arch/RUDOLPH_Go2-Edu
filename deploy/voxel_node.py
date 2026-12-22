"""3D voxel exploration node (ROS2): the voxel stack in one process, next to the 2.5D nodes it can replace. NOT yet run on
the NX or the robot.

    python3 voxel_node.py                  # SHADOW: map, goal and path for rviz only
    python3 voxel_node.py --live           # also /goal_pose for run_hipan_nav.py --planner

Run it INSTEAD of terrain_node.py + rudolph_search.py (same topic names; two publishers on /rudolph/terrain would fight).
in : /cloud_registered_body, /Odometry (FAST-LIO), /pgo/path, TF map -> camera_init and body -> hesai_lidar,
     /hipan/debug (low policy: IMU roll / pitch, base height, command and estimated velocity -> bump detector),
     /rudolph/clue_text (Korean sentence -> llama-server parser), /rudolph/clue_json (already parsed),
     /rudolph/victim_here, /clicked_point (person found)
out: /rudolph/terrain      OccupancyGrid of the robot's floor, 0.2 m, terrain_node.py values: wall / glass / drop / rim 100,
                           crouch 60, floor 0, unknown -1 (TerrainPlanner works on it unchanged)
     /rudolph/voxel_cloud  x y z intensity = 10 occupied, 11 glass, else support class (voxel_map.CLASS_NAMES)
     /rudolph/voxel_path, /rudolph/goal, /rudolph/status
     /rudolph/path_odom    the path in the odometry frame with floor heights (run_hipan_nav.py --stairs)
     /goal_pose            (--live) 5 Hz, the point --ahead (1) m along the voxel path ahead of the robot, odometry
                           frame. Run run_hipan_nav.py WITHOUT --planner: it walks straight at that point
Heights: scans are levelled by the IMU as in terrain_node.py, but z is kept (floors!): FAST-LIO z + VerticalLock.
"""
import os

# NX 2026-12-21: numpy's BLAS threads spun on all cores (518 % CPU, 1.4 scans/s); 2 threads: 204 %, 1.9 scans/s
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse
import collections
import json
import math
import threading
import time
import urllib.request

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Empty, Float32MultiArray, String

import voxel_map as V
from local_height_node import IMU_IN_BASE, CAM_IN_BASE, crop_body, depth_points
from glass import BumpDetector, GlassDetector
from voxel_planner import Belief3D, VoxelPlanner
from clue import schema as SCH                       # voxel_planner put sim/ on the path
from clue.prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true")
ap.add_argument("--scan_hz", type=float, default=5.0)
ap.add_argument("--decide", type=float, default=2.0, help="new layer + goal every [s]")
ap.add_argument("--min_decide", type=float, default=0.75,   # NX 2026-12-21: robot at its goal -> a layer every 0.25 s,
                help="at least this long between two layers, also on arrival / bump / clue [s]")  # 62 %% of the time, 1.2 scans/s
ap.add_argument("--start_floor", type=int, default=1, help="floor number where the robot starts ('3층' needs it)")
ap.add_argument("--n_unclued", type=int, default=1)
ap.add_argument("--ahead", type=float, default=1.0,   # 3 m cut corners into walls when the 2.5D nav planner failed (12-21)
                help="(--live) /goal_pose = the point this far along the voxel path ahead of the robot, sent at 5 Hz; "
                     "run the nav WITHOUT its own planner (panel: 경로 계획 off)")
# 12-21 hallway run: the map called the floor between chairs open, the robot walked at one goal for 190 s and came back
# to it 7 times from the hallway. Walking that brings the robot no closer gives the goal (and goals behind it) up.
ap.add_argument("--no_progress_s", type=float, default=15.0,
                help="(--live, walking) not 0.3 m closer to the goal along its path for this long -> give it up [s]")
ap.add_argument("--fail_bumps", type=int, default=2, help="(--live) bumps on the way to one goal -> give it up")
# closed-loop sim (sim/voxel3d/ros_loop.py, 6 worlds with chairs, 180 s): 80 s of 180 stuck, 84 s turning on the spot.
# The 1 m carrot cut corners into chair legs / table ends / floor edges and a wedged robot stayed wedged.
ap.add_argument("--carrot_los", type=int, default=1,
                help="carrot = the farthest path point within --ahead whose straight line from the robot stays on mapped "
                     "traversable columns (no corner cutting)")
ap.add_argument("--forgive_s", type=float, default=20.0,
                help="(--live) nothing reachable this long while goals are given up -> try them again (0 = wait them out)")
ap.add_argument("--carrot_min", type=float, default=0.45,
                help="never send a carrot nearer than this [m] (the nav stands and clears its memory on 'ARRIVED' < 0.35 m)")
ap.add_argument("--recover", type=float, default=3.0,
                help="(--live) walking command but no motion for this long [s] -> walk 1 m back along the own trail, then "
                     "replan; twice for one goal -> give it up (0 = off)")
# sim, same worlds: half of the stuck time was a robot that did not push (the nav stood facing a door frame, or could
# not turn between chair legs): no wedge, the node gave up goal after goal from the same spot, then 'nothing reachable'.
ap.add_argument("--still_s", type=float, default=8.0,
                help="(--live, walking, with a goal) moved < 0.25 m in this long -> the same back-out (0 = off)")
ap.add_argument("--backout", type=int, default=1,
                help="back out on /rudolph/backout (run_hipan_nav.py steps backward to it, no turning: a wedged robot "
                     "cannot turn); 0 = send the back point as /goal_pose")
# sim 300 s: the robot crouched under a big chair (seat 0.44 m, legs 1 m apart) and was boxed in by the legs
ap.add_argument("--creep_v", type=float, default=0.0,
                help="path cost speed under low ceilings (crouch) [m/s]; low = avoid tables / chairs (0 = 0.3, as steps)")
ap.add_argument("--boundary_w", type=float, default=1.5, help="path cost near the edge of the traversable area (x)")
ap.add_argument("--boundary_l", type=float, default=0.25, help="its decay length [m]")
ap.add_argument("--handoff", type=float, default=1.0,
                help="count the goal as reached this far before its end along the path [m] and plan the next one, so the "
                     "robot keeps walking (the camera sees 4 m; 0 = stop at the goal first)")
ap.add_argument("--terrain_grid", action="store_true",
                help="also publish the 2D /rudolph/terrain grid (only the old 2.5D nav planner uses it)")
ap.add_argument("--min_scans", type=int, default=3)
ap.add_argument("--i_spike", type=float, default=150.0, help="glass spike intensity: calibrate on the real XT16")
ap.add_argument("--no_glass", action="store_true")
# safe defaults: the blind walker v8dc falls on climbs >= 0.14 m. 0.18 / 40 only with a walker that climbs stairs (docs/loco_v8_stairs.md)
ap.add_argument("--h_up", type=float, default=0.05, help="highest step the low policy climbs or descends [m]")
ap.add_argument("--max_slope", type=float, default=20.0, help="steepest ramp [deg]")
ap.add_argument("--parser", default="http://127.0.0.1:8080")
# XT16 (+-15 deg, 2 deg rings) sees the floor only on rings at 1.5, 1.7, 2.1, 2.5, 3.3 m: replayed 12-21 room walk, 140-160
# support nodes but 2-6 reachable from the robot ('nothing reachable left'). The D435i fills the floor 0.3-3 m ahead.
# replayed 12-21 room walk: FAST-LIO z +0.02 -> -0.60 m over ~5 m of flat floor (an ~8 deg attitude error?): one floor
# became supports 0.2-0.4 m apart, cut by h_up -> 2-6 reachable nodes. flat: z from the Go2 IMU + the walker's height only
ap.add_argument("--disp_frame", default="level",
                help="frame of the published maps / goals: 'level' (deploy/level_tf.py: SLAM map levelled by the Go2 IMU, "
                     "z = 0 on the floor; NX 12-21 20:28 the SLAM map was 8 deg off) when its TF exists, else 'map'")
ap.add_argument("--arrive", type=float, default=0.8,
                help="the goal counts as reached this near (xy) [m] (0.5 before 12-21: the robot stopped next to goals "
                     "the map never called reached)")
ap.add_argument("--own_diag", type=int, default=1,
                help="frontier nodes own diagonal open cells too (12-21: 0 = 'none worth going' with open space beside)")
ap.add_argument("--mirror", type=int, default=1,
                help="drop returns below the floor whose ray crosses floor already seen: glossy-floor reflections (12-21 "
                     "basement: the corridor became a DROP, only the robot's own trail was walkable)")
ap.add_argument("--mirror_r", type=float, default=3.0, help="below-floor returns crossing the floor farther than this: left out")
ap.add_argument("--mirror_nb", type=int, default=1, help="floor search around the crossing [0.1 m voxels]")
ap.add_argument("--drop_band", type=float, nargs=2, default=(-0.45, -0.20),
                help="free space this far under the floor (no support there) marks a drop (old: -0.25 -0.10)")
ap.add_argument("--gain_r", type=float, default=4.0, help="a goal's gain = open cells within this [m] (0 = unlimited, old)")
ap.add_argument("--min_gain", type=int, default=10, help="goal clusters owning fewer open cells are done (0 = old; "
                "3 before 12-22 evening)")
ap.add_argument("--look_r360", type=float, default=1.5, help="searched all round within this [m] (0 = camera only, old)")
ap.add_argument("--pend_open", type=int, default=2, help="floor whose body volume is unseen stays a frontier: 2 = only where the robot has not been within 1.5 m, 1 = everywhere (endless frontier along walls), 0 = never (old)")
ap.add_argument("--clear_bumps", type=int, default=1, help="(--live) forget bump walls once before saying exploration is complete")
ap.add_argument("--dead_after", type=int, default=2, help="(--live) a goal given up this often at one place is never tried again (0 = always retried)")
ap.add_argument("--near_done", type=int, default=1, help="everything within 1.5 m of the walked path counts as explored (0 = old: wall cells flickering to unknown drew the robot back)")
ap.add_argument("--frontier_r", type=float, default=0.0, help="a node within this of open space is a frontier [m] (0 = 1 cell, old)")
ap.add_argument("--frontier_far", type=float, default=1.0,
                help="nothing within frontier_r of open space: look again with this before 'exploration complete' [m]")
ap.add_argument("--far_gain", type=int, default=10, help="a frontier_far goal must own this many open cells "
                "(0 before 12-22 evening: the wide look sent it to the wall for 3-5 cells)")
ap.add_argument("--wall_band", type=float, default=0.4, help="open cells this close to a wall are no gain [m] (0 = old): "
                "the glossy floor at a wall's foot is never seen, walking the corridor middle marks it explored")
ap.add_argument("--rel_gain", type=float, default=0.25, help="plain exploration leaves clusters below this share of the "
                "biggest for later: corridor ahead first, pockets beside it are walked past (0 = old)")
ap.add_argument("--mix_gain", type=int, default=0, help="narrow and wide look together; a cluster only the wide look "
                "finds must own this many open cells (0 = off: wide only when the narrow finds nothing). Off since 12-23: "
                "basement-map sim (glossy, fade 1.5-3.5 m) cov at 100 m walked 0.64 with it (+front_band) vs 0.75 without")
ap.add_argument("--front_band", type=float, default=0.0, help="open space reaches on through unknown cells this far "
                "for finding frontier nodes [m] (0 = off; 2.0 went with --mix_gain 40, see there)")
ap.add_argument("--plain_rate", type=int, default=0, help="without clues: go to the best gain per time, not the "
                "gain-weighted tour (0 = tour). Off since 12-23: basement-map sim final coverage 0.83 (4 seeds) vs 0.95 "
                "with the tour (8 seeds); --rel_gain already leaves the small pockets beside the corridor for later")
ap.add_argument("--goal_clear", type=float, default=0.3, help="no goal nearer a wall than this [m] (0 = old): stray "
                "nodes at a wall's foot drew the robot to the wall")
ap.add_argument("--centre_s", type=float, default=3.0, help="a cluster's goal is its node furthest from walls among those "
                "at most this much further away [s] (0 = old: the nearest, at the wall)")
ap.add_argument("--exhaust_r", type=float, default=0.0,
                help="stood at a goal: unknown cells in sight this close, still unknown 2 s later, are done [m] (0 = off). "
                     "Off: on the glossy basement floor the D435i sees floor only ~2.5 m ahead, and 4 m wiped the corridor "
                     "ahead every 2 m: 'exploration complete' 12 m into a 50 m corridor (NX 12-22). Sim void rooms: 4")
ap.add_argument("--stall_m", type=float, default=30.0,
                help="the last this many metres walked looked at fewer than --stall_cells new cells: exploration complete "
                     "(0 = off; no clues only)")
ap.add_argument("--stall_cells", type=int, default=50, help="see --stall_m (0.2 m cells: 50 = 2 m2)")
ap.add_argument("--arrive_dead", type=int, default=2, help="a spot stood at this often that is still a frontier is never chosen again (0 = off)")
ap.add_argument("--grid_m", type=float, default=160.0,
                help="side of the planner's 2D map, centred on the start [m] (was 80: the 12-21 basement corridor is 58 m long, the robot turned back 40 m out where the map ended)")
ap.add_argument("--home", type=int, default=1,
                help="exploration done (nothing left worth a trip, no given-up goal pending): walk back to the start")
ap.add_argument("--jump_fix", type=float, default=0.3,
               help="SLAM jump after an odometry gap: dead-reckon the gap with the walker's velocity + IMU yaw and take "
                    "a jump bigger than this [m] (or 6 deg) out of the odometry; 0 = off")
ap.add_argument("--z_mode", choices=("flat", "slam"), default="flat",
                help="flat: one floor at the feet (z = 0), FAST-LIO z ignored; slam: FAST-LIO z + VerticalLock (floors)")
ap.add_argument("--depth_hz", type=float, default=3.0, help="D435i depth into the map [Hz] (0 = LiDAR only)")
ap.add_argument("--depth_topic", default="/camera/depth/image_rect_raw")
ap.add_argument("--scan_replay", action="store_true",
                help="take the scans from /rudolph/scan_body (recorded, 5 cm cells, ~70 KB) instead of /cloud_registered_body")
ap.add_argument("--depth_replay", action="store_true",
                help="take the depth points from /rudolph/depth_body (recorded, small) instead of the image (bag replay)")
ap.add_argument("--cam_pitch", type=float, default=0.227, help="camera pitch down [rad] (slam_lio.launch.py base -> camera_link)")
ap.add_argument("--odom_frame", default="camera_init")
ap.add_argument("--imu_above_base", type=float, default=0.042)
ap.add_argument("--base_h", type=float, default=0.30)
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node("rudolph_voxel")
log = node.get_logger()
from tf2_ros import Buffer, TransformListener  # noqa: E402

tf_buf = Buffer()
tf_lis = TransformListener(tf_buf, node)
lock = threading.Lock()
S = dict(T=(0.0, 0.0, 0.0, 0.0), T_tf=(0.0, 0.0, 0.0, 0.0), C=(0.0, 0.0, 0.0, 0.0), odo_last=None, lidar=None, pose=None, kf=np.zeros((0, 4)), t_scan=0.0, n=0, event=True, goal=None,
         none_t=None, done=False)
M = V.VoxelMap(min_scans=args.min_scans, max_rays=3000)
DET = None if args.no_glass else GlassDetector(i_spike=args.i_spike, dual=False)     # no ring / time in this cloud
LOCK = V.VerticalLock()
BUMP = BumpDetector()
P = None
odoms, scans, dbgs = collections.OrderedDict(), collections.deque(maxlen=3), collections.deque(maxlen=200)
DR = collections.deque(maxlen=1500)          # (t, est vx, vy body, IMU yaw, est vz) at 50 Hz: 30 s to dead-reckon a SLAM gap
depths = collections.deque(maxlen=2)
CAM = {}


def stamp(m):
    return round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 4)


def quat_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def rp_mat(r, p):
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


def say(s):
    log.info(s)
    pub_status.publish(String(data=s))


def on_odom(m):
    p = m.pose.pose.position
    with lock:
        R = quat_R(m.pose.pose.orientation)
        if args.jump_fix > 0:
            jump_check(time.time(), np.array([p.x, p.y, p.z]), math.atan2(R[1, 0], R[0, 0]))
        odoms[stamp(m)] = (R, np.array([p.x, p.y, p.z]))
        while len(odoms) > 60:
            odoms.popitem(last=False)
        # x, y, yaw at the odometry rate, z (floor) from the last mapped scan: arrival must not wait for the map
        # (NX 12-21 14:08: scans stalled 2 min -> pose frozen -> 'not there yet' -> the same goal 30 times)
        if S["pose"] is not None:
            b = to_map((p.x, p.y, p.z))
            S["pose"] = (float(b[0]), float(b[1]), S["pose"][2], math.atan2(R[1, 0], R[0, 0]) + S["T"][3])
            tr = S.setdefault("trail_xy", collections.deque(maxlen=200))
            if S.get("recov") is None and (not tr or math.hypot(b[0] - tr[-1][0], b[1] - tr[-1][1]) > 0.2):
                tr.append((float(b[0]), float(b[1])))          # not while backing out: the trail is the way out
    q = corr_odom((p.x, p.y, p.z))
    slam_check(stamp(m), q[0], q[1], q[2])


def set_T():
    """map <- odometry: the PGO transform (map <- SLAM odometry) after the jump correction (SLAM odometry -> continuous)."""
    tx, ty, tz, a = S["T_tf"]
    cx, cy, cz, ca = S["C"]
    c, s = math.cos(a), math.sin(a)
    S["T"] = (tx + c * cx - s * cy, ty + s * cx + c * cy, tz + cz, a + ca)


def corr_odom(p):
    cx, cy, cz, ca = S["C"]
    c, s = math.cos(ca), math.sin(ca)
    return (cx + c * p[0] - s * p[1], cy + s * p[0] + c * p[1], cz + p[2])


def jump_check(t, p, yaw):
    """NX 12-22 19:54: the zenoh bridge blocked FAST-LIO's publisher 3 s every 4 s; each time SLAM came back 1-4 m (z up to
    0.9 m) off. The voxel map then held the corridor twice side by side, goals went to the ghost one (sim: the robot
    pushed a wall for 10 min). Over a gap the walker's estimated velocity and the IMU yaw say where the robot went:
    the rest is the jump, taken out of the odometry (S['C']) so the map stays one piece. Replaying the real bags: one
    corridor instead of two side by side, 10-16 % fewer occupied wall cells; no correction on runs without gaps."""
    last, S["odo_last"] = S.get("odo_last"), (t, p, yaw)
    if last is None or t - last[0] < 0.5 or t - last[0] > 20.0:
        return
    t0, p0, y0 = last
    seg = [d for d in DR if t0 - 0.05 <= d[0] <= t + 0.05]
    if len(seg) < 10 * (t - t0) or seg[0][0] > t0 + 0.2 or seg[-1][0] < t - 0.2:
        return                                                     # no walker data over the gap: cannot tell
    cx, cy, cz, ca = S["C"]
    w0 = y0 + ca                                                   # world (continuous odometry) yaw at the gap start
    dx = dy = dz = 0.0
    for a, b in zip(seg, seg[1:]):
        dt = min(b[0], t) - max(a[0], t0)
        if dt <= 0:
            continue
        w = w0 + (a[3] - seg[0][3])
        dx += (math.cos(w) * a[1] - math.sin(w) * a[2]) * dt
        dy += (math.sin(w) * a[1] + math.cos(w) * a[2]) * dt
        dz += a[4] * dt
    dyaw = math.atan2(math.sin(seg[-1][3] - seg[0][3]), math.cos(seg[-1][3] - seg[0][3]))
    e = corr_odom(p0)
    want = (e[0] + dx, e[1] + dy, e[2] + dz)
    got = corr_odom(p)
    ry = math.atan2(math.sin(w0 + dyaw - (yaw + ca)), math.cos(w0 + dyaw - (yaw + ca)))
    rxy = math.hypot(want[0] - got[0], want[1] - got[1])
    walked = math.hypot(dx, dy)
    # yaw stays SLAM's (FAST-LIO's yaw rides on the IMU: within 1 deg over the real jumps; the 10-20 deg differences seen
    # while turning in place are the gap's first message arriving late, and turning them in made the map worse)
    if rxy < max(args.jump_fix, 0.25 * walked) and abs(want[2] - got[2]) < max(args.jump_fix, 0.25 * walked):
        if t - t0 > 1.5:
            log.info("odometry gap %.1f s, no jump (%.2f m off the walker's %.1f m)" % (t - t0, rxy, walked))
        return
    na = ca
    c, s = math.cos(na), math.sin(na)
    S["C"] = (want[0] - (c * p[0] - s * p[1]), want[1] - (s * p[0] + c * p[1]), want[2] - p[2], na)
    set_T()
    S["n_jump"] = S.get("n_jump", 0) + 1
    say("SLAM jumped after a %.1f s odometry gap: %.2f m (%.2f, %.2f, z %.2f; yaw %.0f deg, left) off the %.1f m the walker walked; "
        "taken out of the odometry (jump %d)" % (t - t0, rxy, want[0] - got[0], want[1] - got[1], want[2] - got[2],
                                                 math.degrees(ry), walked, S["n_jump"]))
    tr = S.get("trail_xy")
    if tr:
        tr.clear()                                                 # the trail before the jump is in the jumped frame


def slam_check(t, x, y, z):
    """12-21 15:18: SLAM started while the robot stood stepping in place -> FAST-LIO height fell 0.2 m per m walked and
    the odometry ran away 95 s later (km in minutes). Faster than 2.5 m/s over 1 s = diverged: no more goals (the nav would
    chase them) until SLAM restarts. Height drift > 0.1 m per m walked is reported every 20 s."""
    h = S.setdefault("odo_hist", collections.deque(maxlen=200))
    h.append((t, x, y, z))
    old = next((q for q in h if t - q[0] <= 1.0), None)
    if old is not None and t - old[0] > 0.5 and not S.get("slam_bad"):
        v = math.hypot(x - old[1], y - old[2]) / (t - old[0])
        if v > 2.5 or abs(z - old[3]) / (t - old[0]) > 1.5:
            S["slam_bad"], S["path"] = True, None
            say("SLAM diverged (odometry %.1f m/s): goals stopped. Sit the robot, restart SLAM with it lying still" % v)
    if S.get("walk_ref") is None:
        S["walk_ref"] = [t, x, y, z, 0.0, x, y]                    # start t x y z, walked, last counted x y
    w = S["walk_ref"]
    step = math.hypot(x - w[5], y - w[6])                          # the body sways ~0.3 m/s with the gait: count 0.3 m steps
    if step > 0.3:
        w[4], w[5], w[6] = w[4] + step, x, y
    if t - w[0] > 20.0:
        if w[4] > 3.0 and abs(z - w[3]) > 0.1 * w[4] and not S.get("slam_bad"):
            say("SLAM height drifts %.2f m over %.1f m walked: the SLAM map is tilted; restart SLAM with the robot lying "
                "still when convenient (the voxel map does not use it)" % (z - w[3], w[4]))
        S["walk_ref"] = [t, x, y, z, 0.0, x, y]


def on_scan(m):
    now = time.time()
    if now - S["t_scan"] < 1.0 / args.scan_hz:
        return
    S["t_scan"] = now
    off = {f.name: f.offset for f in m.fields}
    names = [n for n in ("x", "y", "z", "intensity") if n in off]
    a = np.frombuffer(bytes(m.data), np.dtype({"names": names, "formats": ["<f4"] * len(names),
                                               "offsets": [off[n] for n in names], "itemsize": m.point_step}),
                      count=m.width * m.height)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    inten = a["intensity"].astype(np.float64) if "intensity" in off else np.zeros(len(xyz))
    ok = np.isfinite(xyz).all(1)
    ok &= ~((np.abs(xyz[:, 0]) < 0.50) & (np.abs(xyz[:, 1]) < 0.30) & (xyz[:, 2] > -0.55) & (xyz[:, 2] < 0.30))
    scans.append((stamp(m), xyz[ok], inten[ok], now))
    if not args.scan_replay:      # recordable copy of what the map got (the raw cloud is 1.5 MB at 10 Hz): one point per 5 cm
        q = np.floor(xyz[ok] / 0.05).astype(np.int64) + (1 << 20)
        _, i = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], return_index=True)
        c = cloud_msg(np.c_[xyz[ok][i], inten[ok][i]])
        c.header.stamp, c.header.frame_id = m.header.stamp, "body"
        pub_sbody.publish(c)


def on_info(m):
    CAM["K"], CAM["size"] = list(m.k), (m.width, m.height)


def on_depth(m):
    now = time.time()
    if "K" not in CAM or now - S.get("t_depth", 0.0) < 1.0 / args.depth_hz:
        return
    S["t_depth"] = now
    d = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width)
    p = crop_body(depth_points(d, CAM["K"], CAM["size"], args.cam_pitch, rows=40, cols=56))
    depths.append((stamp(m), p - IMU_IN_BASE, now))                  # base -> FAST-LIO body (IMU), same axes
    c = cloud_msg(np.c_[p - IMU_IN_BASE, np.zeros(len(p))])            # recordable: ~2k points, 3 Hz (the image is 12 MB/s)
    c.header.stamp, c.header.frame_id = m.header.stamp, "body"
    pub_dbody.publish(c)


def on_depth_body(m):
    a = np.frombuffer(bytes(m.data), np.float32).reshape(-1, 4)
    depths.append((stamp(m), a[:, :3].astype(np.float64), time.time()))


def on_path(m):
    kf = np.array([(p.pose.position.x, p.pose.position.y, p.pose.position.z, yaw_of(p.pose.orientation))
                   for p in m.poses]).reshape(-1, 4)
    if args.z_mode == "flat":
        kf[:, 2] = 0.0                       # scans are stored relative to keyframes: no SLAM z in them either
    with lock:
        n0 = len(S["kf"])
        if n0 >= 5 and len(kf) < n0 // 2:      # PGO only grows: a short path = SLAM restarted, new odometry origin
            S["reset"] = (n0, len(kf))
        S["kf"] = kf


def reset_map():
    """SLAM restarted (NX 2026-12-21: panel SLAM stop + start in the hallway): the new FAST-LIO starts at (0, 0) where the
    robot stands now, but the old map is in the old frame -> the robot 'stood' in the explored room, no goal ('nothing
    reachable left'), and the rebuilt map was a mix of both frames (no scan added for minutes). Start over from here."""
    global M, DET, LOCK, BUMP, P
    with lock:
        n0, n1 = S["reset"]
        M = V.VoxelMap(min_scans=args.min_scans, max_rays=3000)
        DET = None if args.no_glass else GlassDetector(i_spike=args.i_spike, dual=False)
        LOCK, BUMP, P = V.VerticalLock(), BumpDetector(), None
        odoms.clear()
        scans.clear()
        dbgs.clear()
        DR.clear()
        S.update(T=(0.0, 0.0, 0.0, 0.0), T_tf=(0.0, 0.0, 0.0, 0.0), C=(0.0, 0.0, 0.0, 0.0), odo_last=None, pose=None, goal=None, path=None, none_t=None, done=False, event=True, reset=None, t_dec=0.0,
                 want=None, prog=None, fail=None, recov=None, still=None, carrot_xy=None, trail_xy=collections.deque(maxlen=200), slam_bad=False, odo_hist=collections.deque(maxlen=200), walk_ref=None,
                 stall_h=None, stall_lp=None, stalled=False)
    say("SLAM restarted (keyframes %d -> %d): voxel map, clues and goals cleared, exploring from here" % (n0, n1))


def on_dbg(m):
    """[state, cmd 5 (vx vy wz h roll), est 5 (vx vy vz h roll), roll, pitch, yaw, ...]"""
    d, now = m.data, time.time()
    if len(d) > 13:
        DR.append((now, float(d[6]), float(d[7]), float(d[13]), float(d[8])) if int(d[0]) == 3 else
                  (now, 0.0, 0.0, float(d[13]), 0.0))             # not walking: standing or lying still
    if len(d) <= 12 or int(d[0]) not in (2, 3):
        return
    dbgs.append((now, float(d[11]), float(d[12]), float(d[9]) if d[9] > 0.05 else args.base_h))
    if int(d[0]) == 3:
        S["t_walk"] = now
        if args.live and args.recover > 0:
            stuck_check(now, math.hypot(d[1], d[2]), math.hypot(d[6], d[7]))
    if int(d[0]) == 3 and S["pose"] is not None:
        c = BUMP.update(now, float(d[1]), float(d[2]), float(d[6]), float(d[7]))
        if c is not None:
            x, y, z, yaw = S["pose"]
            with lock:
                M.add_bump(x, y, z, yaw + c, kf=kf_now()[0], kf_pose=kf_now()[1])
            S["event"] = True
            say("bump: walking command without motion, wall marked ahead")
            pr = S.get("prog")
            if args.live and pr is not None:
                pr["bumps"] += 1
                if pr["bumps"] >= args.fail_bumps:
                    S["fail"] = (pr["g"], "%d bumps on the way" % pr["bumps"])


def kf_now():
    k = S["kf"]
    return (len(k) - 1, tuple(k[-1])) if len(k) else (-1, (0.0, 0.0, 0.0, 0.0))


def to_map(p):
    tx, ty, tz, a = S["T"]
    c, s = math.cos(a), math.sin(a)
    return np.array([tx + c * p[0] - s * p[1], ty + s * p[0] + c * p[1], tz + p[2]])


def to_odom(x, y):
    tx, ty, _, a = S["T"]
    c, s = math.cos(a), math.sin(a)
    return c * (x - tx) + s * (y - ty), -s * (x - tx) + c * (y - ty)


def dframe():
    return args.disp_frame if S.get("lvl") else "map"


def floor_z(ox, oy):
    """z of the floor (level z = 0) at odometry x, y: goal arrows on the floor in RViz; the nav only uses x, y."""
    lv = S.get("lvl")
    if not lv:
        return 0.0
    r, tz = lv
    return -(r[0] * ox + r[1] * oy + tz) / r[2] if abs(r[2]) > 0.5 else 0.0


def lookups():
    try:
        tr = tf_buf.lookup_transform("map", args.odom_frame, rclpy.time.Time()).transform
        S["T_tf"] = (tr.translation.x, tr.translation.y, tr.translation.z, yaw_of(tr.rotation))
    except Exception:  # noqa: BLE001  (no PGO yet: identity)
        pass
    set_T()
    try:                                       # level_tf.py: z of the floor at an odometry x, y (display only)
        tr = tf_buf.lookup_transform(args.disp_frame, args.odom_frame, rclpy.time.Time()).transform
        q = tr.rotation
        r2 = (2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y))
        S["lvl"] = (r2, tr.translation.z)
    except Exception:  # noqa: BLE001
        S["lvl"] = None
    if S["lidar"] is None:
        try:
            t = tf_buf.lookup_transform("body", "hesai_lidar", rclpy.time.Time()).transform.translation
            S["lidar"] = np.array([t.x, t.y, t.z])
        except Exception:  # noqa: BLE001
            pass


def work():
    global P
    while rclpy.ok():
        if S.get("reset"):
            reset_map()
        if S.get("want") is not None:
            r, S["want"] = S["want"], None
            plan_step(r)
        if depths:
            add_depth(*depths.popleft())
        if not scans:
            time.sleep(0.01)
            continue
        st, xyz, inten, t_rx = scans.popleft()
        with lock:
            k = min(odoms, key=lambda s: abs(s - st)) if odoms else None
            od = odoms[k] if k is not None and abs(k - st) < 0.05 else None
        if od is None:
            continue
        R, t = od
        lid = S["lidar"] if S["lidar"] is not None else np.array([0.17, 0.0, 0.09])
        yl = math.atan2(R[1, 0], R[0, 0])
        imu = min(dbgs, key=lambda d: abs(d[0] - t_rx)) if dbgs else None
        if imu is not None and abs(imu[0] - t_rx) < 0.1:
            Rg, h = rp_mat(imu[1], imu[2]), imu[3]
        elif args.z_mode == "flat":       # walker not standing (lying: the body is ~0.2 m lower): heights unknown, skip
            continue
        else:
            c, s = math.cos(-yl), math.sin(-yl)
            Rg, h = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R, args.base_h
        yaw = yl + S["T"][3]
        b = to_map(t)
        cy, sy = math.cos(yaw), math.sin(yaw)
        Ry = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        S["h_last"] = h
        zb = args.imu_above_base + h if args.z_mode == "flat" else b[2] + LOCK.off
        pts = xyz @ (Ry @ Rg).T + np.array([b[0], b[1], zb])
        org = (Ry @ Rg) @ lid + np.array([b[0], b[1], zb])
        zf = zb - args.imu_above_base - h
        # FAST-LIO keeps no ring / azimuth: the beam's angles in the LiDAR frame give them back
        rel = xyz - lid
        ring = np.clip(np.round((np.degrees(np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))) + 15) / 2), 0, 15)
        az = np.floor((np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360.0) / 0.36).astype(np.int64)
        with lock:
            dz = LOCK.correct(P.L if P else None, pts, b[0], b[1], zf) if args.z_mode == "slam" else 0.0
            pts[:, 2] += dz
            org[2] += dz
            zf += dz
            pose = (float(b[0]), float(b[1]), float(zf), yaw)
            M.add_pose(*pose[:3])
            kf, kp = kf_now()
            if args.mirror:
                mir = M.mirror_mask(pts, org, zf, nb=args.mirror_nb, r_keep=args.mirror_r)
                if mir.any():
                    keep = ~mir
                    pts, inten, ring, az = pts[keep], inten[keep], ring[keep], az[keep]
                    S["n_mirror"] = S.get("n_mirror", 0) + int(mir.sum())
            if DET is None:
                M.add_scan(pts, org, kf, kp)
            else:
                DET.process(M, pts, inten, ring.astype(np.int64), az, np.zeros(len(pts), int), org, zf, kf, kp)
            if P is None:
                P = VoxelPlanner(Belief3D(pose[:2], zf, args.start_floor, size_m=args.grid_m, n_unclued=args.n_unclued),
                                 arrive=args.arrive,
                                 layer_kw=dict(h_up=args.h_up, h_down=args.h_up, max_slope_deg=args.max_slope,
                                               boundary_w=args.boundary_w, boundary_l=args.boundary_l,
                                               v_creep=args.creep_v if args.creep_v > 0 else None))
                P.own_diag = bool(args.own_diag)
                S["home"] = pose[:3]
                P.drop_band = tuple(args.drop_band)
                P.gain_r, P.min_gain, P.look_r360 = args.gain_r or None, args.min_gain, args.look_r360
                P.pend_open = int(args.pend_open)
                P.dead_after = args.dead_after
                P.near_done = bool(args.near_done)
                P.frontier_r = args.frontier_r
                P.frontier_far, P.far_gain, P.exhaust_r = args.frontier_far, args.far_gain, args.exhaust_r
                P.wall_band, P.rel_gain, P.centre_s, P.goal_clear = args.wall_band, args.rel_gain, args.centre_s, args.goal_clear
                P.mix_gain, P.front_band, P.plain_rate = args.mix_gain, args.front_band, bool(args.plain_rate)
                P.arrive_dead = args.arrive_dead
            elif P.L is not None:
                P.look(pose)
            S["pose"] = pose
        S["n"] += 1


def add_depth(st, xyz, t_rx):
    """D435i points (body frame) into the map like a scan, from the camera: floor and obstacles 0.3-3 m ahead. No glass
    check (no intensity), no pose update (the LiDAR scans keep the height lock)."""
    with lock:
        k = min(odoms, key=lambda s: abs(s - st)) if odoms else None
        od = odoms[k] if k is not None and abs(k - st) < 0.05 else None
    if od is None or P is None or len(xyz) == 0:
        return
    R, t = od
    yl = math.atan2(R[1, 0], R[0, 0])
    imu = min(dbgs, key=lambda d: abs(d[0] - t_rx)) if dbgs else None
    if imu is not None and abs(imu[0] - t_rx) < 0.1:
        Rg = rp_mat(imu[1], imu[2])
    elif args.z_mode == "flat":
        return
    else:
        c, s = math.cos(-yl), math.sin(-yl)
        Rg = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    yaw = yl + S["T"][3]
    b = to_map(t)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ Rg
    with lock:
        zb = args.imu_above_base + S.get("h_last", args.base_h) if args.z_mode == "flat" else b[2] + LOCK.off
        off = np.array([b[0], b[1], zb])
        pts = xyz @ Rw.T + off
        org = Rw @ (CAM_IN_BASE - IMU_IN_BASE) + off
        kf, kp = kf_now()
        if args.mirror:
            zf = zb - args.imu_above_base - S.get("h_last", args.base_h)
            mir = M.mirror_mask(pts, org, zf, nb=args.mirror_nb, r_keep=args.mirror_r)
            pts = pts[~mir]
            S["n_mirror"] = S.get("n_mirror", 0) + int(mir.sum())
        M.add_scan(pts, org, kf, kp)
    S["n_depth"] = S.get("n_depth", 0) + 1


def add_clue(c, text, pose):
    with lock:
        if P is None:
            return say("no map yet: clue ignored")
        fl = int(P.b.levels.floor_of(pose[2]))
        k = P.b.add_clue(c, pose[0], pose[1], pose[3], fl)
        S["event"] = True
    say("clue %d: direction %s distance %s floor %s: %s" % (k, c.get("direction_deg"), c.get("distance_m"),
                                                           P.b.clues[k]["target_floor"], text))


def on_clue_json(m):
    c, bad = SCH.normalize(json.loads(m.data))
    if c is not None and c["utterance"] == "clue" and S["pose"] is not None:
        add_clue(c, "json", S["pose"])


def on_clue(m):
    pose = S["pose"]

    def run():
        body = json.dumps({"messages": [{"role": "user", "content": PROMPTS["ft1"].format(u=m.data)}],
                           "temperature": 0, "max_tokens": 200}).encode()
        try:
            rq = urllib.request.Request(args.parser + "/v1/chat/completions", body, {"Content-Type": "application/json"})
            raw = json.loads(urllib.request.urlopen(rq, timeout=60).read())["choices"][0]["message"]["content"]
            c, _ = SCH.normalize(SCH.extract_json(raw))
        except Exception as e:  # noqa: BLE001  (service down: keep searching without the clue)
            return say("parser failed (%s): clue ignored: %s" % (e, m.data))
        if c is None or c["utterance"] != "clue":
            return say("not a clue: %s" % m.data)
        add_clue(c, m.data, pose)
    if pose is not None:
        threading.Thread(target=run, daemon=True).start()


def found(x, y):
    with lock:
        if P is not None and S["pose"] is not None:
            k = P.b.victim_found(x, y, S["pose"][2])
            S["event"] = True
            say("person found at (%.1f, %.1f), clue %s" % (x, y, k))


def pose_msg(frame, x, y, z, yaw):
    m = PoseStamped()
    m.header.frame_id, m.header.stamp = frame, node.get_clock().now().to_msg()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
    m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def cloud_msg(pts):
    m = PointCloud2()
    m.header.frame_id, m.header.stamp = dframe(), node.get_clock().now().to_msg()
    m.height, m.width = 1, len(pts)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(("x", "y", "z", "intensity"))]
    m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 16, 16 * len(pts), True
    m.data = np.ascontiguousarray(pts, np.float32).tobytes()
    return m


def terrain_msg():
    """The robot's floor as terrain_node.py would publish it."""
    b, L = P.b, P.L
    f = int(b.fidx(S["pose"][2]))
    g = np.full((b.n, b.n), -1, np.int8)
    k = b.known[f]
    g[k == 0] = 0
    l, i, j = np.nonzero((L.cls == V.CREEP) | (L.cls == V.RIM))
    z = (L.zi[l, i, j] + L.org[2] + 1) * L.zres
    on = np.abs(z - b.levels.z[b.floors[f]]) < 1.5
    ii, jj = i + L.org[0] - b.g0[0], j + L.org[1] - b.g0[1]
    on &= (ii >= 0) & (ii < b.n) & (jj >= 0) & (jj < b.n)
    g[ii[on], jj[on]] = np.where(L.cls[l, i, j][on] == V.CREEP, 60, 100)
    g[k == 1] = 100
    w = P.win
    m = OccupancyGrid()
    m.header.frame_id, m.header.stamp = dframe(), node.get_clock().now().to_msg()
    sub = g[w[0], w[1]].T                                   # row = y
    m.info.resolution, m.info.width, m.info.height = 0.2, int(sub.shape[1]), int(sub.shape[0])
    m.info.origin.position.x = float((w[0].start + b.g0[0]) * 0.2)
    m.info.origin.position.y = float((w[1].start + b.g0[1]) * 0.2)
    m.info.origin.orientation.w = 1.0
    m.data = sub.reshape(-1).tolist()
    return m


def stuck_check(now, v_cmd, v_est):
    """Commanded to walk, not moving: wedged (chair legs, a table end, a floor edge the carrot cut across)."""
    if S.get("recov") is not None or S["pose"] is None:
        S["t_stuck"] = now
        return
    if v_cmd < 0.12 or v_est > 0.06:
        S["t_stuck"] = now
        return
    if now - S.get("t_stuck", now) < args.recover:
        return
    S["t_stuck"] = now
    recover(now, "wedged")


def recover(now, why):
    """Back out ~1 m along the own trail, then plan again from there; the second time for one goal gives it up."""
    x, y = S["pose"][:2]
    # the way it came, ~1 m of it (a straight line to a point 1 m back cut across the chair leg it had walked around)
    way, L_, tr = [(x, y)], 0.0, S.get("trail_xy", ())
    for q in reversed(tr):
        L_ += math.hypot(q[0] - way[-1][0], q[1] - way[-1][1])
        way.append((float(q[0]), float(q[1])))
        if L_ > 1.0:
            break
    for _ in range(max(len(way) - 2, 0) if L_ > 0.5 else 0):   # the trail now ends where the back-out ends
        tr.pop()
    back = np.array(way) if L_ > 0.5 else None
    S["still"] = (now, x, y)
    pr = S.get("prog")
    if pr is not None:
        pr["stuck"] = pr.get("stuck", 0) + 1
        pr["t"] = now
        if pr["stuck"] >= 2:
            S["fail"] = (pr["g"], "%s twice on the way" % why)
            cq = S.get("carrot_xy")
            if why == "not moving" and cq is not None and math.hypot(cq[0] - x, cq[1] - y) > 0.2:
                # it could not get to the carrot (sim: a glass wall it slid along, the map had floor behind it):
                # what the bump detector does for a push, toward the carrot
                with lock:
                    M.add_bump(x, y, S["pose"][2], math.atan2(cq[1] - y, cq[0] - x), kf=kf_now()[0], kf_pose=kf_now()[1])
    if back is None:
        return
    S["recov"] = (back, now + 8.0)
    say("%s: backing out %.1f m the way it came, to (%.1f, %.1f)" % (why, L_, back[-1, 0], back[-1, 1]))


def still_check(now):
    """(--live) Walking with a goal but getting no nearer to the carrot (standing at a door frame, turning blocked by
    chair legs, sliding along a glass wall)."""
    if not args.live or args.still_s <= 0 or S["pose"] is None:
        return
    x, y = S["pose"][:2]
    st = S.get("still")
    cq = S.get("carrot_xy")
    walking = now - S.get("t_walk", 0.0) < 0.5 and S["goal"] is not None and S.get("recov") is None
    gain = 1.0 if st is None or cq is None else \
        math.hypot(cq[0] - st[1], cq[1] - st[2]) - math.hypot(cq[0] - x, cq[1] - y)
    # a new goal (> 1 m away from the last) restarts the clock: turning round to it is not being wedged (NX 12-21
    # basement: 'not moving' fired 1 s after the goal flipped behind the robot, which was walking at 0.45 m/s)
    g, sg = S["goal"], S.get("still_goal")
    newg = g is not None and (sg is None or math.hypot(g[0] - sg[0], g[1] - sg[1]) > 1.0)
    if newg:
        S["still_goal"] = g
    if st is None or not walking or gain > 0.25 or newg:
        S["still"] = (now, x, y)
    elif now - st[0] > args.still_s:
        recover(now, "not moving")


def line_ok(L, x0, y0, x1, y1, z):
    """Every 0.1 m of the segment over a traversable column near height z."""
    n = max(int(math.hypot(x1 - x0, y1 - y0) / 0.1), 1)
    X, Y = L.shape[0], L.shape[1]
    for k in range(1, n + 1):
        i, j = L.col(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)
        if not (0 <= i < X and 0 <= j < Y):
            return False
        ids = L.nid[:, i, j]
        ids = ids[ids >= 0]
        if not len(ids) or np.abs((L.node_zi[ids] + L.org[2] + 1) * L.zres - z).min() > 0.25:
            return False
    return True


def remaining(path, pose):
    """Path length from the robot's nearest path point to the end (+ the distance to that point)."""
    xy = path[:, :2]
    d = np.hypot(xy[:, 0] - pose[0], xy[:, 1] - pose[1])
    i = int(d.argmin())
    return float(d[i] + np.hypot(*np.diff(xy[i:], axis=0).T).sum())


def progress(now):
    """(--live) Give the goal up when walking brings the robot no closer to it for --no_progress_s. The clock runs only
    while the walker is in its policy state (standing / stopped by the pilot does not count)."""
    g, path, pose = S["goal"], S.get("path"), S["pose"]
    if not args.live or g is None or path is None or len(path) == 0 or pose is None or S.get("fail"):
        return
    pr = S.get("prog")
    if pr is None or math.hypot(pr["g"][0] - g[0], pr["g"][1] - g[1]) > 1.0:
        pr = S["prog"] = dict(g=g, best=float("inf"), t=now, bumps=0)
    rem = remaining(path, pose)
    if rem < pr["best"] - 0.3:
        pr["best"], pr["t"] = rem, now
    elif now - S.get("t_walk", 0.0) > 0.5 or S.get("recov") is not None:
        pr["t"] = now                                                 # not walking / backing out: the clock waits
    elif now - pr["t"] > args.no_progress_s:
        S["fail"] = (pr["g"], "%.0f s walking without getting closer (%.1f m left)" % (now - pr["t"], rem))


def decide():
    """Every tick: is a new layer and goal due? The work thread computes it between two scans. With the plan in this
    (executor) thread the two threads fought over the GIL and the scan thread got ~0 scans/s for minutes (NX 12-21)."""
    lookups()
    pose = S["pose"]
    if P is None or pose is None or S.get("reset") or S.get("want") is not None:
        return
    g, now = S["goal"], time.time()
    progress(now)
    still_check(now)
    if S.get("fail"):
        S["event"] = True
    reached = g is not None and P.L is not None and P.arrived(pose, g)
    if not reached and g is not None and args.handoff > 0 and S.get("path") is not None and len(S["path"]) and \
            remaining(S["path"], pose) < args.handoff:
        reached = True
    since = now - S.get("t_dec", 0.0)
    if since < args.min_decide or not (reached or S["event"] or since >= args.decide):
        return
    S["want"] = reached


def stall_check(pose, wide):
    """Exploration complete when walking stopped paying: the last stall_m metres walked to goals only the wide look
    found (the frontier beside the walked nodes used up) added fewer than stall_cells searched cells. All walking
    counted, the walk back up a seen corridor to its unexplored far end fired it at 0.76 coverage (sim). After full coverage the basement-map sim walked 150-250 m more between rooms seen only as walls (no
    floor returns) at both ends of the 58 m corridor; real dark or glossy floors behind a door do the same.
    -> (new cells,) once when it fires, else None. (called under lock)"""
    if args.stall_m <= 0 or S.get("stalled") or P.b.clues or S.get("homing"):
        return None
    if P.failed:
        # a goal given up for a while (a person in the corridor, a wedge) hides whatever lies behind it, so the walking
        # meanwhile shows nothing new by construction: count afresh once it is back (sim 12-22: 'complete' at 0.33
        # coverage while the whole corridor was skipped for 180 s)
        S["stall_h"] = None
        return None
    lp = S.get("stall_lp")
    S["stall_lp"] = (pose[0], pose[1])
    h = S.get("stall_h")
    if h is None:
        h = S["stall_h"] = collections.deque()
        S["walk_m"] = 0.0
    if lp is not None and wide:
        S["walk_m"] += math.hypot(pose[0] - lp[0], pose[1] - lp[1])
    n = int(P.b.searched.sum())
    h.append((S["walk_m"], n))
    while len(h) > 1 and h[1][0] <= S["walk_m"] - args.stall_m:
        h.popleft()
    if h[0][0] > S["walk_m"] - args.stall_m:                        # not that far walked yet
        return None
    k = n - h[0][1]
    if k >= args.stall_cells:
        return None
    if args.live and args.clear_bumps:
        nb = M.clear_bumps()
        if nb:
            # a bump wall in a narrow spot sealed the rest of the corridor; the wide look kept the robot busy with
            # rooms seen as walls only, so the no-goal branch never forgot it (sim: complete at 0.78 coverage)
            S["stall_h"] = None
            return ("bumps", nb)
    S["stalled"], S["done"] = True, True
    return (k,)


def plan_step(reached):
    """New layer + goal (work thread)."""
    pose, g = S["pose"], S["goal"]
    now = time.time()
    S["t_dec"], S["event"], t0 = now, False, time.time()
    with lock:
        P.b.t = now
        if len(S["kf"]) and M.maybe_rebuild({i: tuple(p) for i, p in enumerate(S["kf"])}):
            M.trail = [(p[0], p[1], 0.0 if args.z_mode == "flat" else p[2] + LOCK.off - args.imu_above_base - args.base_h)
                       for p in S["kf"]]
            say("loop closure: voxel map rebuilt (%d keyframes)" % len(S["kf"]))
        if S.get("slam_bad"):
            S["path"], S["goal"] = None, None
            return
        P.update_map(M, pose)
        f = S.pop("fail", None)
        if f is not None:
            dur = P.give_up(f[0], now)
            S["prog"] = None
            if math.isinf(dur):
                say("gave up the goal (%.1f, %.1f): %s; %d times there now: never going back to it" % (
                    f[0][0], f[0][1], f[1], P.dead_after))
            else:
                say("gave up the goal (%.1f, %.1f): %s; skipping it and whatever lies behind it for %.0f s" % (
                    f[0][0], f[0][1], f[1], dur))
        if g is not None and P.arrived(pose, g) and not S.get("homing"):
            P.note_arrival(g)
        t1 = time.time()
        goal, path = P.next_goal(pose, now)
        if goal is not None and P.info.get("wide") and (S.get("wide_g") is None or
                                                       np.linalg.norm(np.subtract(goal, S["wide_g"])) > 1.0):
            S["wide_g"] = tuple(goal)
            say("no frontier next to the walked nodes: wider look found (%.1f, %.1f), %d open cells" % (
                goal[0], goal[1], int(P.info["G"][0])))
        if goal is not None and reached and np.linalg.norm(np.subtract(goal, g)) < 0.6:
            P.reached_unresolved(g, now)
            goal, path = P.next_goal(pose, now)
        exl, P.exh_log = P.exh_log, []
        stall = stall_check(pose, goal is not None and bool(P.info.get("wide")))
        if S.get("stalled"):
            goal, path = None, []
        ter = terrain_msg() if args.terrain_grid else None
    for q, k in exl:
        if k >= 10:
            say("stood at (%.1f, %.1f) and looked: %d cells around it stay unknown (no returns), done with them" % (
                q[0], q[1], k))
    if stall and stall[0] == "bumps":
        say("walking finds nothing new: forgetting the bump walls in %d blocks (a narrow spot may have closed the way) "
            "before saying exploration complete" % stall[1])
    elif stall:
        say("exploration complete: the last %.0f m walked looked at only %d new cells (%.1f m2): what is left does not "
            "resolve by walking to it" % (args.stall_m, stall[0], stall[0] * 0.04))
    if ter is not None:
        pub_ter.publish(ter)
    S["goal"] = None if goal is None else tuple(goal)
    S["path"] = None if goal is None else np.asarray(path, float)
    if goal is None:
        if now - S.get("t_hb", 0.0) > 10.0:            # the 'scans ...' line below only comes with a goal
            S["t_hb"] = now
            log.info("no goal (%s): scans %d, depth %d, blocks %d, nodes %d, layer %.0f ms" % (
                getattr(P, "info", {}).get("why", "?"), S["n"], S.get("n_depth", 0), M.n,
                P.L.N if P.L is not None else 0, (t1 - t0) * 1e3))
        S["none_t"] = S["none_t"] or now
        if now - S["none_t"] > 5.0 and not S["done"] and args.live and args.clear_bumps:
            with lock:
                nb = M.clear_bumps()
            if nb:
                # bump walls are permanent: a person in the way or a moved chair sealed a pocket around the robot and it
                # said 'exploration complete' with most of the corridor unwalked (12-22 basement-map sim)
                S["none_t"], S["event"] = None, True
                say("nothing reachable: forgetting the bump walls in %d blocks (a person or a moved thing may have "
                    "closed the way) and looking again" % nb)
                return
        if now - S["none_t"] > 5.0 and not S["done"] and P.failed and args.live and args.forgive_s > 0 \
                and not S.get("stalled"):
            # a goal given up for a while hides whatever lies behind it (the whole corridor when it is near the start):
            # not complete, the given-up goals come back after forgive_s (basement-map sim 12-22: 'complete' at 6 m)
            if not S.get("wait_said"):
                S["wait_said"] = True
                say("nothing reachable while %d given-up goals are skipped: trying them again in %.0f s" % (
                    len(P.failed), args.forgive_s - (now - S["none_t"])))
        elif now - S["none_t"] > 5.0 and not S["done"]:
            S["done"] = True
            say("exploration complete: nothing reachable left unsearched")
        if args.live and now - S["none_t"] > args.forgive_s > 0 and P.failed and not S.get("stalled"):
            with lock:
                k = P.forgive()
            S["none_t"], S["done"], S["event"], S["wait_said"] = None, False, True, False
            say("nothing reachable for %.0f s: trying the %d given-up goals again" % (args.forgive_s, k))
            return
        home = S.get("home")
        if not (args.home and S["done"] and home is not None and (not P.failed or S.get("stalled")) and
                math.hypot(pose[0] - home[0], pose[1] - home[1]) > 1.0):
            S["homing"] = False
            return
        with lock:
            goal, path = P.path_to(pose, home)
        if goal is None or math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < 0.8:
            return
        if not S.get("homing"):
            S["homing"] = True
            say("exploration complete: walking back to the start (%.1f m away)" % math.hypot(pose[0] - home[0],
                                                                                          pose[1] - home[1]))
        S["goal"], S["path"] = tuple(goal), np.asarray(path, float)
    else:
        S["none_t"], S["done"], S["homing"], S["wait_said"] = None, False, False, False
    yaw = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
    pub_goal.publish(pose_msg(dframe(), goal[0], goal[1], goal[2], yaw))
    pm = PathMsg()
    pm.header.frame_id, pm.header.stamp = dframe(), node.get_clock().now().to_msg()
    pm.poses = [pose_msg(dframe(), p[0], p[1], p[2] + 0.05, 0.0) for p in path]
    pub_path.publish(pm)
    po = PathMsg()                                                    # for run_hipan_nav.py --stairs: odometry frame, z = floor
    po.header.frame_id, po.header.stamp = args.odom_frame, pm.header.stamp
    for p in path:
        ox, oy = to_odom(p[0], p[1])
        po.poses.append(pose_msg(args.odom_frame, ox, oy, float(p[2]) + floor_z(ox, oy) if S.get("lvl") else
                                 float(p[2]) - S["T"][2], 0.0))
    pub_podom.publish(po)
    S["n_dec"] = S.get("n_dec", 0) + 1
    if S["n_dec"] % 5 == 1:
        log.info("scans %d, depth %d, blocks %d, nodes %d, floors %s, panes %d, mirror pts %d, layer %.0f ms, goal %.0f ms" % (
            S["n"], S.get("n_depth", 0), M.n, P.L.N, sorted(P.b.levels.z), len(DET.panes) if DET else 0,
            S.get("n_mirror", 0), (t1 - t0) * 1e3, (time.time() - t1) * 1e3))


def carrot():
    """(--live, 5 Hz) pure pursuit on the voxel path: the point --ahead m beyond the robot's nearest path point. The nav
    walks straight at it, so it stays on floor the map has seen (no 2.5D re-plan, no 'heading for the goal directly')."""
    path, pose = S.get("path"), S["pose"]
    if pub_nav is None or pose is None or S.get("slam_bad"):
        return
    rc = S.get("recov")
    if rc is not None:
        way, until = rc
        dw = np.hypot(way[:, 0] - pose[0], way[:, 1] - pose[1])
        seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
        j = int(np.argmin(dw))
        bx, by = way[min(int(np.searchsorted(seg, seg[j] + 0.35)), len(way) - 1)]
        if time.time() > until or dw[-1] < 0.25:
            S["recov"], S["event"] = None, True                       # backed out: plan again from here
        else:
            ox, oy = to_odom(bx, by)
            (pub_back if args.backout else pub_nav).publish(
                pose_msg(args.odom_frame, ox, oy, floor_z(ox, oy), math.atan2(by - pose[1], bx - pose[0]) - S["T"][3]))
            return
    if path is None or len(path) == 0:
        return
    xy = path[:, :2]
    if math.hypot(xy[-1, 0] - pose[0], xy[-1, 1] - pose[1]) < 0.3:      # at the goal: the next plan comes on arrival
        return
    i = int(np.argmin(np.hypot(xy[:, 0] - pose[0], xy[:, 1] - pose[1])))
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy[i:], axis=0).T))]
    k = i + min(int(np.searchsorted(seg, args.ahead)), len(seg) - 1)
    L = P.L if P is not None else None
    if args.carrot_los and L is not None:
        while k > i + 1 and not line_ok(L, pose[0], pose[1], xy[k, 0], xy[k, 1], path[k, 2]):
            k -= 1
    while args.carrot_min > 0 and k < len(xy) - 1 and math.hypot(xy[k, 0] - pose[0], xy[k, 1] - pose[1]) < args.carrot_min:
        k += 1
    q = xy[k]
    S["carrot_xy"] = (float(q[0]), float(q[1]))
    ox, oy = to_odom(q[0], q[1])
    pub_nav.publish(pose_msg(args.odom_frame, ox, oy, floor_z(ox, oy), math.atan2(q[1] - pose[1], q[0] - pose[0]) - S["T"][3]))


def publish_cloud():
    if P is None or P.L is None:
        return
    with lock:
        occ, gl = M.occupied_points()
        sp = P.L.support_points()
    a = np.concatenate([np.c_[occ, np.where(gl, 11, 10)], sp[:, :4]])
    pub_cloud.publish(cloud_msg(a))


node.create_subscription(Odometry, "/Odometry", on_odom, 20)
node.create_subscription(PointCloud2, "/rudolph/scan_body" if args.scan_replay else "/cloud_registered_body", on_scan, 5)
pub_sbody = node.create_publisher(PointCloud2, "/rudolph/scan_body", 2)
node.create_subscription(PathMsg, "/pgo/path", on_path, 2)
pub_dbody = node.create_publisher(PointCloud2, "/rudolph/depth_body", 2)
if args.depth_replay:
    node.create_subscription(PointCloud2, "/rudolph/depth_body", on_depth_body, 5)
elif args.depth_hz > 0:
    node.create_subscription(CameraInfo, "/camera/depth/camera_info", on_info, 2)
    node.create_subscription(Image, args.depth_topic, on_depth, 2)
node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 5)
node.create_subscription(String, "/rudolph/clue_text", on_clue, 10)
node.create_subscription(String, "/rudolph/clue_json", on_clue_json, 10)
node.create_subscription(Empty, "/rudolph/victim_here", lambda m: found(*S["pose"][:2]) if S["pose"] else None, 10)
node.create_subscription(PointStamped, "/clicked_point", lambda m: found(m.point.x, m.point.y), 10)
pub_ter = node.create_publisher(OccupancyGrid, "/rudolph/terrain", 1) if args.terrain_grid else None
pub_cloud = node.create_publisher(PointCloud2, "/rudolph/voxel_cloud", 1)
pub_goal = node.create_publisher(PoseStamped, "/rudolph/goal", 2)
pub_path = node.create_publisher(PathMsg, "/rudolph/voxel_path", 2)
pub_podom = node.create_publisher(PathMsg, "/rudolph/path_odom", 2)
pub_status = node.create_publisher(String, "/rudolph/status", 2)
pub_nav = node.create_publisher(PoseStamped, "/goal_pose", 2) if args.live else None
pub_back = node.create_publisher(PoseStamped, "/rudolph/backout", 2) if args.live else None
threading.Thread(target=work, daemon=True).start()
node.create_timer(0.25, decide)
node.create_timer(3.0, publish_cloud)
node.create_timer(0.2, carrot)
log.info("RUDOLPH voxel exploration %s, start floor %d" % ("LIVE -> /goal_pose" if args.live else "SHADOW", args.start_floor))
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
