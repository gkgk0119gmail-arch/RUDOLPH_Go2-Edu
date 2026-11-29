"""RUDOLPH search node (NX, ROS2 foxy, python 3.8): text clue + FAST-LIO map/pose -> next search goal.

    python3 rudolph_search.py                      # SHADOW: goals go to /rudolph/goal (rviz only)
    python3 rudolph_search.py --live               # LIVE: goals also go to /goal_pose (run_hipan_nav.py walks there)
    ros2 topic pub --once /rudolph/clue_text std_msgs/String "data: '로봇 오른쪽으로 5미터쯤 한 명 있어요'"
    ros2 topic pub --once /rudolph/victim_here std_msgs/Empty "{}"          # a person found at the robot
    rviz "Publish Point" -> /clicked_point                                     # a person found where clicked

Direction clues are always in the ROBOT's frame (x forward, y left) at the moment the text arrives.
Pipeline: map -> LiveGrid (0.2 m: floor / obstacle band) -> LiveSearch (camera footprint = searched, clue probability
maps, per-reporter Bayesian trust, frontier rate score) -> goal.
Map source (2026-11-29): the loop-closed go2_pgo map. Scans added one by one keep their drift (a wall seen before and
after a drift stays twice, and so do 'searched' and the clue maps), so whenever /pgo/map arrives the grid is rebuilt from
it, 'searched' is replayed along the optimized keyframes (/pgo/path; from scratch when a loop closure moved them), and
the robot pose is odometry through TF map -> camera_init. Everything is in the 'map' frame; the goal for the nav goes
out on /goal_pose in camera_init (the nav works in FAST-LIO odometry). Until the first /pgo/map (or with --map scan)
the grid is built from /cloud_registered as before.
Clue text is parsed in a background thread by the fine-tuned Qwen3-VL-8B Q4 GGUF on the NX's llama-server (default,
prompt ft1), or by sim/clue/serve_parse.py on a GPU PC (--parser http://HOST:8765).
Publishes for rviz: /rudolph/map, /rudolph/searched, /rudolph/belief (OccupancyGrid), /rudolph/goal, /rudolph/status.
"""
import argparse
import json
import math
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Empty, String

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "sim"))
from clue import schema as SCH  # noqa: E402
from clue.live import GoalPolicy, LiveGrid, LiveSearch  # noqa: E402
from clue.prompts import PROMPTS  # noqa: E402
from clue.search2d import CELL, FREE, OCC, UNK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true", help="also publish /goal_pose (the nav student walks there)")
ap.add_argument("--parser", default="llama:http://127.0.0.1:8080",
                help="clue parser: 'llama:URL' = llama-server with the fine-tuned GGUF (prompt ft1, NX), "
                     "or URL of sim/clue/serve_parse.py (POST /parse)")
ap.add_argument("--size", type=float, default=120.0, help="map square [m] around the start pose")
ap.add_argument("--n_unclued", type=int, default=1, help="people expected besides the ones clues mention")
ap.add_argument("--arrive", type=float, default=0.5, help="goal reached within this distance [m]")
ap.add_argument("--replan", type=float, default=10.0, help="replan at least this often [s]")
# goal churn (11-29 corridor run: 329 goals in 279 s, 207 because the frontier goal came into the camera view at once;
# every new goal resets the nav student's memory): hold a goal a few s, don't re-send a nearby one, and only call the
# search done when nothing is reachable for a while
ap.add_argument("--same", type=float, default=1.5, help="a new goal this close to the current one is not re-sent [m]")
ap.add_argument("--done_after", type=float, default=5.0, help="'search done' only after no goal for this long [s]")
# patrol fix (11-29: the robot reversed its corridor direction 20 times in 370 s; 67 of 251 goals were behind it):
# far frontiers cost (C + t0)^kappa, keep the travel direction, and keep a goal unless it is reached / its frontier is
# gone / timeout / a clue arrives / another candidate is switch x better (clue/live.py GoalPolicy)
ap.add_argument("--policy", choices=("tour", "greedy"), default="tour",
                help="tour: first stop of an open tour through frontier clusters (sum E x arrival time + turn cost), "
                     "re-planned every --decide s; greedy: GoalPolicy (kappa / direction / commitment)")
ap.add_argument("--turn_s", type=float, default=6.0, help="tour: seconds per radian of turning on the first leg")
ap.add_argument("--stuck_s", type=float, default=30.0, help="skip a reached-but-unresolved goal cell this long [s]")
ap.add_argument("--kappa", type=float, default=2.0)
ap.add_argument("--w_dir", type=float, default=0.6)
ap.add_argument("--switch", type=float, default=1.5)
ap.add_argument("--decide", type=float, default=2.0, help="re-evaluate the goal this often [s]")
ap.add_argument("--map", choices=("pgo", "scan"), default="pgo",
                help="pgo: grid from the loop-closed /pgo/map (scans only until it arrives); scan: /cloud_registered only")
ap.add_argument("--odom_frame", default="camera_init", help="FAST-LIO odometry frame (= the nav's goal frame)")
ap.add_argument("--rebuild", type=float, default=4.0, help="rebuild the grid from /pgo/map at most this often [s]")
ap.add_argument("--log", default=str(Path(__file__).parent / "logs"))
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node("rudolph_search")
log = node.get_logger()
S = dict(pose=None, pose_t=0.0, grid=None, search=None, goal=None, goal_t=0.0, dirty=True, n_scans=0, msgs=[],
         trail=[], goals=[], odom=None, T=(0.0, 0.0, 0.0, 0.0), pgo_pts=None, pgo_new=False, kf=np.zeros((0, 4)),
         terrain=None, known=None,
         kf_done=np.zeros((0, 4)), rebuild_t=0.0, n_rebuild=0)
FRAME = "map" if args.map == "pgo" else args.odom_frame        # frame of the grid, the pose and the goals
lock = threading.Lock()
Path(args.log).mkdir(parents=True, exist_ok=True)
event_log = open(Path(args.log) / time.strftime("rudolph_%Y%m%d_%H%M%S.jsonl"), "a")


def record(kind, **kw):
    event_log.write(json.dumps({"t": time.time(), "kind": kind, **kw}, ensure_ascii=False) + "\n")
    event_log.flush()


def status(msg):
    log.info(msg)
    S["msgs"] = (S["msgs"] + [time.strftime("%H:%M:%S ") + msg])[-8:]
    pub_status.publish(String(data="\n".join(S["msgs"])))


# -- frames: map <- odom (go2_pgo correction, TF map -> camera_init). Planar: x, y, z offset + yaw ------------------
def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_map(x, y, z=0.0, yaw=0.0):
    tx, ty, tz, ta = S["T"]
    c, s = math.cos(ta), math.sin(ta)
    return tx + c * x - s * y, ty + s * x + c * y, tz + z, yaw + ta


def to_odom(x, y):
    tx, ty, _, ta = S["T"]
    c, s = math.cos(ta), math.sin(ta)
    dx, dy = x - tx, y - ty
    return c * dx + s * dy, -s * dx + c * dy


tf_buf = None
if args.map == "pgo":
    from tf2_ros import Buffer, TransformListener
    tf_buf = Buffer()
    tf_lis = TransformListener(tf_buf, node)


def update_T():
    if tf_buf is None:
        return
    try:
        tr = tf_buf.lookup_transform("map", args.odom_frame, rclpy.time.Time()).transform
    except Exception:  # noqa: BLE001  (no PGO yet: identity)
        return
    S["T"] = (tr.translation.x, tr.translation.y, tr.translation.z, yaw_of(tr.rotation))


# -- inputs ----------------------------------------------------------------------------------------------------
def on_odom(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    with lock:
        S["odom"] = (p.x, p.y, p.z, yaw_of(q))
        S["pose"], S["pose_t"] = to_map(*S["odom"]), time.time()
        px, py = S["pose"][0], S["pose"][1]
        if not S["trail"] or math.hypot(px - S["trail"][-1][0], py - S["trail"][-1][1]) > 0.1:
            S["trail"].append((px, py))
        if S["grid"] is None:
            S["grid"] = LiveGrid(size_m=args.size, center_xy=(px, py))
            S["search"] = LiveSearch((S["grid"].n, S["grid"].n), n_unclued=args.n_unclued)
            status("map started at (%.1f, %.1f) [%s], %.0f m square" % (px, py, FRAME, args.size))


def cloud_xyz(m):
    off = {f.name: f.offset for f in m.fields}
    dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                   "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
    a = np.frombuffer(bytes(m.data), dt, count=m.width * m.height)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1)
    return xyz[np.isfinite(xyz).all(1)]


def on_cloud(m):
    with lock:
        if S["pgo_pts"] is not None or S["grid"] is None or S["pose"] is None or not S["grid"].inside(*S["pose"][:2]):
            return                                   # the PGO map is in charge once it has arrived
        xyz = cloud_xyz(m)
        if args.map == "pgo":                        # odom frame -> map (identity until PGO corrects)
            tx, ty, tz, ta = S["T"]
            c, s = math.cos(ta), math.sin(ta)
            xyz = np.stack([tx + c * xyz[:, 0] - s * xyz[:, 1], ty + s * xyz[:, 0] + c * xyz[:, 1], tz + xyz[:, 2]], 1)
        S["grid"].add_scan(xyz, S["pose"][:3])
        S["n_scans"] += 1


def on_pgo_map(m):
    pts = cloud_xyz(m)
    with lock:
        if S["pgo_pts"] is None:
            status("PGO map in: search grid now follows loop closures (%d points)" % len(pts))
        S["pgo_pts"], S["pgo_new"] = pts, True


def on_pgo_path(m):
    kf = np.array([(p.pose.position.x, p.pose.position.y, p.pose.position.z, yaw_of(p.pose.orientation))
                   for p in m.poses]).reshape(-1, 4)
    with lock:
        S["kf"] = kf


def on_terrain(m):
    from terrain import decode
    cls = decode(m.data).reshape(m.info.height, m.info.width)
    with lock:
        if S["terrain"] is None:
            status("shared terrain in: frontiers and travel use /rudolph/terrain (crouch-passable = passable)")
        S["terrain"] = (cls, m.info.origin.position.x, m.info.origin.position.y, m.info.resolution)
        S["pgo_new"] = True


def pooled_known():
    """The shared 0.1 m terrain seen at the search grid (0.2 m): each search cell looks at 2 x 2 points inside it;
    any BLOCK -> OCC, else any FREE / CREEP -> FREE (crouching is how this robot gets through), else UNK."""
    from clearance_map import BLOCK, CREEP, FREE as T_FREE
    g = S["grid"]
    cls, x0, y0, res = S["terrain"]
    h, w = cls.shape
    known = np.full((g.n, g.n), UNK, np.int8)
    # search cells covering the terrain window
    r_a, c_a = g.cell(x0, y0 + h * res)
    r_b, c_b = g.cell(x0 + w * res, y0)
    r_a, c_a, r_b, c_b = max(0, int(r_a)), max(0, int(c_a)), min(g.n - 1, int(r_b)), min(g.n - 1, int(c_b))
    if r_a > r_b or c_a > c_b:
        return known
    rr, cc = np.mgrid[r_a:r_b + 1, c_a:c_b + 1]
    wx, wy = g.world(rr, cc)
    blk, pas = np.zeros(rr.shape, bool), np.zeros(rr.shape, bool)
    for dx in (-CELL / 4, CELL / 4):
        for dy in (-CELL / 4, CELL / 4):
            ti = np.floor((wy + dy - y0) / res).astype(int)
            tj = np.floor((wx + dx - x0) / res).astype(int)
            inb = (ti >= 0) & (ti < h) & (tj >= 0) & (tj < w)
            v = np.full(rr.shape, -1, np.int16)
            v[inb] = cls[ti[inb], tj[inb]]
            blk |= v == BLOCK
            pas |= (v == T_FREE) | (v == CREEP)
    sub = np.full(rr.shape, UNK, np.int8)
    sub[pas] = FREE
    sub[blk] = OCC
    known[r_a:r_b + 1, c_a:c_b + 1] = sub
    return known


def rebuild_from_pgo():
    """Map from the shared terrain (else the whole loop-closed /pgo/map), 'searched' replayed along the optimized
    keyframes (lock held)."""
    g, s, kf = S["grid"], S["search"], S["kf"]
    if len(kf) == 0:
        return
    if S["terrain"] is not None:
        S["known"] = pooled_known()
    else:
        if S["pgo_pts"] is None:
            return
        g.rebuild(S["pgo_pts"], kf[:, :3])
        S["known"] = g.known()
    # the robot's trail and where it stands now are free (a robot cell left UNKNOWN by the terrain blocked all plans)
    k = S["known"]
    fr = int(math.ceil(0.35 / CELL))
    pts = list(S["trail"][::3]) + ([S["pose"][:2]] if S["pose"] else [])
    for x, y in pts:
        r, c = g.cell(x, y)
        r0, r1, c0, c1 = max(0, r - fr), min(g.n, r + fr + 1), max(0, c - fr), min(g.n, c + fr + 1)
        sub = k[r0:r1, c0:c1]
        sub[sub != OCC] = FREE
    s.set_map(k)
    done = S["kf_done"]
    n = min(len(done), len(kf))
    moved = n > 0 and float(np.hypot(*(kf[:n, :2] - done[:n, :2]).T).max()) > 0.3
    if moved or n == 0:                              # loop closure moved past keyframes: replay all
        s.searched[:] = False
        s.nodet[:] = 1.0
        start = 0
    else:
        start = n
    for x, y, _, yaw in kf[start:]:
        if g.inside(x, y):
            s.set_pose(g.cell(x, y), yaw)
            s.look()
    S["kf_done"] = kf.copy()
    S["n_rebuild"] += 1
    S["dirty"] = True
    if moved:
        status("loop closure moved the path: map and searched area rebuilt (%d keyframes)" % len(kf))


def ask_parser(text):
    """-> parsed clue dict (schema-normalized)."""
    if args.parser.startswith("llama:"):     # llama-server (OpenAI chat API), fine-tuned parser, short reply
        body = json.dumps({"messages": [{"role": "user", "content": PROMPTS["ft1"].format(u=text)}],
                           "temperature": 0, "max_tokens": 200}).encode()
        req = urllib.request.Request(args.parser[6:] + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        raw = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["message"]["content"]
        parsed, _ = SCH.normalize(SCH.extract_json(raw))
        if parsed is None:
            raise ValueError("no JSON in reply: %r" % raw[:80])
        return parsed
    body = json.dumps({"text": text}).encode()
    req = urllib.request.Request(args.parser + "/parse", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["parsed"]


def parse_and_add(text, pose_rc, head):
    t = time.time()
    try:
        parsed = ask_parser(text)
    except Exception as e:  # noqa: BLE001  (network / service down: keep searching without the clue)
        status("parser failed (%s): clue ignored: %s" % (e, text))
        record("parse_fail", text=text, error=str(e))
        return
    with lock:
        msg = S["search"].add_clue(parsed, text=text, anchor=(pose_rc, head))
        S["dirty"] = True
        S["clue_event"] = True
    record("clue", text=text, parsed=parsed, latency=time.time() - t, result=msg)
    status("clue (%.1fs): %s -> %s" % (time.time() - t, text, msg))


def on_clue(m):
    with lock:
        if S["search"] is None:
            status("no map yet: clue ignored")
            return
        pose_rc, head = S["search"].pos, S["search"].head      # robot pose when the sentence came in
    status("heard: %s (parsing...)" % m.data)
    threading.Thread(target=parse_and_add, args=(m.data, pose_rc, head), daemon=True).start()


def found_at(x, y):
    with lock:
        if S["search"] is None:
            return
        r, c = S["grid"].cell(x, y)
        msg = S["search"].victim_found((int(r), int(c)))
        S["dirty"] = True
        S["clue_event"] = True
    record("victim", x=x, y=y, result=msg)
    status(msg)


node.create_subscription(Odometry, "/Odometry", on_odom, 10)
node.create_subscription(PointCloud2, "/cloud_registered", on_cloud, 5)
node.create_subscription(String, "/rudolph/clue_text", on_clue, 10)
node.create_subscription(Empty, "/rudolph/victim_here", lambda m: found_at(*S["pose"][:2]) if S["pose"] else None, 10)
def on_clicked(m):
    """rviz 'Publish Point': the point is in rviz's fixed frame (laptop RViz: camera_init)."""
    x, y = m.point.x, m.point.y
    if FRAME == "map" and m.header.frame_id != "map":
        with lock:
            x, y, _, _ = to_map(x, y)
    found_at(x, y)


node.create_subscription(PointStamped, "/clicked_point", on_clicked, 10)
if args.map == "pgo":
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(PointCloud2, "/pgo/map", on_pgo_map, latched)
    node.create_subscription(PathMsg, "/pgo/path", on_pgo_path, 2)
    node.create_subscription(OccupancyGrid, "/rudolph/terrain", on_terrain, 1)
pub_goal = node.create_publisher(PoseStamped, "/rudolph/goal", 2)
pub_nav = node.create_publisher(PoseStamped, "/goal_pose", 2) if args.live else None
pub_map = node.create_publisher(OccupancyGrid, "/rudolph/map", 1)
pub_seen = node.create_publisher(OccupancyGrid, "/rudolph/searched", 1)
pub_bel = node.create_publisher(OccupancyGrid, "/rudolph/belief", 1)
pub_status = node.create_publisher(String, "/rudolph/status", 2)


def grid_msg(data_rows_up):
    """Our grid has row 0 at the top (+y); OccupancyGrid row 0 is at origin (lowest y)."""
    g = S["grid"]
    m = OccupancyGrid()
    m.header.frame_id = FRAME
    m.header.stamp = node.get_clock().now().to_msg()
    m.info.resolution = CELL
    m.info.width = m.info.height = g.n
    m.info.origin.position.x, m.info.origin.position.y = g.x0, g.y1 - g.n * CELL
    m.data = np.flipud(data_rows_up).astype(np.int8).ravel().tolist()
    return m


def publish_goal(rc):
    g, (px, py, _, _) = S["grid"], S["pose"]
    x, y = g.world(*rc)
    yaw = math.atan2(y - py, x - px)

    def pose_msg(frame, gx, gy, gyaw):
        msg = PoseStamped()
        msg.header.frame_id = frame
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = float(gx), float(gy)
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        return msg

    pub_goal.publish(pose_msg(FRAME, x, y, yaw))                 # rviz, search frame
    if pub_nav is not None:                                      # the nav reads /goal_pose as FAST-LIO odometry
        ox, oy = to_odom(x, y) if FRAME == "map" else (x, y)
        pub_nav.publish(pose_msg(args.odom_frame, ox, oy, yaw - (S["T"][3] if FRAME == "map" else 0.0)))
    return float(x), float(y)


POL = GoalPolicy(kappa=args.kappa, w_dir=args.w_dir, switch_ratio=args.switch)


def travel_dir():
    """World angle of the robot's last ~1.5 m of travel (None until it has moved that far)."""
    tr = S["trail"]
    if len(tr) < 2:
        return None
    x1, y1 = tr[-1]
    for x0, y0 in reversed(tr[:-1]):
        if math.hypot(x1 - x0, y1 - y0) >= 1.5:
            return math.atan2(y1 - y0, x1 - x0)
    return None


def cycle():
    update_T()
    with lock:
        if S["search"] is None or time.time() - S["pose_t"] > 1.0:
            return
        if S["pgo_new"] and time.time() - S["rebuild_t"] > args.rebuild:
            S["pgo_new"], S["rebuild_t"] = False, time.time()
            rebuild_from_pgo()
        g, s = S["grid"], S["search"]
        px, py, _, yaw = S["pose"]
        if not g.inside(px, py):
            status("robot outside the %.0f m map square: restart with a larger --size" % args.size)
            return
        s.set_map(S["known"] if S["known"] is not None else g.known())
        s.set_pose(g.cell(px, py), yaw)
        s.look()
        goal = S["goal"]
        reached = goal is not None and math.hypot(goal[0] - px, goal[1] - py) < args.arrive
        event = S.get("clue_event", False)                             # a clue / a found person: decide now
        if not (goal is None or reached or event or time.time() - S.get("decide_t", 0.0) >= args.decide):
            return
        S["decide_t"] = time.time()
        S["clue_event"] = False
        tour = args.policy == "tour"
        now = time.time()
        S["stuck"] = [(c, u) for c, u in S.get("stuck", []) if u > now]
        tgt, _ = s.next_goal(tour=tour, turn_s=args.turn_s, exclude=[c for c, _ in S["stuck"]])
        if tour and reached and tgt is not None and goal is not None and math.hypot(*np.subtract(g.world(*tgt), goal)) < 0.6:
            # 11-29 20:33: the same cell next to the robot was re-sent every 0.5 s (216 goals, 2 distinct): the robot
            # is there, but the camera never faced the unsearched cells beside / behind it -> skip it for a while
            S["stuck"].append((tuple(int(v) for v in g.cell(*goal)), now + args.stuck_s))
            tgt, _ = s.next_goal(tour=tour, turn_s=args.turn_s, exclude=[c for c, _ in S["stuck"]])
            status("goal reached but its area is still unseen from here: skipped for %.0f s" % args.stuck_s)
        S["dirty"] = False
        if tgt is not None:
            if tour:
                why = "reached" if reached else "clue" if event else "tour"
            else:
                tgt, why = POL.pick(s.ranked, s.pos, travel_dir(), time.time(), reached=reached, event=event)
        if tgt is None:
            S.setdefault("none_t", time.time())
            if goal is not None and not reached and time.time() - S["none_t"] < args.done_after:
                return                                                  # a passing planning failure: keep walking
            if goal is not None:
                status("nothing reachable left unsearched: search done (%d/%d found)" % (
                    sum(f is not None for f in s.found), len(s.found)))
            S["goal"] = None
            return
        S.pop("none_t", None)
        nx, ny = g.world(*tgt)
        if goal is not None and not reached and math.hypot(nx - goal[0], ny - goal[1]) < args.same:
            S["goal_t"] = time.time()                                   # same place: don't re-send (nav keeps its memory)
            return
        S["goal"], S["goal_t"] = publish_goal(tgt), time.time()
        S["goals"].append(S["goal"])
        record("goal", x=S["goal"][0], y=S["goal"][1], why=why)


def publish_maps():
    with lock:
        if S["search"] is None:
            return
        k = S["search"].known
        occ = np.where(k == OCC, 100, np.where(k == FREE, 0, -1))
        pub_map.publish(grid_msg(occ))
        pub_seen.publish(grid_msg(np.where(S["search"].searched, 100, -1)))
        h = S["search"].heat()
        pub_bel.publish(grid_msg(np.where(h > 0, np.clip(h / max(h.max(), 1e-12) * 100, 1, 100), -1)))
        g = S["grid"]
        np.savez_compressed(Path(args.log) / "rudolph_state.npz", frame=FRAME, known=k, searched=S["search"].searched, heat=h,
                            trail=np.array(S["trail"]), goals=np.array(S["goals"]), x0=g.x0, y1=g.y1, cell=CELL,
                            clues=json.dumps([dict(c, anchor_rc=[int(v) for v in c["anchor_rc"]])
                                              for c in S["search"].clues], ensure_ascii=False))


node.create_timer(0.5, cycle)
node.create_timer(2.0, publish_maps)
status("RUDOLPH search %s, parser %s, map %s" % ("LIVE -> /goal_pose" if args.live else "SHADOW", args.parser,
                                                "loop-closed /pgo/map (frame map)" if args.map == "pgo" else "scans"))
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    event_log.close()
    node.destroy_node()
    rclpy.shutdown()
