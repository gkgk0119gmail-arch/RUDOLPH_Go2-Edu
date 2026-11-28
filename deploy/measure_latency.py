"""End-to-end latency of the depth -> nav -> low-level chain on the NX (run next to run_hipan_nav.py).

    python3 measure_latency.py            # 30 s, prints a table and saves logs/latency_<time>.npz

Measures, all on the NX clock:
  A  depth capture (header stamp) -> received here                 /camera/depth/image_rect_raw
  B  depth period (camera fps)
  C  nav command period                                            /hipan/cmd (or /hipan/cmd_shadow)
  D  nav command published -> used by the C++ low-level tick       first /hipan/debug whose cmd(5) equals it
  E  low-level tick period                                         /hipan/debug (50 Hz)
run_hipan_nav.py logs the rest per tick ("lat": capture->rx, rx->use, compute). Total ~ A + rx->use + compute + D.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--cmd_topic", default="/hipan/cmd")
ap.add_argument("--depth_topic", default="/camera/depth/image_rect_raw")
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node("hipan_latency")
R = dict(depth=[], cmd=[], dbg=[])
pending = []  # (publish rx time, cmd) waiting to be seen in /hipan/debug


def on_depth(m):
    R["depth"].append((time.time(), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))


def on_cmd(m):
    t = time.time()
    c = np.array(m.data, np.float32)
    R["cmd"].append(t)
    if not pending or np.abs(pending[-1][1] - c).max() > 1e-4:
        pending.append((t, c))


D_lag = []


def on_dbg(m):
    t = time.time()
    R["dbg"].append(t)
    c = np.array(m.data[1:6], np.float32)
    for i, (tp, cp) in enumerate(pending):
        if np.abs(cp - c).max() < 1e-3:
            D_lag.append((t - tp) * 1e3)
            del pending[: i + 1]
            break
    while pending and t - pending[0][0] > 1.0:  # never used (overridden / superseded)
        pending.pop(0)


node.create_subscription(Image, args.depth_topic, on_depth, 5)
node.create_subscription(Float32MultiArray, args.cmd_topic, on_cmd, 10)
node.create_subscription(Float32MultiArray, "/hipan/debug", on_dbg, 50)
t0 = time.time()
while time.time() - t0 < args.seconds:
    rclpy.spin_once(node, timeout_sec=0.01)


def stats(name, v):
    v = np.asarray(v, float)
    if len(v) < 2:
        print("%-44s (no data)" % name)
        return
    print("%-44s n %5d  mean %6.1f  p50 %6.1f  p90 %6.1f  p99 %6.1f  max %6.1f ms" % (
        name, len(v), v.mean(), np.median(v), np.percentile(v, 90), np.percentile(v, 99), v.max()))


d = np.array(R["depth"]) if R["depth"] else np.zeros((0, 2))
print("---- latency over %.0f s" % args.seconds)
stats("A depth capture -> received", (d[:, 0] - d[:, 1]) * 1e3 if len(d) else [])
stats("B depth period", np.diff(d[:, 0]) * 1e3 if len(d) else [])
stats("C nav command period", np.diff(R["cmd"]) * 1e3)
stats("D nav publish -> used by low-level tick", D_lag)
stats("E low-level tick period (/hipan/debug)", np.diff(R["dbg"]) * 1e3)
out = Path(__file__).parent / "logs" / time.strftime("latency_%Y%m%d_%H%M%S.npz")
out.parent.mkdir(exist_ok=True)
np.savez(out, depth=d, cmd=np.array(R["cmd"]), dbg=np.array(R["dbg"]), d_lag=np.array(D_lag))
print("log ->", out)
node.destroy_node()
rclpy.shutdown()
