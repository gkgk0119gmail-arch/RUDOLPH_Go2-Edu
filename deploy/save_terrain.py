"""Save the shared 2.5D terrain once (NX, ROS2 foxy): /rudolph/terrain + /rudolph/terrain_cloud -> <out>_terrain.npz/.png.

    python3 save_terrain.py ~/Desktop/3DOG/maps/explore_1129_2030      # remote.sh 'explore stop' calls this

npz: cls (H x W int8: 0 BLOCK, 1 CREEP, 2 FREE, 3 UNKNOWN), origin_xy, res, frame, cloud (N x 4: x y z class).
png: top view, 4 px = 1 cell (0.1 m) (black block, blue creep, white free, grey unknown), north = +y up.
"""
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2

from terrain import decode

out = sys.argv[1]
rclpy.init()
node = rclpy.create_node("save_terrain")
got = {}
node.create_subscription(OccupancyGrid, "/rudolph/terrain", lambda m: got.setdefault("grid", m), 1)
node.create_subscription(PointCloud2, "/rudolph/terrain_cloud", lambda m: got.setdefault("cloud", m), 1)
t0 = time.time()
while time.time() - t0 < 6.0 and not ("grid" in got and "cloud" in got):
    rclpy.spin_once(node, timeout_sec=0.1)
if "grid" not in got:
    print("✗ /rudolph/terrain 이 없습니다 (지형 노드가 꺼져 있나요?)")
    sys.exit(1)
m = got["grid"]
cls = decode(m.data).reshape(m.info.height, m.info.width)
cloud = np.zeros((0, 4), np.float32)
if "cloud" in got:
    cloud = np.frombuffer(bytes(got["cloud"].data), np.float32).reshape(-1, 4)
np.savez_compressed(out + "_terrain.npz", cls=cls, origin_xy=np.array([m.info.origin.position.x, m.info.origin.position.y]),
                    res=m.info.resolution, frame=m.header.frame_id, cloud=cloud)
try:
    import cv2
    pal = np.array([[0, 0, 0], [200, 120, 90], [255, 255, 255], [150, 150, 150]], np.uint8)   # BGR
    img = pal[cls][::-1]
    cv2.imwrite(out + "_terrain.png", cv2.resize(img, (img.shape[1] * 4, img.shape[0] * 4), interpolation=cv2.INTER_NEAREST))
except Exception as e:  # noqa: BLE001
    print("(png skipped: %s)" % e)
cnt = np.bincount(cls.ravel(), minlength=4)
print("✓ 2.5D 지형 저장: %s_terrain.npz/.png (%.0f x %.0f m, 막힘 %d · 숙여 통과 %d · 통과 %d 칸)" % (
    out.split("/")[-1], m.info.width * m.info.resolution, m.info.height * m.info.resolution, cnt[0], cnt[1], cnt[2]))
node.destroy_node()
rclpy.shutdown()
