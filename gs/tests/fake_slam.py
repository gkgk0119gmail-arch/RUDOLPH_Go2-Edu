"""fake /go2/imu, /Odometry, /cloud_registered_body, /pgo/path to try rec_ros.py without a robot."""
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu, PointCloud2, PointField

rclpy.init()
n = rclpy.create_node("fake_slam")
pi, po = n.create_publisher(Imu, "/go2/imu", 50), n.create_publisher(Odometry, "/Odometry", 20)
pc, pp = n.create_publisher(PointCloud2, "/cloud_registered_body", 5), n.create_publisher(Path, "/pgo/path", 2)
path, k, t0 = Path(), 0, time.time()
while time.time() - t0 < float(sys.argv[1]):
    s = n.get_clock().now().to_msg()
    m = Imu()
    m.header.stamp, m.angular_velocity.z = s, 0.5
    pi.publish(m)
    if k % 20 == 0:
        o = Odometry()
        o.header.stamp = s
        o.pose.pose.position.x, o.pose.pose.orientation.w = k * 0.001, 1.0
        po.publish(o)
        c = PointCloud2()
        c.header.stamp, c.height, c.width, c.point_step = s, 1, 20000, 32
        c.fields = [PointField(name=a, offset=b, datatype=7, count=1) for a, b in (("x", 0), ("y", 4), ("z", 8), ("intensity", 16))]
        a = np.zeros((20000, 8), np.float32)
        a[:, 0], a[:, 1], a[:, 2], a[:, 4] = 1.5, np.linspace(-5, 5, 20000), 0.25, 77
        c.data = a.tobytes()
        pc.publish(c)
    if k % 100 == 0:
        q = PoseStamped()
        q.header.stamp, q.pose.position.x, q.pose.orientation.w = s, k * 0.001, 1.0
        path.poses.append(q)
        pp.publish(path)
    k += 1
    time.sleep(0.005)
