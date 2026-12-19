"""Walking command on stairs and steep ramps for v8dp (docs/loco_v8_stairs.md): straight, tall, no roll.
The depth navigation was never trained on stairs, so it hands over where the planned path climbs or drops.
numpy only; used by run_hipan_nav.py --stairs, path from voxel_node.py (/rudolph/path_odom).
"""
import math

import numpy as np

UP, DOWN = 1, -1


class StairCommand:
    def __init__(self, h=0.34, v_up=0.5, v_down=0.8, rise=0.10, look=0.9, tail=0.5, align=0.20, min_known=0.7):
        self.h, self.v_up, self.v_down = h, v_up, v_down
        self.rise, self.look, self.tail, self.align, self.min_known = rise, look, tail, align, min_known
        self.state = 0                                                # 0 off, UP, DOWN
        self.entered = False                                          # lined up once: no turning on the spot on the steps
        self.why = ""

    @staticmethod
    def _at(s, P, q):
        return np.array([np.interp(q, s, P[:, k]) for k in range(3)])

    def update(self, path, pose, known_ahead=None):
        """path [N, 3] (z = floor), pose (x, y, yaw), both odometry frame; known_ahead = share of the height grid known
        0.3-1.0 m ahead (None = no fresh height map). -> [vx, vy, wz, h, roll] or None (= the navigation drives)."""
        P = np.asarray(path, float).reshape(-1, 3)
        if len(P) < 2:
            return self._off() if self.state == 0 else self._wait("path lost")
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
        S = np.arange(0.0, s[-1] + 1e-6, 0.05)
        Q = np.stack([np.interp(S, s, P[:, k]) for k in range(3)], 1)
        i = int(np.argmin(np.hypot(Q[:, 0] - pose[0], Q[:, 1] - pose[1])))
        s0 = S[i]
        a, b = max(s0 - self.tail, 0.0), min(s0 + self.look, s[-1])
        z = np.interp(np.arange(a, b + 1e-6, 0.05), s, P[:, 2])
        if z.max() - z.min() < self.rise:                             # flat behind and ahead
            return self._off()
        if not self.state:
            self.entered = False
        d = self._at(s, P, b)[2] - self._at(s, P, a)[2]
        if not self.entered:
            self.state = UP if d >= 0 else DOWN
        # direction of the flight: the sloped part of the path around the robot
        m = (S >= max(s0 - 0.3, 0)) & (S <= s0 + 1.5)
        R = Q[m]
        if len(R) > 3:
            zz = np.abs(R[:, 2] - R[0, 2]) > 0.03
            k0 = int(np.argmax(zz)) if zz.any() else 0
            R2 = R[max(k0 - 2, 0):]
            R = R2 if len(R2) > 6 else R
        t = R[-1, :2] - R[0, :2]
        if np.hypot(*t) < 0.15:
            return self._wait("flight direction unknown")
        head = math.atan2(t[1], t[0])
        err = math.remainder(head - pose[2], 2 * math.pi)
        n = np.array([-math.sin(head), math.cos(head)])
        side = float(n @ (R[0, :2] - np.array(pose[:2])))             # > 0: the line is to the left
        wz = float(np.clip(1.5 * err, -0.6, 0.6))
        if not self.entered:
            if known_ahead is None or known_ahead < self.min_known:
                return self._wait("no height map ahead")
            if abs(err) > self.align:
                self.why = "lining up"
                return np.array([0.0, 0.0, math.copysign(max(abs(wz), 0.3), wz), self.h, 0.0], np.float32)
            self.entered = True
        v = self.v_up if self.state == UP else self.v_down
        if known_ahead is None:                                       # lost on the steps: standing still is the safe thing
            return self._wait("height map lost on the stairs")
        self.why = "up" if self.state == UP else "down"
        v *= max(0.0, math.cos(min(abs(err) * 2, math.pi / 2)))
        return np.array([v, float(np.clip(1.0 * side, -0.15, 0.15)), wz, self.h, 0.0], np.float32)

    def _off(self):
        self.state, self.entered, self.why = 0, False, ""
        return None

    def _wait(self, why):
        self.why = why
        return np.array([0.0, 0.0, 0.0, self.h, 0.0], np.float32)


def known_ahead(grid):
    """Share of the cells 0.3-1.0 m ahead, |y| <= 0.2 that are known. grid = /hipan/local_map [288]."""
    ok = np.asarray(grid)[144:].reshape(9, 16)
    return float(ok[2:7, 8:].mean())
