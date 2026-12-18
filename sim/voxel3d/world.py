"""Synthetic 3D buildings for the voxel-map / planner / glass-detector tests (CPU only, kinematic robot).

A world is a list of axis-aligned boxes (x0, y0, z0, x1, y1, z1) with a material:
  SOLID  walls, slabs, furniture, stair steps (ramps are fine 3 cm steps)
  GLASS  thin transparent panes: the LiDAR mostly sees through them (see lidar.py), the robot cannot pass,
         the head camera sees through them
  SIGN   small retro-reflective patches on walls (bright like glass at normal incidence, but opaque): false-positive
         bait for the glass detector

Kinds (make_world):
  "glass"  one floor: corridor + rooms, glass partitions / closed glass doors / glass exterior wall with a big open
           area behind it (what the old planner drove into)
  "edge"   the robot starts on floor 2 (z = 3 m): open window bays / a missing exterior wall and an atrium hole in the
           slab, no railings; the ground is 3 m below (what the old planner would fall off)
  "multi"  two floors joined by a straight stair (0.15-0.17 m steps); a ramp to a raised stage on floor 1; floor 2 has a
           glass wall and an open window bay; victims on both floors, some clues name the floor ("2층", "위층")

Ground truth for the kinematic robot: support() (highest surface the feet can step onto), body_clear() (what is in the
body volume above a support: blocked / crouch / free, glass or solid), and the victims.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SOLID, GLASS, SIGN = 0, 1, 2
WALL_T, WALL_H, SLAB_T, FLOOR_H = 0.15, 2.8, 0.2, 3.0
STEP_UP, FALL_DZ = 0.20, 0.30          # GT walker: steps <= 0.20 m (trained 0.18 + margin), a drop > 0.30 m = fall
BODY_R, GAP_CROUCH, GAP_STAND = 0.18, 0.31, 0.51


@dataclass
class World:
    boxes: np.ndarray                  # [M, 6] float
    mat: np.ndarray                    # [M] int
    albedo: np.ndarray                 # [M] float (LiDAR reflectivity of solid boxes)
    start: tuple                       # (x, y, z_floor, yaw)
    start_floor: int
    victims: list                      # [(x, y, z_floor)]
    victim_floor: list                 # floor number of each victim
    clues: list                        # schema-like dicts + "victim" index + "anchor_pose" (x, y, yaw) + floor fields
    kind: str = ""
    bounds: tuple = (0.0, 0.0, 0.0, 0.0)   # building footprint x0, y0, x1, y1
    floors: dict = field(default_factory=dict)  # floor number -> slab top z
    walk_cells: dict = field(default_factory=dict)  # floor -> [K, 2] xy of GT walkable 0.2 m cells (coverage metric)

    # ------------------------------------------------------------------------------------------------ queries
    def _cover(self, x, y, r=0.0):
        b = self.boxes
        return (b[:, 0] - r <= x) & (x <= b[:, 3] + r) & (b[:, 1] - r <= y) & (y <= b[:, 4] + r)

    def support(self, x, y, z_feet, up=STEP_UP):
        """Highest top surface under (x, y) that is <= z_feet + up (None: nothing below = void)."""
        m = self._cover(x, y) & (self.boxes[:, 5] <= z_feet + up + 1e-6) & (self.mat != SIGN)
        if not m.any():
            return None
        return float(self.boxes[m, 5].max())

    def body_clear(self, x, y, z, r=BODY_R):
        """Lowest obstacle bottom above the support z within radius r, ignoring things below z + STEP_UP (steps the
        feet handle): -> (gap m, material of the blocking box or None)."""
        b = self.boxes
        m = self._cover(x, y, r) & (b[:, 5] > z + STEP_UP) & (b[:, 2] < z + GAP_STAND + 0.3)
        if not m.any():
            return np.inf, None
        bot = np.maximum(b[m, 2], z + 0.0)
        i = int(np.argmin(bot))
        return float(bot[i] - z), int(self.mat[m][i])

    def pitch(self, x, y, z, yaw, half=0.19):
        """Body pitch (nose up > 0) from the ground under the front and the rear hips."""
        c, s = math.cos(yaw) * half, math.sin(yaw) * half
        a, b = self.support(x + c, y + s, z + 0.1), self.support(x - c, y - s, z + 0.1)
        a, b = (z if q is None or abs(q - z) > 0.4 else q for q in (a, b))
        return math.atan2(a - b, 2 * half)

    def floor_of(self, z):
        return self.start_floor + int(round((z - self.start[2]) / FLOOR_H))


# ---------------------------------------------------------------------------------------------------- builders
class _B:
    def __init__(self, rng):
        self.rng, self.box, self.mat, self.alb = rng, [], [], []

    def add(self, x0, y0, z0, x1, y1, z1, mat=SOLID, alb=None):
        if x1 - x0 < 1e-3 or y1 - y0 < 1e-3 or z1 - z0 < 1e-3:
            return
        self.box.append((min(x0, x1), min(y0, y1), min(z0, z1), max(x0, x1), max(y0, y1), max(z0, z1)))
        self.mat.append(mat)
        self.alb.append(self.rng.uniform(0.25, 0.8) if alb is None else alb)

    def slab(self, x0, y0, x1, y1, ztop, holes=()):
        """Floor slab with rectangular holes (x0, y0, x1, y1): split into strips."""
        rects = [(x0, y0, x1, y1)]
        for hx0, hy0, hx1, hy1 in holes:
            out = []
            for a0, b0, a1, b1 in rects:
                if hx1 <= a0 or hx0 >= a1 or hy1 <= b0 or hy0 >= b1:
                    out.append((a0, b0, a1, b1))
                    continue
                out += [(a0, b0, a1, max(b0, hy0)), (a0, min(b1, hy1), a1, b1),
                        (a0, max(b0, hy0), max(a0, hx0), min(b1, hy1)), (min(a1, hx1), max(b0, hy0), a1, min(b1, hy1))]
            rects = [r for r in out if r[2] - r[0] > 1e-3 and r[3] - r[1] > 1e-3]
        for a0, b0, a1, b1 in rects:
            self.add(a0, b0, ztop - SLAB_T, a1, b1, ztop)

    def wall_x(self, x0, x1, y, z, gaps=(), mat=SOLID, h=WALL_H):
        """Wall along x at y (thickness WALL_T) from floor z, with door / window gaps [(gx0, gx1, gz0, gz1)]."""
        t = WALL_T if mat != GLASS else 0.02
        self._wall(x0, x1, z, h, gaps, lambda a, b, za, zb: self.add(a, y - t / 2, za, b, y + t / 2, zb, mat))

    def wall_y(self, y0, y1, x, z, gaps=(), mat=SOLID, h=WALL_H):
        t = WALL_T if mat != GLASS else 0.02
        self._wall(y0, y1, z, h, gaps, lambda a, b, za, zb: self.add(x - t / 2, a, za, x + t / 2, b, zb, mat))

    @staticmethod
    def _wall(a0, a1, z, h, gaps, put):
        cuts = sorted(gaps)
        a = a0
        for g0, g1, gz0, gz1 in cuts:
            put(a, g0, z, z + h)
            if gz0 > 1e-3:
                put(g0, g1, z, z + gz0)                    # sill
            if gz1 < h - 1e-3:
                put(g0, g1, z + gz1, z + h)                # lintel
            a = g1
        put(a, a1, z, z + h)

    def stairs(self, x0, y0, width, z0, z1, step, tread, axis="x"):
        """Straight stair rising along +axis from (x0, y0) floor z0 to z1: solid blocks from z0 to each step top."""
        n = max(1, int(round((z1 - z0) / step)))
        h = (z1 - z0) / n
        for i in range(n):
            top = z0 + (i + 1) * h
            if axis == "x":
                self.add(x0 + i * tread, y0, z0 - 0.05, x0 + (i + 1) * tread, y0 + width, top)
            else:
                self.add(x0, y0 + i * tread, z0 - 0.05, x0 + width, y0 + (i + 1) * tread, top)
        return n * tread

    def ramp(self, x0, y0, width, z0, z1, slope_deg, axis="x"):
        rise = 0.03
        run = rise / math.tan(math.radians(slope_deg))
        n = max(1, int(math.ceil((z1 - z0) / rise)))
        for i in range(n):
            top = min(z1, z0 + (i + 1) * rise)
            if axis == "x":
                self.add(x0 + i * run, y0, z0 - 0.05, x0 + (i + 1) * run, y0 + width, top)
            else:
                self.add(x0, y0 + i * run, z0 - 0.05, x0 + width, y0 + (i + 1) * run, top)
        return n * run


def _rooms_floor(B, rng, z, x0, x1, yc0, yc1, y_s, y_n, glass_p=0.0, furniture=True, crawl=True, glass_log=None,
                 door_side_skip=()):
    """Corridor y in [yc0, yc1] from x0 to x1, rooms south (y_s..yc0) and north (yc1..y_n). Returns room boxes."""
    rooms = []
    for side, (ya, yb, wy) in (("S", (y_s, yc0, yc0)), ("N", (yc1, y_n, yc1))):
        x = x0
        while x < x1 - 2.5:
            w = min(float(rng.uniform(3.5, 5.5)), x1 - x)
            if x1 - (x + w) < 2.5:
                w = x1 - x
            dx = float(rng.uniform(0.4, max(0.5, w - 1.4)))
            door = (x + dx, x + dx + 1.0, 0.0, 2.1)
            glassy = rng.random() < glass_p
            if glassy:          # glass partition to the corridor: door gap kept (open) or closed glass door
                closed = rng.random() < 0.5
                gaps = [] if closed else [door]
                B.wall_x(x, x + w, wy, z, gaps=gaps, mat=GLASS)
                if glass_log is not None:
                    glass_log.append(("partition", x, wy, closed))
                if closed:      # the room is entered from the neighbour room instead (door in the side wall)
                    pass
            else:
                B.wall_x(x, x + w, wy, z, gaps=[door])
            rooms.append(dict(box=(x, min(ya, yb), x + w, max(ya, yb)), side=side, door=door, glass=glassy))
            if x + w < x1 - 1e-3:   # wall between rooms, sometimes with a door
                gaps = [(min(ya, yb) + 1.0, min(ya, yb) + 2.0, 0.0, 2.1)] if rng.random() < 0.5 else []
                B.wall_y(min(ya, yb), max(ya, yb), x + w, z, gaps=gaps)
            if furniture:
                for _ in range(int(rng.integers(1, 3))):
                    fw, fd = rng.uniform(0.6, 1.4), rng.uniform(0.5, 0.9)
                    fx = rng.uniform(x + 0.4, max(x + 0.5, x + w - fw - 0.4))
                    fy = rng.uniform(min(ya, yb) + 0.5, max(min(ya, yb) + 0.6, max(ya, yb) - fd - 0.5))
                    if rng.random() < 0.5:       # table on legs: crawl gap under it (0.40-0.48 m)
                        top0 = rng.uniform(0.40, 0.48)
                        B.add(fx, fy, z + top0, fx + fw, fy + fd, z + top0 + 0.04)
                        for lx, ly in ((fx, fy), (fx + fw - 0.05, fy), (fx, fy + fd - 0.05), (fx + fw - 0.05, fy + fd - 0.05)):
                            B.add(lx, ly, z, lx + 0.05, ly + 0.05, z + top0)
                    else:                       # cabinet / desk block
                        B.add(fx, fy, z, fx + fw, fy + fd, z + rng.uniform(0.7, 1.8))
            x += w
    if crawl:   # a fallen duct across the corridor: crawl under (bottom 0.36-0.45 m)
        cx = rng.uniform(x0 + 3, x1 - 3)
        bot = rng.uniform(0.36, 0.45)
        B.add(cx, yc0, z + bot, cx + 0.25, yc1, z + bot + 0.25)
        # rubble: low blocks the walker steps over (< 0.12 m)
        for _ in range(2):
            rx = rng.uniform(x0 + 2, x1 - 2)
            B.add(rx, yc0 + 0.3, z, rx + 0.4, yc0 + 0.3 + rng.uniform(0.3, 1.0), z + rng.uniform(0.05, 0.11))
    return rooms


def _signs(B, rng, n, z, x0, x1, y0, y1):
    for _ in range(n):   # retro-reflective patches on the long walls (exit signs, safety tape)
        x = rng.uniform(x0 + 1, x1 - 1)
        y = y0 + WALL_T / 2 + 0.005 if rng.random() < 0.5 else y1 - WALL_T / 2 - 0.005
        B.add(x, y - 0.005, z + rng.uniform(0.3, 1.6), x + 0.4, y + 0.005, z + rng.uniform(1.7, 2.2), mat=SIGN, alb=1.0)


def make_world(kind: str, seed: int, n_victims: int = 4) -> World:
    rng = np.random.default_rng([seed, 7, {"glass": 1, "edge": 2, "multi": 3}[kind]])
    B = _B(rng)
    L = float(rng.uniform(22, 28))      # building length (x)
    yc0, yc1 = 6.0, 8.0                 # corridor
    W = 14.0
    lob = float(rng.uniform(4.0, 6.0))  # lobby at the west end
    floors = {}
    start_floor = 1
    glass_log = []
    fz = [0.0]
    if kind == "multi":
        fz = [0.0, FLOOR_H]
    if kind == "edge":
        fz = [0.0, FLOOR_H]
        start_floor = 2
    # ground (wide: the outside is visible through windows / openings)
    B.add(-15, -15, -0.3, L + 15, W + 15, 0.0, alb=0.3)
    for _ in range(8):   # cars / trees / containers outside
        ox, oy = rng.uniform(-12, L + 12), rng.uniform(-12, W + 12)
        if -1 < ox < L + 1 and -1 < oy < W + 1:
            continue
        B.add(ox, oy, 0.0, ox + rng.uniform(1, 4), oy + rng.uniform(1, 2), rng.uniform(0.8, 2.5))
    stair = None
    if kind == "multi":   # stair core at the east end, south of the corridor: rises along +x
        sx0, sy0, sw = L - 8.0, 1.0, 1.4
        step = float(rng.uniform(0.15, 0.17))
        run = B.stairs(sx0, sy0, sw, 0.0, FLOOR_H, step, 0.30)
        stair = (sx0, sy0, sx0 + run, sy0 + sw)
        B.add(sx0 + run, sy0, FLOOR_H - SLAB_T, L, sy0 + sw, FLOOR_H)          # top landing (part of slab 2)
    atrium = None
    if kind == "edge":
        ax0 = float(rng.uniform(1.0, lob - 3.0)) if lob > 4.5 else 1.0
        atrium = (ax0, 9.5, ax0 + 3.0, 12.5)
    for i, z in enumerate(fz):
        fl = i + 1
        floors[fl] = z
        if z > 0:
            holes = []
            if stair is not None:
                holes.append((stair[0] - 0.3, stair[1], stair[2], stair[3]))
            if atrium is not None:
                holes.append(atrium)
            B.slab(0, 0, L, W, z, holes)
        # exterior walls (with window bays)
        win_gaps_s, win_gaps_n = [], []
        glass_ext = None
        if kind == "glass" and fl == 1:          # glass exterior wall: north side of the lobby, a wide pane
            glass_ext = (0.5, lob - 0.3)
        edge_open = []
        if (kind == "edge" and fl == 2) or (kind == "multi" and fl == 2):
            # open window bays / missing wall at floor level: 1.5-3 m wide, no sill (balcony doors, collapsed wall)
            for _ in range(2 if kind == "edge" else 1):
                g0 = float(rng.uniform(lob + 1, L - 4))
                edge_open.append((g0, g0 + float(rng.uniform(1.5, 3.0)), 0.0, 2.2))
            if kind == "edge":
                win_gaps_n = [edge_open[0]]
                win_gaps_s = [edge_open[1]]
            else:
                win_gaps_n = edge_open
        B.wall_x(0, L, W, z, gaps=win_gaps_n)
        B.wall_x(0, L, 0, z, gaps=win_gaps_s)
        west_gaps = []
        if glass_ext is not None:
            west_gaps = [(yc0 - 1.0, yc1 + 1.0, 0.0, 2.6)]
        if kind == "edge" and fl == 2:           # the west end of floor 2 is a missing wall (collapsed facade)
            west_gaps = [(2.0, W - 2.0, 0.0, 2.6)]
        B.wall_y(0, W, 0, z, gaps=west_gaps)
        if glass_ext is not None:                # closed glass facade in the west wall opening (lobby -> outside)
            B.wall_y(yc0 - 1.0, yc1 + 1.0, 0.0, z, mat=GLASS, h=2.6)
            glass_log.append(("facade", 0.0, (yc0 + yc1) / 2, True))
        B.wall_y(0, W, L, z)
        # rooms east of the lobby
        rooms = _rooms_floor(B, rng, z, lob, L if stair is None else stair[0] - 2.0, yc0, yc1, 0.0, W,
                             glass_p=0.35 if kind == "glass" or (kind == "multi" and fl == 2) else 0.0,
                             crawl=(fl == 1 or kind == "edge"), glass_log=glass_log)
        if stair is not None:       # east hall with the stair: room rows end with a wall at x1, corridor open
            x1 = stair[0] - 2.0
            B.wall_y(0.0, yc0, x1, z)
            B.wall_y(yc1, W, x1, z)
            if fl == 2:             # railing around the stairwell (1 m), open at the stair top
                hx0 = stair[0] - 0.3
                B.add(hx0 - 0.05, stair[1] - 0.05, z, stair[2], stair[1], z + 1.0)
                B.add(hx0 - 0.05, stair[3], z, stair[2], stair[3] + 0.05, z + 1.0)
                B.add(hx0 - 0.05, stair[1], z, hx0, stair[3], z + 1.0)
        if kind == "glass":         # closed glass doors across the corridor 2/3 along (the corridor continues behind)
            gx = float(rng.uniform(lob + 8, L - 6))
            B.wall_y(yc0, yc1, gx, z, mat=GLASS, h=2.2)
            glass_log.append(("door", gx, (yc0 + yc1) / 2, True))
        if kind == "multi" and fl == 1:          # ramp up to a stage (0.4-0.6 m) in the lobby
            rz = float(rng.uniform(0.4, 0.6))
            slope = float(rng.uniform(12, 20))
            run = B.ramp(0.8, 1.0, 1.2, 0.0, rz, slope, axis="y")
            B.add(0.3, 1.0 + run, 0.0, lob - 0.3, 1.0 + run + 2.5, rz)    # stage
        _signs(B, rng, 2, z, lob, L, yc0, yc1)
        floors[fl] = z
        if fl == 1:
            rooms1 = rooms
        else:
            rooms2 = rooms
    boxes = np.array(B.box, float)
    mat = np.array(B.mat, int)
    alb = np.array(B.alb, float)
    # start: in the lobby on the start floor, facing east
    sz = floors[start_floor]
    start = (lob / 2, (yc0 + yc1) / 2, sz, 0.0)
    w = World(boxes, mat, alb, start, start_floor, [], [], [], kind=kind, bounds=(0.0, 0.0, L, W), floors=floors)
    w.glass_log = glass_log
    # GT walkable cells per floor (0.2 m): support at the floor height and enough body room (crouch)
    for fl, z in floors.items():
        if kind == "edge" and fl == 1:
            continue
        xs = np.arange(0.1, L, 0.2)
        ys = np.arange(0.1, W, 0.2)
        cells = []
        for x in xs:
            for y in ys:
                s = w.support(x, y, z + 0.05, up=0.0)
                if s is None or abs(s - z) > 0.65:
                    continue
                gap, _ = w.body_clear(x, y, s, r=0.1)
                if gap >= GAP_CROUCH:
                    cells.append((x, y))
        w.walk_cells[fl] = np.array(cells)
    # victims: on walkable cells of the floors in play, > 6 m from the start, apart
    play = [f for f in floors if not (kind == "edge" and f == 1)]
    from .reach import findable, reachable
    P = reachable(w)                # nobody is put where no walk can show them (behind closed glass, sealed rooms)
    vs, vf = [], []
    tries = 0
    while len(vs) < n_victims and tries < 5000:
        tries += 1
        fl = play[len(vs) % len(play)] if kind == "multi" else play[0]
        cells = w.walk_cells[fl]
        x, y = cells[int(rng.integers(len(cells)))]
        if math.hypot(x - start[0], y - start[1]) < 6.0 or any(math.hypot(x - a, y - b) < 2.0 for a, b, _ in vs):
            continue
        if not (lob < x < L):       # victims in the rooms / corridor part
            continue
        gap, _ = w.body_clear(x, y, floors[fl], r=0.3)
        if gap < GAP_STAND or not findable(w, [(x, y, floors[fl])], P)[0]:
            continue
        vs.append((float(x), float(y), floors[fl]))
        vf.append(fl)
    w.victims, w.victim_floor = vs, vf
    # clues from a reporter at the start (robot frame = start heading): spoken quality (45 deg, 5 m)
    clues = []
    order = rng.permutation(len(vs))
    n_clues = max(1, len(vs) // 2) if kind != "multi" else len(vs) - 1
    for k in order[:n_clues]:
        x, y, z = vs[int(k)]
        dx, dy = x - start[0], y - start[1]
        bearing = math.degrees(start[3] - math.atan2(dy, dx)) % 360
        dist = math.hypot(dx, dy) * rng.uniform(0.85, 1.15)
        c = {"utterance": "clue", "anchor": "reporter", "certainty": "high", "count": 1, "victim": int(k),
             "direction_deg": int(round(bearing / 45) * 45) % 360, "distance_m": float(max(5, round(dist / 5) * 5)),
             "floor": None, "floor_rel": None, "semantic": [], "anchor_pose": (start[0], start[1], start[3])}
        if vf[int(k)] != start_floor:
            if rng.random() < 0.5:
                c["floor"] = vf[int(k)]
            else:
                c["floor_rel"] = int(np.sign(vf[int(k)] - start_floor))
        clues.append(c)
    w.clues = clues
    return w
