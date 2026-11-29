"""Exploration goal policies on the 2D search sim (clue/search2d.py buildings: lobby, corridor, rooms; no clues).

    python3 sim/scripts/compare_explore_policies.py [--seeds 12] [--jobs 8]

Question (2026-11-29 real corridor run looked like BFS: widening a little, back and forth): is it the weak path cost of
the rate score, the frequent re-planning, or the greedy single-goal choice itself?
Policies (all: LiDAR 10 m / camera 4 m 90 deg / 6 hidden people, coverage search A):
    A rate-1m     score E / (C + 10), re-plan every 1 m walked (like the robot: new goal about every second)
    B rate-5m     same score, re-plan every 5 m (the sim default)
    C k2-1m       E / (C + 10)^2, every 1 m (the heuristic put on the robot on 11-29)
    D nearest-1m  nearest frontier only, every 1 m
    E tour        frontier clusters (2 m) in one open tour minimising sum(area_k x arrival time_k) + a turn-back cost,
                  re-planned only on arrival / someone found / blocked (event driven, FUEL / 2503.17005 style)
Metrics: people found by 300 / 600 s, time to find all (limit = LIMIT_S), path length, coverage at the end,
turn-backs (> 135 deg between far goals) and goal changes per minute.
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

if not hasattr(np, "trapezoid"):          # numpy < 2 (desktop system python)
    np.trapezoid = np.trapz
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from clue import search2d as S2  # noqa: E402
from clue.search2d import CELL, LIMIT_S, OCC, Search, make_building  # noqa: E402


class Policy(Search):
    def __init__(self, b, mode, replan_m, spin=True, min_goal_s=0.0, max_cl=25, keep="near", **kw):
        super().__init__(b, **kw)
        self.max_cl, self.keep = max_cl, keep     # tour size; which clusters to keep: nearest / largest expected finds
        self.mode, self.replan_cells = mode, int(round(replan_m / CELL))
        self.spin, self.min_goal_s = spin, min_goal_s       # the real robot does not spin on arrival
        self.n_goals, self.tour, self.cur = 0, [], None

    # ---- goal choice
    def choose(self, d):
        if self.mode == "nearest":
            tg, owner, open_ = self.candidates(d)
            if not tg:
                return None
            return min(tg, key=lambda p: d[p])
        if self.mode in ("tour", "tour_1m"):
            return self.choose_tour(d)
        return super().choose(d)

    def choose_tour(self, d):
        if Search.choose(self, d) is None:          # fills last_scores = (targets, S, E, C) like the robot's LiveSearch
            return None
        tg, _S, G, _C = self.last_scores             # weight = expected finds E (clue mass + share of the open space)
        tg, G = list(tg), np.asarray(G, float)
        # clusters: candidates within 2 m and similar travel time merge (FUEL-style bounded clusters)
        order = np.argsort([d[p] for p in tg])
        cl = []
        for i in order:
            p = tg[i]
            for c in cl:
                q = tg[c["rep"]]
                if math.hypot(p[0] - q[0], p[1] - q[1]) * CELL <= 2.0:
                    c["area"] += G[i]
                    break
            else:
                cl.append(dict(rep=i, area=G[i]))
        cl = [c for c in cl if c["area"] > 0]
        far = [c for c in cl if d[tg[c["rep"]]] >= self.min_goal_s]
        cl = far or cl
        if self.keep == "mass" and len(cl) > self.max_cl:      # keep the clusters with the most expected finds
            cl = sorted(cl, key=lambda c: -c["area"])[:self.max_cl]
        cl = cl[:self.max_cl]
        if not cl:
            return None
        reps = [tg[c["rep"]] for c in cl]
        area = np.array([c["area"] for c in cl])
        n = len(reps)
        # travel times: robot -> rep (d), rep -> rep (one Dijkstra per rep, on the known map)
        T = np.zeros((n, n))
        saved = self.pos
        for i, p in enumerate(reps):
            self.pos = p
            di, _ = self.plan()
            T[i] = [di[q] for q in reps]
        self.pos = saved
        T[~np.isfinite(T)] = 1e4
        t0 = np.array([d[p] for p in reps])
        # turn-back cost on the first leg (FUEL: w_c * angle to the current heading)
        hv = np.array([-math.sin(self.head), math.cos(self.head)])          # (row, col) of the heading
        ang = np.array([math.acos(np.clip(np.dot(hv, np.subtract(p, self.pos)) /
                                          max(np.hypot(*np.subtract(p, self.pos)), 1e-6), -1, 1)) for p in reps])
        start = t0 + 6.0 * ang                                               # ~ 19 s extra for a U-turn at 0.5 m/s

        def cost(seq):          # sum over clusters of area x arrival time (expected finding time, uniform people)
            t, J = start[seq[0]], area[seq[0]] * start[seq[0]]
            for a, b in zip(seq[:-1], seq[1:]):
                t += T[a, b]
                J += area[b] * t
            return J

        # greedy by best ratio, then 2-opt / or-opt improvement
        left, seq = set(range(n)), []
        while left:
            last = seq[-1] if seq else None
            nxt = min(left, key=lambda k: (start[k] if last is None else T[last, k]) / max(area[k], 1e-9))
            seq.append(nxt)
            left.remove(nxt)
        best, improved = cost(seq), True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                    c = cost(cand)
                    if c < best - 1e-9:
                        seq, best, improved = cand, c, True
        return reps[seq[0]]

    # ---- execution: walk to the goal, re-plan every replan_cells (A-D) or only on events (E)
    def go(self, target, d, pred):
        H, W = self.known.shape
        k, cells = target[0] * W + target[1], []
        while k >= 0:
            cells.append((k // W, k % W))
            k = pred[k]
        cells = cells[::-1]
        limit = 10 ** 9 if self.mode in ("tour", "rate_event") else self.replan_cells   # event driven: no periodic re-plan
        for i in range(1, len(cells)):
            (y0, x0), (y1, x1) = cells[i - 1], cells[i]
            self.t += float(d[cells[i]] - d[cells[i - 1]])
            self.path += math.dist(cells[i], cells[i - 1]) * CELL
            self.head = math.atan2(-(y1 - y0), x1 - x0)
            self.pos = cells[i]
            if i % 2 == 0:
                n0 = sum(f is not None for f in self.found)
                self.sense()
                if self.known[cells[-1]] == OCC or sum(f is not None for f in self.found) > n0 or i >= limit:
                    return
        if self.spin:
            self.t += S2.SPIN_S
            self.sense(spin=True)
        else:
            self.sense()

    def run(self):
        last = None
        orig_choose = self.choose

        def counting(d):
            nonlocal last
            g = orig_choose(d)
            if g is not None and (last is None or math.hypot(g[0] - last[0], g[1] - last[1]) * CELL > 1.5):
                self.n_goals += 1
            last = g
            return g
        self.choose = counting
        r = super().run()
        r["goals_per_min"] = self.n_goals / max(min(self.t, LIMIT_S) / 60, 1e-9)
        return r


POLICIES = {
    "A rate-1m": dict(mode="rate", replan_m=1.0, kappa=1.0),
    "B rate-5m": dict(mode="rate", replan_m=5.0, kappa=1.0),
    "C k2-1m": dict(mode="rate", replan_m=1.0, kappa=2.0),
    "D nearest-1m": dict(mode="nearest", replan_m=1.0),
    "E tour": dict(mode="tour", replan_m=1.0),
    "F rate-event": dict(mode="rate_event", replan_m=1.0, kappa=1.0),
    "G tour-1m": dict(mode="tour_1m", replan_m=1.0),
    "H tour-1m nospin": dict(mode="tour_1m", replan_m=1.0, spin=False),
    "I tour-1m nospin min1.5m": dict(mode="tour_1m", replan_m=1.0, spin=False, min_goal_s=3.0),
}


CLUES = dict(none=None, spoken=dict(n_clues=3, quality="spoken"), wrong=dict(n_clues=3, quality="spoken", p_wrong=0.33))
CLUES["none_w"] = CLUES["wrong"]          # same buildings as "wrong", clues not used (paired baseline)
NO_CLUES = ("none", "none_w")


def job(args):
    seed, name, cond = args[:3]
    extra = dict(args[3]) if len(args) > 3 else {}
    b = make_building(seed, **(CLUES[cond] or {}))
    p = dict(POLICIES[name])
    p.update(extra)
    mode, rm, kappa = p.pop("mode"), p.pop("replan_m"), p.pop("kappa", 1.0)
    beta = p.pop("beta", 0.75)
    beta = 0.0 if cond in NO_CLUES else beta          # trust in the clues (the robot does not know which are wrong)
    s = Policy(b, mode, rm, beta=beta, seed=seed, kappa=kappa, early_exit=True, **p)
    r = s.run()
    curve_t = lambda T: sum(1 for x in s.found if x is not None and x <= T)  # noqa: E731
    return (name, cond), seed, dict(found300=curve_t(300), found600=curve_t(600), n=len(b.victims), t_all=r["t_all"],
                                    t_clued=r["t_clued"], path=r["path"], cov=r["coverage"], turn=r["n_turnback"],
                                    gpm=r["goals_per_min"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cond", nargs="+", default=["none"], choices=list(CLUES))
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    a = ap.parse_args()
    jobs = [(s_, n, c) for c in a.cond for s_ in range(a.seeds) for n in a.policies]
    with Pool(a.jobs) as pool:
        res = pool.map(job, jobs)
    print("LIMIT_S %d s, %d buildings, 6 people each (clue conditions: none / spoken 3 clues / 1 in 3 wrong)" % (LIMIT_S, a.seeds))
    print("%-26s %-7s %8s %8s %8s %8s %7s %8s %7s" % ("policy", "clues", "found300", "found600", "t_clued", "t_all", "path", "turnback", "goals/m"))
    for c in a.cond:
        for n in a.policies:
            R = [r for (k, _, r) in res if k == (n, c)]
            f = lambda k: np.mean([r[k] for r in R])  # noqa: E731
            print("%-26s %-7s %7.1f%% %7.1f%% %8.0f %8.0f %7.0f %8.1f %7.1f" % (
                n, c, 100 * f("found300") / 6, 100 * f("found600") / 6, f("t_clued"), f("t_all"), f("path"), f("turn"), f("gpm")))
