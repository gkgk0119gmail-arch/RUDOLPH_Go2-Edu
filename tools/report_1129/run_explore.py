"""Data for the 11-29 report, item 3 (coverage exploration vs clue-guided search, 2D buildings).

    python3 tools/report_1129/run_explore.py [--seeds 30] [--jobs 12]
    -> docs/images/report_1129/data/explore_runs.json

Runs sim/scripts/compare_explore_policies.py policies on the same buildings (CPU only) and keeps what the printout
drops: per-run find times, which people the clues name, and the robot trajectory, so the figures can draw cumulative
find curves and paths. Policies: A rate-1m (old: re-plan every 1 m), B rate-5m (old score), G tour-1m (frontier tour).
Clue conditions: none / spoken (3 clues) / wrong (3 clues, each wrong with p 0.33). H (no spin) is left out on purpose.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "sim/scripts"))
import compare_explore_policies as CE  # noqa: E402
from clue.search2d import CELL, make_building  # noqa: E402

OUT = ROOT / "docs/images/report_1129/data"


def job(args):
    seed, name, cond = args
    b = make_building(seed, **(CE.CLUES[cond] or {}))
    p = dict(CE.POLICIES[name])
    mode, rm, kappa = p.pop("mode"), p.pop("replan_m"), p.pop("kappa", 1.0)
    beta = 0.0 if CE.CLUES[cond] is None else 0.75
    s = CE.Policy(b, mode, rm, beta=beta, seed=seed, kappa=kappa, early_exit=True, **p)
    traj = []
    orig = s.sense

    def sense(*a, **k):
        orig(*a, **k)
        traj.append((round(s.t, 1), int(s.pos[0]), int(s.pos[1])))
    s.sense = sense
    r = s.run()
    return dict(seed=seed, policy=name, cond=cond, t_clued=r["t_clued"], t_all=r["t_all"], path=r["path"],
                turn=r["n_turnback"], gpm=r["goals_per_min"], cov=r["coverage"],
                found=[None if f is None else float(f) for f in s.found],
                clued=[int(c["victim"]) for c in b.clues], wrong=[bool(c.get("wrong")) for c in b.clues],
                traj=traj)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    jobs = [(s, n, c) for s in range(a.seeds) for c in ("none", "spoken", "wrong") for n in ("B rate-5m", "G tour-1m")]
    jobs += [(s, "A rate-1m", "none") for s in range(a.seeds)]
    with Pool(a.jobs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explore_runs.json").write_text(json.dumps(dict(cell=CELL, runs=res)))
    for n in ("A rate-1m", "B rate-5m", "G tour-1m"):
        for c in ("none", "spoken", "wrong"):
            R = [r for r in res if r["policy"] == n and r["cond"] == c]
            if R:
                print("%-12s %-7s t_clued %5.0f  t_all %5.0f  path %5.0f m  turnback %5.1f" % (
                    n, c, np.mean([r["t_clued"] for r in R]), np.mean([r["t_all"] for r in R]),
                    np.mean([r["path"] for r in R]), np.mean([r["turn"] for r in R])))
