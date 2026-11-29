"""Tour clue-gain sweep (H tour no-spin, G tour): paired buildings, gain = t_clued(no clues) - t_clued(variant), bootstrap 95 % CI.
    python3 sim/scripts/sweep_tour_clue_gain.py <repo root> <n buildings> <procs> <out.json>   (11-29: 100 buildings on the 5090, 32 cores, ~30 min)
import os, sys, json, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(sys.argv[1], "sim", "scripts"))
sys.path.insert(0, os.path.join(sys.argv[1], "sim"))
import compare_explore_policies as C
N = int(sys.argv[2])
VAR = {
 "base b.75 a1 near25":   dict(),
 "b0.5":                  dict(beta=0.5),
 "b0.9":                  dict(beta=0.9),
 "b1.0":                  dict(beta=1.0),
 "a0.3":                  dict(a=0.3),
 "a0.1":                  dict(a=0.1),
 "near60":                dict(max_cl=60),
 "mass25":                dict(keep="mass"),
 "mass25 a0.3":           dict(keep="mass", a=0.3),
 "mass25 b0.9 a0.3":      dict(keep="mass", a=0.3, beta=0.9),
}
POL = ["H tour-1m nospin", "G tour-1m"]
def run(j):
    pol, v, cond, seed = j
    _, _, r = C.job((seed, pol, cond, VAR[v]))
    return (pol, v, cond, seed), r
if __name__ == "__main__":
    jobs = [(p, "base b.75 a1 near25", c0, s) for p in POL for c0 in ("none", "none_w") for s in range(N)]
    jobs += [(p, v, c, s) for p in POL for v in VAR for c in ("spoken", "wrong") for s in range(N)]
    # a / max_cl change the no-clue run too
    jobs += [(p, v, "none", s) for p in POL for v in VAR if VAR[v].get("max_cl") or VAR[v].get("keep") for s in range(N)]
    with Pool(int(sys.argv[3])) as pool:
        R = dict(pool.map(run, jobs, chunksize=1))
    json.dump({"|".join(map(str, k)): v for k, v in R.items()}, open(sys.argv[4], "w"))
    rng = np.random.default_rng(0)
    def ci(x):
        bs = [np.mean(rng.choice(x, len(x))) for _ in range(2000)]
        return np.mean(x), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    print("N=%d buildings; gain = t_clued(no clues, base) - t_clued(variant) [s], + = clues help" % N)
    for p in POL:
        base = np.array([R[(p, "base b.75 a1 near25", "none", s)]["t_clued"] for s in range(N)])
        print("\n%s  no clues base t_clued %.0f  t_all %.0f" % (p, base.mean(), np.mean([R[(p, "base b.75 a1 near25", "none", s)]["t_all"] for s in range(N)])))
        print("%-22s %8s %8s %18s %8s %18s %8s" % ("variant", "none", "spoken", "gain [CI]", "wrong", "gain [CI]", "t_all sp"))
        for v in VAR:
            nk = (p, v, "none", 0) in R and v or "base b.75 a1 near25"
            nn = np.array([R[(p, nk, "none", s)]["t_clued"] for s in range(N)])
            row = "%-22s %8.0f" % (v, nn.mean())
            for c, c0 in (("spoken", "none"), ("wrong", "none_w")):
                b0 = np.array([R[(p, "base b.75 a1 near25", c0, s)]["t_clued"] for s in range(N)])
                x = np.array([R[(p, v, c, s)]["t_clued"] for s in range(N)])
                m, lo, hi = ci(b0 - x)
                row += " %8.0f %+6.0f [%+4.0f,%+4.0f]" % (x.mean(), m, lo, hi)
            row += " %8.0f" % np.mean([R[(p, v, "spoken", s)]["t_all"] for s in range(N)])
            print(row)
