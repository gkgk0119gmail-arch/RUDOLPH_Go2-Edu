"""Tables of the v8 evaluation (results/hipan_low/v8, results/hipan_low/stairs).   python3 scripts/summarize_v8.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results/hipan_low"
NAMES = ["v7c", "v8c", "v8p", "v8dc", "v8dp"]


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else float("nan")


print("== gait (contact clean / rl_weak): falls %, by height; track; rear load share; slip; height err cm")
for rough in ("", "_rough"):
    for c in ("clean", "rl_weak"):
        for n in NAMES:
            d = load(R / f"v8/gait_{n}{rough}_{c}.json")
            if not d:
                continue
            r = d["rows"]
            by = " ".join(f"h{h}:{100 * mean([x['fell'] for x in r if x['height_cmd'] == h]):.1f}" for h in (0.12, 0.2, 0.28, 0.36))
            st = [x for x in r if x["cmd"] == "stand" and x["height_cmd"] >= 0.2]
            print(f"{'rough' if rough else 'flat':5s} {c:7s} {n}: all {100 * mean([x['fell'] for x in r]):.1f} {by} | track "
                  + " ".join(f"{k}:{mean([x['track'] for x in r if x['cmd'] == k]):.2f}" for k in ("forward", "side", "turn", "turn_r"))
                  + f" | stand load {[round(mean([x['load'][i] for x in st]), 2) for i in range(4)]} slip {mean([x['slip'] for x in r]):.3f}"
                  f" herr {100 * mean([x['height_err'] for x in r]):.1f} planted0.36turn {[max(x['planted_long'][:2]) for x in r if x['height_cmd'] == 0.36 and 'turn' in x['cmd']]}")
            if rough:
                print("      by terrain, h 0.12:", d["by_terrain"]["0.12"])
for t in ("push", "reversal"):
    for n in NAMES:
        d = load(R / f"v8/{t}_{n}.json")
        if d:
            f = [x for x in d["rows"]]
            k = [k for k in f[0] if "fell" in k][-1]  # after the push / switch
            print(f"== {t} {n}: cells {len(f)} mean {k} {100 * mean([x[k] for x in f]):.1f} % max {100 * max(x[k] for x in f):.1f} %")
print("== stairs [finished, fell]")
sets = [("diag_v8b_teacher_d20", "v8d_teacher_d20", "v7c", "v8c", "v8dc", "v8p", "v8dp"), ("v8b_teacher_vx08_h034", "v7c_vx08_h034", "v8c_vx08_h034", "v8p_vx08_h034", "v8dc_vx08_h034", "v8dp_vx08_h034")]
for ss in sets:
    D = {s: load(R / f"stairs/{s}.json") for s in ss}
    D = {s: d for s, d in D.items() if d}
    if not D:
        continue
    print("case".ljust(24) + " ".join(s.rjust(22) for s in D))
    for c in next(iter(D.values()))["summary"]:
        print(c.ljust(24) + " ".join(f"{100 * d['summary'][c][0]:.0f} / {100 * d['summary'][c][1]:.0f}".rjust(22) for d in D.values()))
