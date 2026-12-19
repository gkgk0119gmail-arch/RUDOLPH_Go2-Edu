"""v8dp (blind history + height map) -> npz for deploy/export_cpp_weights.py, without Isaac: joint order, gains and the replayed
observations come from the npz of a blind student exported by export_hipan_low.py (same robot, same 62 observations).

    python sim/scripts/export_map_student.py <blind.npz> sim/weights/go2_hipan_low_student_v8dp.pt deploy/weights/hipan_low_student_v8dp.npz
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "deploy")]
import importlib.util
sp = importlib.util.spec_from_file_location("hs", ROOT / "sim/go2_lab/hipan_student.py")
hs = importlib.util.module_from_spec(sp); sp.loader.exec_module(hs)
from local_height import GRID

blind, pt, out = sys.argv[1:4]
b = np.load(blind)
meta = json.loads(str(b["meta"]))
ck = torch.load(pt, map_location="cpu", weights_only=True)
assert ck["local_map"] and ck["obs_dim"] == meta["obs_dim"] and ck["est"] == meta["est_dim"]
net = hs.HipanMapStudent(d=ck["obs_dim"]).eval()
net.load_state_dict(ck["student"])
obs = b["test_obs"]
rng, maps, acts, ests = np.random.default_rng(0), [], [], []
hist = hs.History(1, "cpu", d=ck["obs_dim"])
for t in range(len(obs)):                                    # no map, flat, then a moving 0.14 m stair with holes
    if t < 50:
        m = np.zeros(288)
    else:
        h = -0.3 + (0.0 if t < 120 else 0.14) * np.floor((GRID[:, 0] + 0.006 * t) / 0.3) % 1.0
        ok = rng.random(144) > 0.1
        m = np.r_[np.clip(h, -1, 1) * ok, ok]
    with torch.no_grad():
        a, e = net(hist.push(torch.tensor(obs[t:t + 1])), torch.tensor(m[None], dtype=torch.float32))
    maps.append(m); acts.append(a[0].numpy()); ests.append(e[0].numpy())
meta.update(source=pt, map_dim=288, map_layout="deploy/local_height.py: 144 heights (ground z - base z) + 144 validity flags")
W = {k.replace(".", "_"): v.float().numpy() for k, v in net.state_dict().items()}
np.savez(out, meta=json.dumps(meta), test_obs=obs.astype(np.float32), test_map=np.array(maps, np.float32),
         test_act=np.array(acts, np.float32), test_est=np.array(ests, np.float32), **W)
print("wrote", out, {k: v.shape for k, v in W.items()})
