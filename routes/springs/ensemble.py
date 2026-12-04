"""Layout ensemble (post-hoc variant, PLAN.md): a fitted variant's numbers per fold, predictions averaged
over L anchor layouts (the default layout + farthest-point sampling from L-1 random voxels). Nothing is
refitted; only what a model may see is used.

Usage: .venv/bin/python -I ensemble.py --base full [--layouts 8]
Writes pred/<base>.ens<L>/, pred/<base>.ens<L>.swap/, pred/<base>.ens<L>.idle/ (same file contract).
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as M  # noqa: E402
import run  # noqa: E402
import d360  # noqa: E402

FIELDS = ("K", "radius_factor", "min_degree", "skin_m", "skin_reg", "attach_min", "creep", "push", "release_rule", "thick")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="full")
    ap.add_argument("--layouts", type=int, default=8)
    a = ap.parse_args()
    name = f"{a.base}.ens{a.layouts}"
    for k in range(10):
        mode = "onearm" if k < 5 else "twoarm"
        f = HERE / "fits" / a.base / f"{mode}_test{k}.json"
        if not f.exists():
            continue
        fit = json.loads(f.read_text())
        base_cfg = M.Config(**{x: fit["config"][x] for x in FIELDS if x in fit["config"]})
        s = d360.load_session("163-bear", k)
        start, grip = d360.model_inputs(s)
        other = d360.load_session("163-bear", d360.swap_partner(k))
        grips = {"": grip, ".swap": d360.swapped_gripper(s, other), ".idle": d360.idle_gripper(s)}
        sums = {g: 0.0 for g in grips}
        t0 = time.perf_counter()
        for seed in [None] + list(range(a.layouts - 1)):
            cfg = replace(base_cfg, layout_seed=seed)
            for g, gr in grips.items():
                prep = M.prepare(start, gr, cfg)
                sums[g] = sums[g] + M.simulate(prep, fit["params"], cfg)[1]
        roll_s = time.perf_counter() - t0
        for g, tot in sums.items():
            pred = tot / a.layouts
            meta = dict(fit["meta"], variant=name + g, rollout_seconds=roll_s / 3,
                        notes=f"POST-HOC layout ensemble: mean over {a.layouts} anchor layouts of {a.base}'s fitted model"
                              + {"": "", ".swap": f"; C2 wrong gripper (session {other.ep})", ".idle": "; C3 idle gripper"}[g])
            d = HERE / "pred" / (name + g)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / f"{mode}_test{k}.npz", points=pred.astype(np.float32), identity=np.array(True),
                                meta=np.array(json.dumps(meta)))
        print(f"{name} {mode} test {k}: {roll_s:.0f} s for {a.layouts} layouts x 3 rollouts", flush=True)
