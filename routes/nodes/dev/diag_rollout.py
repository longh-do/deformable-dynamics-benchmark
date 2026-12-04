"""Diagnose a dev model: open-loop rollout from frame 0 on its TRAINING sessions (in-distribution) and on
the validation session; per-frame M1 at a few times, final rigid displacement vs truth."""
import json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import common as C, s2_train as T2
run = sys.argv[1]  # e.g. dev/devA_c1/onearm_test3
net, A, meta = T2.load_saved(run + ".json")
for ep in meta["train_sessions"] + [meta["test_session"]]:
    s = C.load(ep)
    start, grip = C.d360.model_inputs(s)
    pred, st = T2.rollout(net, start, grip, A, "cpu")
    err = np.linalg.norm(pred - s.points, axis=-1).mean(1) * 1000
    static = np.linalg.norm(s.points - s.points[0], axis=-1).mean(1) * 1000
    w0 = C.window_start(s)
    T = len(err)
    qs = [w0, (w0 + T) // 3, (w0 + 2 * T) // 3, T - 1]
    cen_p, cen_t = pred.mean(1), s.points.mean(1)
    print(f"{'train' if ep != meta['test_session'] else 'VAL  '} s{ep}: window M1 {err[w0:].mean():.1f} mm (static {static[w0:].mean():.1f}); "
          f"M1 at frames {qs}: {[round(float(err[q]), 1) for q in qs]}; centroid error at end {np.linalg.norm(cen_p[-1] - cen_t[-1]) * 1000:.1f} mm; "
          f"max node displacement predicted {np.abs(st['U']).max() * 1000:.0f} mm")
