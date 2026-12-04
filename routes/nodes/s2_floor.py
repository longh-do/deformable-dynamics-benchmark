"""Control C4 (../SCORING.md): representation floor of the stage-2 state. Every frame of every session
fitted with the state the predictor uses (rigid pose + K = 64 body-frame node displacements, sigma 0.5;
s2_data.oracle_state) and decoded back. Reads the truth: a ceiling, not a predictor.
Writes pred/floor_state/<mode>_test<k>.npz. Usage: .venv/bin/python -I s2_floor.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import s2_data as D  # noqa: E402

out = HERE / "pred" / "floor_state"
out.mkdir(parents=True, exist_ok=True)
for mode, eps in C.MODES.items():
    for k in eps:
        s = C.load(k)
        inp = D.inputs(s)
        R, t, U = D.oracle_state(inp.model, s.points)
        X = D.decode(inp.model, R, t, U)
        meta = dict(route="nodes", variant="floor_state", mode=mode, test_session=k, train_sessions=[], extra_data="none",
                    hardware="Apple M5 Pro CPU", fit_seconds=0.0, rollout_seconds=0.0,
                    notes="C4 representation floor: the stage-2 state fitted to the TRUE frames (reads the truth; ceiling, not a predictor)")
        np.savez_compressed(out / f"{mode}_test{k}.npz", points=X.astype(np.float32), identity=np.array(True), meta=np.array(json.dumps(meta)))
        print(mode, k, f"M1 {np.linalg.norm(X - s.points, axis=-1)[C.window_start(s):].mean() * 1000:.2f} mm", flush=True)
