"""Ceiling for the model class: the spring model fitted on the test session itself (reads the truth,
like oracle rigid; NOT a predictor). It separates what the structure cannot express from what the
fitted numbers fail to transfer between sessions.

Usage: .venv/bin/python -I insample.py [--variant full] [--sessions 0 1 ...] [--workers 6]
Writes pred_ceiling/<variant>.insample/<mode>_test<k>.npz (outside pred/ on purpose, so route
scanners never take it for a prediction) and fits/<variant>.insample/<mode>_test<k>.json.
Score with: rescore.py --ceiling
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as M  # noqa: E402
import run  # noqa: E402
import d360  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--sessions", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--maxiter", type=int, default=40)
    a = ap.parse_args()
    name = f"{a.variant}.insample"
    for k in a.sessions:
        mode = "onearm" if k < 5 else "twoarm"
        s = d360.load_session("163-bear", k)
        cfg = M.Config(**run.VARIANTS[a.variant][0])
        m = M.SpringModel(cfg)
        t0 = time.perf_counter()
        m.fit([s], popsize=16, maxiter=a.maxiter, workers=a.workers, seed=1)
        fit_s = time.perf_counter() - t0
        start, grip = d360.model_inputs(s)
        pred = m.rollout(start, grip)
        meta = dict(route="springs", variant=name, mode=mode, test_session=k, train_sessions=[k], extra_data="none",
                    hardware=run.hardware(), fit_seconds=fit_s, rollout_seconds=None,
                    notes="CEILING, reads the truth: fitted on the test session itself; not a predictor")
        for sub in ("pred_ceiling", "fits"):
            (HERE / sub / name).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(HERE / "pred_ceiling" / name / f"{mode}_test{k}.npz", points=pred.astype(np.float32),
                            identity=np.array(True), meta=np.array(json.dumps(meta)))
        (HERE / "fits" / name / f"{mode}_test{k}.json").write_text(json.dumps(
            dict(params=m.params, config=asdict(cfg), fit_info=m.fit_info, meta=meta), indent=1, default=str))
        print(f"{name} s{k}: loss {m.fit_info['loss_cm']:.3f} cm, fit {fit_s:.0f} s", flush=True)
