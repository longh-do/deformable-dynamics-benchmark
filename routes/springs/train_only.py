"""Training-only fit of a variant on given sessions (no test session is touched): prints and saves
the final training loss, for design comparisons that must not use test sessions.

Usage: .venv/bin/python -I train_only.py --variant v2 --train 0 1 2 3 [--maxiter 60 --seed 1]
Writes out/train_only/<variant>_train<sessions>_seed<s>.json
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as M  # noqa: E402
import run  # noqa: E402
import d360  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--train", type=int, nargs="+", required=True)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    cfg = M.Config(**run.VARIANTS[a.variant][0])
    m = M.SpringModel(cfg)
    m.fit([d360.load_session("163-bear", e) for e in a.train], popsize=a.popsize, maxiter=a.maxiter, seed=a.seed,
          log=lambda s: print(s, flush=True))
    out = HERE / "out" / "train_only" / f"{a.variant}_train{''.join(map(str, a.train))}_seed{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(variant=a.variant, train=a.train, params=m.params, fit_info=m.fit_info,
                                   config=asdict(cfg)), indent=1, default=str))
    print(f"{a.variant} train {a.train}: loss {m.fit_info['loss_cm']:.3f} cm, per session "
          f"{[round(x, 3) for x in m.fit_info['per_session_loss_cm']]}")
