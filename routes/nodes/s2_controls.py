"""Controls C2 and C3 of ../SCORING.md for a trained variant (no retraining; saved fold models).

C2 wrong gripper: test session k's start state rolled out under the gripper trajectory of the next
session of the same mode (0->1 ... 4->0, 5->6 ... 9->5), cut or padded by holding its last pose
(the judge's prototype helpers `swap_partner` / `swapped_gripper`, imported read-only).
C3 idle gripper: the gripper held at its frame-0 pose for the whole session.

Writes pred/<variant>.swap/ and pred/<variant>.idle/ prediction files (same format), and prints the
C3 numbers: mean and 95th-percentile displacement from frame 0 at the last frame, mm.
Usage: .venv/bin/python -I s2_controls.py --variant v1 [--device mps]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import s2_train as T2  # noqa: E402

sys.path.insert(0, str(HERE.parent / "judge"))
import score as J  # noqa: E402


def load_fold(var_dir, mode, k, dev):
    return T2.load_saved(var_dir / f"{mode}_test{k}.json", dev)


def save(out_dir, mode, k, pred, meta, note):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = dict(meta, variant=out_dir.name, notes=note + " | " + meta["notes"])
    np.savez_compressed(out_dir / f"{mode}_test{k}.npz", points=pred.astype(np.float32), identity=np.array(True), meta=np.array(json.dumps(m)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    var_dir = HERE / "pred" / a.variant
    sessions = {}
    idle_rows = []
    for mode, eps in C.MODES.items():
        for k in eps:
            if not (var_dir / f"{mode}_test{k}.pt").exists():
                continue
            net, A, meta = load_fold(var_dir, mode, k, a.device)
            s = sessions.setdefault(k, C.load(k))
            start, grip = C.d360.model_inputs(s)
            other = sessions.setdefault(J.swap_partner(mode, k), C.load(J.swap_partner(mode, k)))
            wrong = J.swapped_gripper(s, other)
            pred, _ = T2.rollout(net, start, wrong, A, a.device)
            save(HERE / "pred" / f"{a.variant}.swap", mode, k, pred, meta, f"C2 wrong gripper: session {J.swap_partner(mode, k)}'s trajectory")
            T = len(grip.tips)
            idle = C.d360.GripperTrajectory(tips=np.repeat(grip.tips[:1], T, 0), rots=np.repeat(grip.rots[:1], T, 0),
                                            openings=np.repeat(grip.openings[:1], T, 0), fps=grip.fps)
            pred_i, _ = T2.rollout(net, start, idle, A, a.device)
            save(HERE / "pred" / f"{a.variant}.idle", mode, k, pred_i, meta, "C3 idle gripper: held at its frame-0 pose")
            d = np.linalg.norm(pred_i[-1] - pred_i[0], axis=-1) * 1000
            idle_rows.append(dict(session=k, mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95))))
            print(f"{mode} test {k}: C2 and C3 written; C3 last-frame displacement mean {d.mean():.2f} mm, p95 {np.percentile(d, 95):.2f} mm", flush=True)
    (HERE / "pred" / f"{a.variant}.idle" / "c3_summary.json").write_text(json.dumps(idle_rows, indent=1))


if __name__ == "__main__":
    main()
