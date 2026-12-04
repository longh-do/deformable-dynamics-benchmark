"""Summary figure from scores_shared/: per-session position skill (springs headline mean of seeds,
grasp-falloff, in-sample ceiling, oracle rigid) and mean skills per column.

Usage: .venv/bin/python -I plot_results.py   -> out/results_skill.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report  # noqa: E402

ROWS = [("baseline: grasp_falloff", "grasp-falloff", "#9aa5b1"),
        ("full (mean of 3 seeds)", "springs, headline (mean of 3 seeds)", "#0b6e65"),
        ("full.ens8 (mean of 3 seeds)", "springs, post-hoc 8-layout ensemble (mean of 3 seeds)", "#3a9c8f"),
        ("full.insample", "springs fitted on the test session (ceiling)", "#7cc6b6"),
        ("baseline: oracle_rigid", "best rigid pose (ceiling)", "#d9b26f")]
COLS = [("position", "pos_skill"), ("motion", "motion_skill"), ("peak frame", "peak_skill"), ("end state", "end_skill"),
        ("grasped region", "grasp_skill"), ("Chamfer", "chamfer_skill")]


def main():
    rows = report.load()
    rows_avail = []
    for k, lab, c in ROWS:
        if k == "full (mean of 3 seeds)" and k not in rows and "full" in rows:
            rows_avail.append(("full", "springs, headline (seed 1 only)", c))
        elif k in rows:
            rows_avail.append((k, lab, c))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw=dict(height_ratios=[1.2, 1]))
    eps = report.ALL
    w = 0.8 / len(rows_avail)
    for i, (key, lab, c) in enumerate(rows_avail):
        g = rows[key]
        v = [g[e]["skills"]["pos_skill"] * 100 if e in g else np.nan for e in eps]
        a1.bar(np.arange(len(eps)) + (i - (len(rows_avail) - 1) / 2) * w, v, w, label=lab, color=c)
    a1.axhline(0, color="k", lw=0.8)
    a1.set_xticks(range(len(eps)), [f"s{e}" + (" (1 arm)" if e < 5 else " (2 arms)") for e in eps], fontsize=8)
    a1.set_ylabel("position skill (%)\n0 = a bear that never moves")
    a1.set_title("163-bear, each session held out (fit on the other sessions of its mode)")
    a1.legend(fontsize=8, ncol=2, loc="upper left")
    for i, (key, lab, c) in enumerate(rows_avail):
        g = rows[key]
        v = [np.nanmean([g[e]["skills"].get(k) if e in g and g[e]["skills"].get(k) is not None else np.nan for e in eps]) * 100
             for _, k in COLS]
        a2.bar(np.arange(len(COLS)) + (i - (len(rows_avail) - 1) / 2) * w, v, w, color=c, label=lab)
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xticks(range(len(COLS)), [c for c, _ in COLS])
    a2.set_ylabel("mean skill over 10 sessions (%)")
    fig.tight_layout()
    out = HERE / "out" / "results_skill.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
