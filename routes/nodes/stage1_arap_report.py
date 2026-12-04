"""Task 1.4 report: accuracy cost of the as-rigid-as-possible (ARAP) term, and the weight-setting
sensitivity, from out/stage1_arap<lam>.json and out/stage1_sens_knn<k>_s<s>.json.
Usage: .venv/bin/python -I stage1_arap_report.py   -> out/stage1_arap.md, out/stage1_arap.png, out/stage1_sens.md"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

LAMS = ["0", "0.01", "0.1", "1", "10", "100"]


def rows_of(tag):
    p = HERE / "out" / f"stage1_{tag}.json"
    return json.loads(p.read_text())["rows"] if p.exists() else None


def mean(rows, mode, K, key, variant=None):
    v = [r[key] for r in rows if r["session"] in C.MODES[mode] and r["K"] == K and (variant is None or r["variant"] == variant)]
    return float(np.mean(v)) if v else float("nan")


def arap():
    md = ["# Stage 1, task 1.4: as-rigid-as-possible (ARAP) regularised fit", "",
          "Rotation + translation per node, every 2nd frame fitted (others interpolated), all 10 sessions. The fit",
          "minimises point error + arap x (mean squared edge residual / mean squared point residual scale): each node",
          "predicts its graph neighbours' positions with its own rotation; the edge residual is what that misses.",
          "Errors are window means in mm, mean over the 5 sessions of each mode. 'ARAP residual' = mean edge residual",
          "as a fraction of edge length (0 = locally rigid); 'rotation spread' = mean angle between a node's rotation",
          "vector and the mean over nodes (degrees). Reference: the true motion's own node-scale non-rigidity",
          "(node frames from weighted Kabsch of the true points around each node, `checks/true_nonrigidity.py`):",
          "0.103 at K = 64 and 0.125 at K = 128 (mean over sessions; 0.06–0.24 per session).", ""]
    data = {lam: rows_of(f"arap{lam}") for lam in LAMS}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for K in (64, 128):
        md += [f"## K = {K}", "", "| arap | one-arm M1 | top 5% | other 95% | two-arm M1 | top 5% | other 95% | ARAP residual | rotation spread |",
               "|---|---|---|---|---|---|---|---|---|"]
        for lam in LAMS:
            rows = data[lam]
            if not rows:
                md.append(f"| {lam} | (not run) |")
                continue
            vals = [mean(rows, m, K, k) * 10 for m in ("onearm", "twoarm") for k in ("m1", "m7_top", "m7_rest")]
            ar = np.mean([r["arap_resid_rel"] for r in rows if r["K"] == K])
            rs = np.mean([r["rot_spread_deg"] for r in rows if r["K"] == K])
            md.append(f"| {lam} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {ar:.3f} | {rs:.1f}° |")
        md.append("")
        for ax, mode in zip(axes, ("onearm", "twoarm")):
            xs, ys, yt = [], [], []
            for lam in LAMS:
                rows = data[lam]
                if rows:
                    xs.append(np.mean([r["arap_resid_rel"] for r in rows if r["K"] == K and r["session"] in C.MODES[mode]]))
                    ys.append(mean(rows, mode, K, "m1") * 10)
                    yt.append(mean(rows, mode, K, "m7_top") * 10)
            ax.plot(xs, ys, "o-", label=f"K = {K}, all points")
            ax.plot(xs, yt, "s--", label=f"K = {K}, grasped limb (top 5%)")
            for x, y, lam in zip(xs, yt, [lam for lam in LAMS if data[lam]]):
                ax.annotate(f"arap {lam}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ref = HERE / "out" / "true_nonrigidity.json"
            if ref.exists():
                rv = json.loads(ref.read_text())[f"K{K}"]["mean"]
                ax.axvline(rv, color="C0" if K == 64 else "C1", ls=":", lw=1)
                ax.text(rv, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1, f" true motion, K={K}", fontsize=7, rotation=90, va="top")
            ax.set_xscale("symlog", linthresh=1e-3)
            ax.set_xlabel("ARAP residual (mean edge residual / edge length)")
            ax.set_title("one-arm" if mode == "onearm" else "two-arm")
            ax.grid(alpha=0.3)
    axes[0].set_ylabel("window-mean error, mm (oracle fit)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Accuracy cost of a locally rigid (as-rigid-as-possible) node state", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "out" / "stage1_arap.png", dpi=130)
    (HERE / "out" / "stage1_arap.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def sens():
    md = ["# Stage 1: sensitivity to the weight settings", "",
          "Every 3rd frame fitted (others interpolated), all 10 sessions. knn = nearest nodes per point, sigma = this x",
          "covering radius of the node set. Window-mean error in mm, mean over 10 sessions (all points / grasped limb).",
          "For each held-out session: the setting that is best on the other four sessions of its mode (by all-point M1).", ""]
    cfgs = [(4, "0.5"), (4, "1"), (4, "2"), (8, "0.25"), (8, "0.5"), (8, "1"), (8, "2")]  # knn 16 not run (stopped for time)
    data = {c: rows_of(f"sens_knn{c[0]}_s{c[1]}") for c in cfgs}
    for var in ("trans", "rot"):
        md += [f"## {var}", "", "| knn | sigma | " + " | ".join(f"K {K}: all / top 5%" for K in (16, 64, 128)) + " |", "|---|---|---|---|---|"]
        for c in cfgs:
            rows = data[c]
            if not rows:
                md.append(f"| {c[0]} | {c[1]} | (not run) |")
                continue
            cells = []
            for K in (16, 64, 128):
                a = np.mean([r["m1"] for r in rows if r["K"] == K and r["variant"] == var]) * 10
                t = np.mean([r["m7_top"] for r in rows if r["K"] == K and r["variant"] == var]) * 10
                cells.append(f"{a:.2f} / {t:.2f}")
            md.append(f"| {c[0]} | {c[1]} | " + " | ".join(cells) + " |")
        md.append("")
        # leave-one-session-out choice per K
        done = [c for c in cfgs if data[c]]
        for K in (16, 64, 128):
            picks = []
            for mode, eps in C.MODES.items():
                for k in eps:
                    tr = [e for e in eps if e != k]
                    score = {c: np.mean([r["m1"] for r in data[c] if r["K"] == K and r["variant"] == var and r["session"] in tr]) for c in done}
                    picks.append(min(score, key=score.get))
            md.append(f"- {var}, K = {K}: setting picked on training sessions per fold: "
                      + ", ".join(f"knn {c[0]} sigma {c[1]} ({picks.count(c)} folds)" for c in sorted(set(picks))))
        md.append("")
    (HERE / "out" / "stage1_sens.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sens()
    arap()
