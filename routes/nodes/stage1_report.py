"""Stage 1 report: tables and plot of oracle error vs state size from out/stage1_<tag>.json.

Writes out/stage1_<tag>.md (mean tables per mode, per-session top-5% table, thresholds, checks) and
out/stage1_<tag>.png (error vs number of state variables).
Usage: .venv/bin/python -I stage1_report.py --tag main
"""
import argparse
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

# reference rows (deform360/PLAN.md sections 7 and 7b, mean over 5 folds, cm): all, top 5%, other 95%
REF = {"onearm": {"static": (1.86, 3.54, 1.77), "grasp-falloff (B2)": (1.38, 1.66, 1.37)},
       "twoarm": {"static": (2.36, 4.07, 2.27), "grasp-falloff (B2)": (1.90, 2.40, 1.87)}}
NOISE_CM = 0.05
VAR_LABEL = {"trans": "translation per node (3K)", "rot": "rotation + translation per node (6K)"}


def load(tag):
    d = json.loads((HERE / "out" / f"stage1_{tag}.json").read_text())
    return d["rows"]


def table(rows, mode, keys=("m1", "m7_top", "m7_rest", "m4")):
    eps = C.MODES[mode] if mode != "all" else C.MODES["onearm"] + C.MODES["twoarm"]
    out = {}
    for r in rows:
        if r["session"] in eps:
            out.setdefault((r["variant"], r["K"]), []).append([r[k] for k in keys])
    return {k: (np.mean(v, 0), np.std(v, 0, ddof=1) if len(v) > 1 else np.zeros(len(keys)), len(v)) for k, v in out.items()}


def first_below(Ks, vals, thr):
    for K, v in zip(Ks, vals):
        if v < thr:
            return K
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    rows = load(a.tag)
    Ks = sorted({r["K"] for r in rows})
    variants = [v for v in ("trans", "rot") if any(r["variant"] == v for r in rows)]
    md = [f"# Stage 1: oracle error vs number of control nodes ({a.tag})", "",
          "Ceilings, not predictors: every frame's node state is fitted to the true points of the same session.",
          "Window-mean errors in cm (window starts 15 frames before the fingertips are near). Mean ± sample std over",
          "the 5 sessions of each mode. Settings: " + ", ".join(sorted({f"knn {r['knn']}, sigma {r['sigma_scale']} x cover" for r in rows if r['K'] > 8})), ""]
    for mode in ("onearm", "twoarm"):
        t = table(rows, mode)
        md += [f"## {mode}", "", "| variant | K | numbers | M1 all | M7 top 5% | other 95% | M4 end |", "|---|---|---|---|---|---|---|"]
        for v in variants:
            for K in Ks:
                if (v, K) in t:
                    mu, sd, n = t[(v, K)]
                    md.append(f"| {v} | {K} | {K * (3 if v == 'trans' else 6)} | " + " | ".join(f"{x:.3f} ± {y:.3f}" for x, y in zip(mu, sd)) + " |")
        for name, ref in REF[mode].items():
            md.append(f"| {name} (predictor, for scale) | | | {ref[0]:.2f} | {ref[1]:.2f} | {ref[2]:.2f} | |")
        md.append("")
    # thresholds on the grasped limb (M7 top 5%)
    md += ["## When does the grasped-limb error (M7 top 5%) fall below 5 / 3 / 2 mm?", "",
           "Smallest K whose mean over the mode's 5 sessions (and, in brackets, whose worst session) is below the threshold.", "",
           "| variant | mode | < 5 mm | < 3 mm | < 2 mm | top 5% at K = 256 | gain from K = 128 to 256 |", "|---|---|---|---|---|---|---|"]
    for v in variants:
        for mode in ("onearm", "twoarm", "all"):
            eps = C.MODES[mode] if mode != "all" else list(range(10))
            per = {K: [r["m7_top"] for r in rows if r["variant"] == v and r["K"] == K and r["session"] in eps] for K in Ks}
            mean = [np.mean(per[K]) for K in Ks]
            worst = [np.max(per[K]) for K in Ks]
            cells = []
            for thr in (0.5, 0.3, 0.2):
                km, kw = first_below(Ks, mean, thr), first_below(Ks, worst, thr)
                cells.append(f"{km if km else '> 256'} ({kw if kw else '> 256'})")
            i128, i256 = Ks.index(128) if 128 in Ks else None, Ks.index(256) if 256 in Ks else None
            gain = f"{mean[i128] - mean[i256]:.3f} cm" if i128 is not None and i256 is not None else "—"
            md.append(f"| {v} | {mode} | " + " | ".join(cells) + f" | {mean[-1]:.3f} cm | {gain} |")
    md.append("")
    # per-session table of top 5%
    md += ["## Per session: M7 top 5% (cm)", "", "| variant | K | " + " | ".join(f"s{e}" for e in range(10)) + " |", "|---|---|" + "---|" * 10]
    for v in variants:
        for K in Ks:
            vals = {r["session"]: r["m7_top"] for r in rows if r["variant"] == v and r["K"] == K}
            md.append(f"| {v} | {K} | " + " | ".join(f"{vals[e]:.2f}" if e in vals else "—" for e in range(10)) + " |")
    md.append("")
    # checks: monotone in K, rot <= trans
    viol, viol_rt = [], []
    for v in variants:
        for e in range(10):
            seq = [next((r for r in rows if r["variant"] == v and r["K"] == K and r["session"] == e), None) for K in Ks]
            for K1, K2, r1, r2 in zip(Ks, Ks[1:], seq, seq[1:]):
                if r1 and r2:
                    for key in ("m1", "m7_top", "m7_rest"):
                        if r2[key] > r1[key] + 1e-9:
                            viol.append(f"{v} s{e} {key}: K={K1} {r1[key]:.4f} -> K={K2} {r2[key]:.4f}")
    for e in range(10):
        for K in Ks:
            rt = [next((r for r in rows if r["variant"] == v and r["K"] == K and r["session"] == e), None) for v in ("trans", "rot")]
            if all(rt) and rt[1]["m1"] > rt[0]["m1"] + 1e-9:
                viol_rt.append(f"s{e} K={K}: rot {rt[1]['m1']:.4f} > trans {rt[0]['m1']:.4f}")
    md += ["## Checks", "", f"- Error non-increasing in K (M1, top 5%, other 95%; every session and variant): "
           + ("holds in all cases" if not viol else f"{len(viol)} violations: " + "; ".join(viol)),
           "- Rotation + translation never worse than translation-only at the same K (M1): "
           + ("holds in all cases" if not viol_rt else f"{len(viol_rt)} violations: " + "; ".join(viol_rt)), ""]
    (HERE / "out" / f"stage1_{a.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    colors = {"trans": "#1f77b4", "rot": "#d62728"}
    for ax, mode in zip(axes, ("onearm", "twoarm")):
        eps = C.MODES[mode]
        for v in variants:
            n = [K * (3 if v == "trans" else 6) for K in Ks]
            for key, ls, lab in (("m7_top", "-", "grasped limb (most-moved 5%)"), ("m7_rest", "--", "rest of the body (other 95%)")):
                per = np.array([[next(r[key] for r in rows if r["variant"] == v and r["K"] == K and r["session"] == e) for K in Ks] for e in eps])
                for p in per:
                    ax.plot(n, p * 10, ls, color=colors[v], alpha=0.15, lw=0.8)
                ax.plot(n, per.mean(0) * 10, ls, color=colors[v], lw=2.2, marker="o", ms=4, label=f"{VAR_LABEL[v]}: {lab}")
        for thr in (5, 3, 2):
            ax.axhline(thr, color="grey", lw=0.6, ls=":")
            ax.text(3.2, thr * 1.03, f"{thr} mm", color="grey", fontsize=8)
        ax.axhline(NOISE_CM * 10, color="k", lw=0.8, ls="-.")
        ax.text(3.2, NOISE_CM * 10 * 1.05, "tracking noise ≈ 0.5 mm", fontsize=8)
        ref = REF[mode]
        ax.scatter([6], [C_rigid_top(rows, eps)], marker="*", s=120, color="k", zorder=5, label="oracle rigid (K = 1, 6 numbers), top 5%")
        ax.axhline(ref["grasp-falloff (B2)"][1] * 10, color="#2ca02c", lw=1, ls="--")
        ax.text(800, ref["grasp-falloff (B2)"][1] * 10 * 1.04, "grasp-falloff predictor, top 5%", color="#2ca02c", fontsize=8, ha="right")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("number of state variables (3K or 6K)")
        ax.set_title(f"{'One-arm' if mode == 'onearm' else 'Two-arm'} sessions {eps[0]}–{eps[-1]} (thin: each session)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("window-mean point error, mm (oracle fit, a ceiling)")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Bear: how many numbers does the pose need? Error of the best K-node state vs state size", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "out" / f"stage1_{a.tag}.png", dpi=130)
    print("wrote", HERE / "out" / f"stage1_{a.tag}.png")


def C_rigid_top(rows, eps):
    return np.mean([r["m7_top"] for r in rows if r["variant"] == "rot" and r["K"] == 1 and r["session"] in eps]) * 10


if __name__ == "__main__":
    main()
