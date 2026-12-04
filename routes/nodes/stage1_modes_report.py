"""Report for the modes experiment (task 1.3): table and plot from out/stage1_modes_K<K>.json.
Usage: .venv/bin/python -I stage1_modes_report.py --K 64"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d = json.loads((HERE / "out" / f"stage1_modes_K{a.K}{a.tag}.json").read_text())
    rows = d["rows"]
    groups = {"onearm (modes from the other 4 one-arm sessions)": [r for r in rows if r["modes"].startswith("onearm train")],
              "twoarm (modes from the other 4 two-arm sessions)": [r for r in rows if r["modes"].startswith("twoarm train")],
              "twoarm tested with modes from all 5 one-arm sessions": [r for r in rows if r["modes"] == "onearm modes -> twoarm"],
              "onearm, modes from the test session itself (self)": [r for r in rows if r["modes"] == "self" and r["test"] in C.MODES["onearm"]],
              "twoarm, modes from the test session itself (self)": [r for r in rows if r["modes"] == "self" and r["test"] in C.MODES["twoarm"]]}
    ms = sorted({r["m"] for r in rows})
    md = [f"# Stage 1: linear modes of the node state (K = {a.K} translation nodes, {3 * a.K} numbers before reduction)", "",
          "Oracle fit of 6 rigid numbers + m mode coefficients per frame to the true points of the held-out session.",
          "Modes learned on the training sessions of the fold (no test-session data), except the 'self' rows, which",
          "learn them on the test session and show how compact that session's own motion is. Window means, cm; mean",
          "over the 5 test sessions. 'energy' = share of the test session's node-displacement energy (window) that the",
          "m modes span.", "",
          "Registration of every session's frame 0 to the template (session 0), Chamfer cm after rigid + non-rigid fit: "
          + ", ".join(f"s{e} {v['chamfer_cm']['nonrigid']:.2f}" for e, v in d["registration"].items()), ""]
    for name, rs in groups.items():
        md += [f"## {name}", "", "| m | numbers (6 + m) | M1 all | M7 top 5% | other 95% | M4 end | energy |", "|---|---|---|---|---|---|---|"]
        for mm in ms:
            sel = [r for r in rs if r["m"] == mm]
            if len(sel) == 0:
                continue
            f = lambda k: f"{np.mean([r[k] for r in sel]):.3f}"
            md.append(f"| {mm} | {6 + mm} | {f('m1')} | {f('m7_top')} | {f('m7_rest')} | {f('m4')} | {np.mean([r['energy_captured'] for r in sel]):.3f} |")
        md.append("")
    # spectra: modes needed for 90 / 95 / 99% of training energy
    md += ["## Training-set spectrum: modes needed to span 90 / 95 / 99% of the node-displacement energy", "",
           "| training set | 90% | 95% | 99% |", "|---|---|---|---|"]
    for k, ev in d["spectra"].items():
        ev = np.array(ev)
        md.append(f"| {k} | " + " | ".join(str(int(np.searchsorted(ev, q) + 1)) for q in (0.9, 0.95, 0.99)) + " |")
    (HERE / "out" / f"stage1_modes_K{a.K}{a.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    st = {"transfer": dict(ls="-", marker="o"), "self": dict(ls="--", marker="s"), "cross": dict(ls=":", marker="^")}
    for ax, (key, title) in zip(axes, (("m7_top", "grasped limb (most-moved 5%)"), ("m1", "all points (M1)"))):
        for name, rs in groups.items():
            kind = "self" if "self" in name else ("cross" if name.startswith("twoarm tested") else "transfer")
            col = "#1f77b4" if name.startswith("onearm") else "#d62728"
            if kind == "cross":
                col = "#9467bd"
            xs = [mm for mm in ms if any(r["m"] == mm for r in rs)]
            ys = [np.mean([r[key] for r in rs if r["m"] == mm]) * 10 for mm in xs]
            ax.plot([6 + x for x in xs], ys, color=col, label=name, **st[kind], ms=4)
        ax.axhline(0.5, color="k", ls="-.", lw=0.8)
        for thr in (5, 3, 2):
            ax.axhline(thr, color="grey", ls=":", lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("state size: 6 rigid numbers + m mode coefficients")
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("window-mean error on the held-out session, mm (oracle coefficients)")
    axes[0].legend(fontsize=7.5)
    fig.suptitle(f"Linear modes of the node state (K = {a.K}): learned on 4 sessions, tested on the 5th", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "out" / f"stage1_modes_K{a.K}{a.tag}.png", dpi=130)
    print("wrote", HERE / "out" / f"stage1_modes_K{a.K}{a.tag}.png")


if __name__ == "__main__":
    main()
