"""Rollout video: true vs predicted tracked points over time for one held-out session.

One row per model, three orthographic views (front x-y, side z-y, top x-z; up is +y). True points
grey, predicted points coloured by their error, fingertips red when closed and hollow when open.
Bottom strip: per-frame M1 of each model with a moving cursor. Each model is rebuilt from the
fitted parameters in results/<model>/<mode>_test<k>.json (no refit), so run evaluate.py first.

Usage: .venv/bin/python -I scripts/viz_rollout.py --session 4 --models rigid_follow,grasp_falloff [--every 1]
Writes out/rollout_s<k>_<models>.mp4 (.gif if ffmpeg is not installed).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import metrics
from evaluate import MODES, OBJ, RESULTS, ROOT
from models import MODELS
from models.grasp import GRASP_FRAC

VIEWS = [("front", 0, 1), ("side", 2, 1), ("top", 0, 2)]  # (name, horizontal axis, vertical axis)
AXN = "xyz"
SHOW_POINTS = 3000
ERR_MAX_CM = 6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, default=4)
    ap.add_argument("--models", default="rigid_follow,grasp_falloff")
    ap.add_argument("--every", type=int, default=1, help="draw every n-th frame")
    args = ap.parse_args()
    names = args.models.split(",")
    mode = next(m for m, eps in MODES.items() if args.session in eps)
    s = d360.load_session(OBJ, args.session)
    start, grip = d360.model_inputs(s)
    P = s.points
    preds, info = {}, {}
    for n in names:
        r = json.loads((RESULTS / n / f"{mode}_test{args.session}.json").read_text())
        model = MODELS[n](**r["params"])
        preds[n] = model.rollout(start, grip, P) if model.oracle else model.rollout(start, grip)
        info[n] = r
        assert np.allclose(metrics.point_error(preds[n], P) * 100, r["m1_per_frame_cm"], atol=1e-5), f"{n}: rollout differs from results JSON"

    sub = np.random.default_rng(0).choice(P.shape[1], min(SHOW_POINTS, P.shape[1]), replace=False)
    closed = metrics.closed_per_arm(grip.openings, GRASP_FRAC)
    lo, hi = P.min((0, 1)) - 0.03, P.max((0, 1)) + 0.03
    w0 = info[names[0]]["window"][0]
    t_s = np.arange(len(P)) / s.fps

    rows = len(names)
    fig = plt.figure(figsize=(12, 3.4 * rows + 2.6))
    gs = fig.add_gridspec(rows + 1, 3, height_ratios=[3.4] * rows + [1.8], top=0.92, bottom=0.05,
                          left=0.05, right=0.97, hspace=0.25, wspace=0.05)
    arts = []
    for i, n in enumerate(names):
        for j, (vname, h, v) in enumerate(VIEWS):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xlim(lo[h], hi[h])
            ax.set_ylim(lo[v], hi[v])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{vname}: {AXN[h]} →, {AXN[v]} ↑", fontsize=8)
            true = ax.scatter([], [], s=1.5, c="0.75", lw=0)
            pred = ax.scatter([], [], s=2, c=[], cmap="plasma", vmin=0, vmax=ERR_MAX_CM, lw=0)
            tips = ax.scatter([], [], s=60, marker="o", lw=1.5)
            if j == 0:
                ax.set_ylabel(info[n]["label"], fontsize=9)
            arts.append((i, h, v, true, pred, tips, ax))
    cb = fig.colorbar(arts[-1][4], ax=[a[-1] for a in arts], shrink=0.6, pad=0.01)
    cb.set_label("prediction error (cm)")
    ax_t = fig.add_subplot(gs[rows, :])
    for n in names:
        ax_t.plot(t_s, info[n]["m1_per_frame_cm"], label=info[n]["label"])
    for key, c in (("near", "green"), ("moves", "orange"), ("release", "red")):
        ax_t.axvline(s.events[key] / s.fps, color=c, lw=0.8, ls=":", label=key)
    ax_t.axvspan(0, w0 / s.fps, color="0.9", lw=0)
    ax_t.set_xlim(0, t_s[-1])
    ax_t.set_xlabel("seconds (grey: before the scoring window)")
    ax_t.set_ylabel("M1 (cm)")
    ax_t.legend(fontsize=7, ncol=6, loc="upper left")
    cursor = ax_t.axvline(0, color="k", lw=1)
    title = fig.suptitle("")

    def draw(t):
        for i, h, v, true, pred, tips, ax in arts:
            X, Y = P[t, sub], preds[names[i]][t, sub]
            true.set_offsets(X[:, [h, v]])
            pred.set_offsets(Y[:, [h, v]])
            pred.set_array(np.linalg.norm(Y - X, axis=1) * 100)
            tips.set_offsets(grip.tips[t][:, [h, v]])
            tips.set_facecolors(["red" if c else "none" for c in closed[t]])
            tips.set_edgecolors("red")
        cursor.set_xdata([t_s[t], t_s[t]])
        m1 = ", ".join(f"{info[n]['label'].split()[0]} {info[n]['m1_per_frame_cm'][t]:.1f} cm" for n in names)
        title.set_text(f"{OBJ} held-out session {args.session} ({mode}), t = {t_s[t]:.2f} s · M1 now: {m1}\n"
                       f"grey = true tracked points, colour = predicted (open loop from frame 0 + gripper only); "
                       f"red dots = fingertips (filled = closed)")
        return []

    frames = range(0, len(P), args.every)
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    stem = ROOT / "out" / f"rollout_s{args.session}_{'_'.join(names)}"
    fps = s.fps / args.every
    if shutil.which("ffmpeg"):
        out = stem.with_suffix(".mp4")
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    else:
        out = stem.with_suffix(".gif")
        anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=70)
    draw(s.events["peak"])
    fig.savefig(stem.with_name(stem.name + "_peak.png"), dpi=100)
    print(out)


if __name__ == "__main__":
    main()
