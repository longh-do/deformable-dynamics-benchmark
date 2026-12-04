"""Real vs predicted video for one held-out session (layout of deform360/scripts/viz_rollout.py).

One row per prediction: this route's prediction file(s) and, for comparison, worker 1's
grasp-falloff baseline (rebuilt from its saved fold parameters). Three orthographic views (front x-y,
side z-y, top x-z; up is +y): true tracked points grey, predicted points coloured by their error,
fingertips red (filled = closed). Bottom strip: per-frame M1 with a moving cursor.

Usage: .venv/bin/python -I s2_video.py --session 4 --variants v1 [--root pred] [--every 1]
Writes out/s2_video_s<k>_<variants>.mp4 and a _peak.png still.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from models import MODELS  # noqa: E402  (deform360/scripts/models, read-only)
from models.grasp import GRASP_FRAC  # noqa: E402

VIEWS = [("front", 0, 1), ("side", 2, 1), ("top", 0, 2)]
AXN = "xyz"
SHOW_POINTS = 3000
ERR_MAX_CM = 6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, default=4)
    ap.add_argument("--variants", default="v1")
    ap.add_argument("--root", default="pred")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    k = a.session
    mode = next(m for m, eps in C.MODES.items() if k in eps)
    s = C.load(k)
    start, grip = C.d360.model_inputs(s)
    P = s.points
    preds, labels = {}, {}
    for v in a.variants.split(","):
        f = HERE / a.root / v / f"{mode}_test{k}.npz"
        z = np.load(f, allow_pickle=False)
        preds[v] = z["points"].astype(np.float64)
        labels[v] = f"nodes {v} (this route)"
    if not a.no_baseline:
        r = json.loads((C.DEFORM / "results" / "grasp_falloff" / f"{mode}_test{k}.json").read_text())
        preds["grasp_falloff"] = MODELS["grasp_falloff"](**r["params"]).rollout(start, grip)
        labels["grasp_falloff"] = "grasp-falloff (worker 1 baseline)"
    names = list(preds)
    m1 = {n: np.linalg.norm(preds[n] - P, axis=-1).mean(1) * 100 for n in names}
    w0 = C.window_start(s)
    sub = np.random.default_rng(0).choice(P.shape[1], min(SHOW_POINTS, P.shape[1]), replace=False)
    closed = C.metrics.closed_per_arm(grip.openings, GRASP_FRAC)
    lo, hi = P.min((0, 1)) - 0.03, P.max((0, 1)) + 0.03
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
                ax.set_ylabel(labels[n], fontsize=9)
            arts.append((i, h, v, true, pred, tips, ax))
    cb = fig.colorbar(arts[-1][4], ax=[x[-1] for x in arts], shrink=0.6, pad=0.01)
    cb.set_label("prediction error (cm)")
    ax_t = fig.add_subplot(gs[rows, :])
    for n in names:
        ax_t.plot(t_s, m1[n], label=labels[n])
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
        now = ", ".join(f"{labels[n].split(' (')[0]} {m1[n][t]:.1f} cm" for n in names)
        title.set_text(f"163-bear held-out session {k} ({mode}), t = {t_s[t]:.2f} s · M1 now: {now}\n"
                       f"grey = true tracked points, colour = predicted (open loop from frame 0 + gripper only); "
                       f"red dots = fingertips (filled = closed)")
        return []

    anim = animation.FuncAnimation(fig, draw, frames=range(0, len(P), a.every), blit=False)
    stem = HERE / "out" / f"s2_video_s{k}_{'_'.join(a.variants.split(','))}"
    fps = s.fps / a.every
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
