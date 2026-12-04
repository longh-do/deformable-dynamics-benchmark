"""Real-versus-predicted video for one held-out session, from saved prediction files (no refit).

Rows: this route's variants (pred/<variant>/<mode>_test<k>.npz) and, for reference, the grasp-falloff
baseline rebuilt from its saved parameters. Columns: front (x-y), side (z-y) and top (x-z) views,
up is +y. True tracked points grey, predicted points coloured by their error, fingertips red (filled
while this model's grasp holds the bear for the springs rows, while the gripper is closed for the
baseline). Bottom strip: position skill per frame (SCORING.md: 1 - error / no-motion error, frames
with mean true motion > 1 mm), with the true near / moves / release events.

Usage: .venv/bin/python -I viz.py --session 4 --variants full [--every 1]
Writes out/video_s<k>_<variants>.mp4 and a still at the peak frame.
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
import model as M  # noqa: E402
import d360  # noqa: E402
import metrics  # noqa: E402
from models import MODELS  # noqa: E402
from models.grasp import GRASP_FRAC  # noqa: E402

VIEWS = [("front", 0, 1), ("side", 2, 1), ("top", 0, 2)]
AXN = "xyz"
SHOW = 3000
ERR_MAX_CM = 6


def frame_skill(pred, gt):
    err = np.linalg.norm(pred - gt, axis=-1).sum(1)
    disp = np.linalg.norm(gt - gt[0], axis=-1)
    out = 1 - err / np.maximum(disp.sum(1), 1e-12)
    out[disp.mean(1) <= 1e-3] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, default=4)
    ap.add_argument("--variants", default="full")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    k = args.session
    mode = "onearm" if k < 5 else "twoarm"
    s = d360.load_session("163-bear", k)
    start, grip = d360.model_inputs(s)
    P = s.points
    rows = []
    for v in args.variants.split(","):
        z = np.load(HERE / "pred" / v / f"{mode}_test{k}.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        fit = json.loads((HERE / "fits" / v / f"{mode}_test{k}.json").read_text())
        prep_like = type("P", (), {})()
        prep_like.openings = np.asarray(grip.openings, dtype=np.float64)
        prep_like.grasps = M.gripper_arrays(grip, start.points)[3]
        sched = M.schedule_w1 if fit["config"].get("release_rule") == "w1" else M.schedule
        gid, _ = sched(prep_like, fit["params"]["release"])
        rows.append((f"springs: {v}", z["points"].astype(np.float64), gid >= 0, meta))
    if not args.no_baseline:
        saved = json.loads((HERE.parent.parent / "deform360" / "results" / "grasp_falloff" / f"{mode}_test{k}.json").read_text())
        gf = MODELS["grasp_falloff"](**saved["params"]).rollout(start, grip)
        rows.append(("baseline: grasp-falloff", gf, metrics.closed_per_arm(grip.openings, GRASP_FRAC), None))
    sub = np.random.default_rng(0).choice(P.shape[1], min(SHOW, P.shape[1]), replace=False)
    lo, hi = P.min((0, 1)) - 0.03, P.max((0, 1)) + 0.03
    w0 = metrics.window(s.events, len(P))[0]
    t_s = np.arange(len(P)) / s.fps
    n = len(rows)
    fig = plt.figure(figsize=(12, 3.3 * n + 2.6))
    gs = fig.add_gridspec(n + 1, 3, height_ratios=[3.3] * n + [1.8], top=0.91, bottom=0.05, left=0.06, right=0.97,
                          hspace=0.28, wspace=0.05)
    arts = []
    for i, (label, pred, held, meta) in enumerate(rows):
        for j, (vname, h, v) in enumerate(VIEWS):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xlim(lo[h], hi[h])
            ax.set_ylim(lo[v], hi[v])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{vname}: {AXN[h]} →, {AXN[v]} ↑", fontsize=8)
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
            true = ax.scatter([], [], s=1.5, c="0.72", lw=0)
            pr = ax.scatter([], [], s=2, c=[], cmap="plasma", vmin=0, vmax=ERR_MAX_CM, lw=0)
            tips = ax.scatter([], [], s=60, marker="o", lw=1.5)
            arts.append((i, h, v, true, pr, tips))
    cb = fig.colorbar(arts[-1][4], ax=fig.axes, shrink=0.5, pad=0.01)
    cb.set_label("prediction error (cm)")
    ax_t = fig.add_subplot(gs[n, :])
    skills = [frame_skill(r[1], P) for r in rows]
    for (label, *_), sk in zip(rows, skills):
        ax_t.plot(t_s, sk * 100, label=label)
    for key, c in (("near", "green"), ("moves", "orange"), ("release", "red")):
        ax_t.axvline(s.events[key] / s.fps, color=c, lw=0.8, ls=":", label=key)
    ax_t.axhline(0, color="k", lw=0.5)
    ax_t.axvspan(0, w0 / s.fps, color="0.9", lw=0)
    ax_t.set_xlim(0, t_s[-1])
    ax_t.set_ylim(-100, 100)
    ax_t.set_xlabel("seconds (grey: before the scoring window)")
    ax_t.set_ylabel("position skill (%)")
    ax_t.legend(fontsize=7, ncol=6, loc="lower left")
    cursor = ax_t.axvline(0, color="k", lw=1)
    title = fig.suptitle("")

    def draw(t):
        for i, h, v, true, pr, tips in arts:
            X, Y = P[t, sub], rows[i][1][t, sub]
            true.set_offsets(X[:, [h, v]])
            pr.set_offsets(Y[:, [h, v]])
            pr.set_array(np.linalg.norm(Y - X, axis=1) * 100)
            tips.set_offsets(grip.tips[t][:, [h, v]])
            tips.set_facecolors(["red" if c else "none" for c in rows[i][2][t]])
            tips.set_edgecolors("red")
        cursor.set_xdata([t_s[t], t_s[t]])
        now = ", ".join(f"{r[0].split(': ')[1]} {np.linalg.norm(r[1][t] - P[t], axis=-1).mean() * 100:.1f} cm" for r in rows)
        title.set_text(f"163-bear held-out session {k} ({mode}), t = {t_s[t]:.2f} s · mean error now: {now}\n"
                       "grey = true tracked points; colour = predicted, open loop from frame 0 + gripper only; "
                       "red = fingertips (filled = holding)")
        return []

    stem = HERE / "out" / f"video_s{k}_{'_'.join(args.variants.split(','))}"
    anim = animation.FuncAnimation(fig, draw, frames=range(0, len(P), args.every), blit=False)
    if shutil.which("ffmpeg"):
        out = stem.with_suffix(".mp4")
        anim.save(out, writer=animation.FFMpegWriter(fps=s.fps / args.every, codec="libx264",
                                                      extra_args=["-pix_fmt", "yuv420p"]), dpi=90)
    else:
        out = stem.with_suffix(".gif")
        anim.save(out, writer=animation.PillowWriter(fps=s.fps / args.every), dpi=60)
    draw(s.events["peak"])
    fig.savefig(stem.with_name(stem.name + "_peak.png"), dpi=90)
    print(out)


if __name__ == "__main__":
    main()
