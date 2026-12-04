"""Stage 1 figure: what K nodes look like on the bear and how well they fit (oracle) at the peak frame.

Top row: frame-0 points coloured by their strongest node (K = 1, 8, 32, 128), nodes as black dots.
Bottom row: the peak frame of the session, true points grey, the K-node oracle fit (rotation +
translation per node, from out/states/main/) coloured by point error (0-15 mm).
Usage: .venv/bin/python -I stage1_figure.py --session 4   -> out/stage1_fit_s<k>.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import nodes as nd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=4)
    ap.add_argument("--Ks", default="1,8,32,128")
    a = ap.parse_args()
    s = C.load(a.session)
    Y = s.points
    peak = s.events["peak"]
    Ks = [int(k) for k in a.Ks.split(",")]
    # view: project onto the two largest principal axes of the peak frame's points (top-down-ish)
    c = Y[peak].mean(0)
    _, _, Vt = np.linalg.svd(Y[peak] - c, full_matrices=False)
    proj = lambda X: (X - c) @ Vt[:2].T
    fig, axes = plt.subplots(2, len(Ks), figsize=(4.6 * len(Ks), 9))
    rng = np.random.default_rng(0)
    cmap = plt.get_cmap("tab20")
    for j, K in enumerate(Ks):
        m = nd.NodeModel(Y[0], K)
        owner = m.nn[np.arange(len(Y[0])), np.argmax(m.w, 1)]
        perm = rng.permutation(K)
        p0 = proj(Y[0])
        ax = axes[0, j]
        ax.scatter(p0[:, 0], p0[:, 1], c=cmap((perm[owner] % 20) / 20), s=1.2, linewidths=0)
        g = proj(m.g)
        ax.scatter(g[:, 0], g[:, 1], c="k", s=10)
        ax.set_title(f"K = {K} ({6 * K} numbers)\nframe 0, colour = strongest node", fontsize=10)
        z = np.load(HERE / "out" / "states" / "main" / f"s{a.session}_K{K}_rot.npz")
        X = m.points(z["state"][peak].astype(np.float64))
        err = np.linalg.norm(X - Y[peak], axis=1) * 1000
        pt, px = proj(Y[peak]), proj(X)
        ax = axes[1, j]
        ax.scatter(pt[:, 0], pt[:, 1], c="0.8", s=1.0, linewidths=0)
        sc = ax.scatter(px[:, 0], px[:, 1], c=err, cmap="magma_r", vmin=0, vmax=15, s=1.2, linewidths=0)
        ax.set_title(f"K = {K}, peak frame {peak}\nmean error {err.mean():.1f} mm (truth grey)", fontsize=10)
        for ax in axes[:, j]:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(sc, ax=axes[1, :].tolist(), shrink=0.7, label="point error, mm")
    fig.suptitle(f"Session {a.session}: K control nodes on the bear (oracle fits read the true points)", fontsize=13)
    out = HERE / "out" / f"stage1_fit_s{a.session}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
