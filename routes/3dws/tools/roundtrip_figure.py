"""Figure of the autoencoder round trip, from what `modal run modal_app.py::roundtrip --name <run>` wrote.

    .venv/bin/python -m tools.roundtrip_figure <run>      ->  out/roundtrip/<run>.png

One row per session, at its most deformed frame: the true tracked points from the side, then one slab through the
middle of the bear showing what went into the encoder and the two readouts of what came out.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ws360 import grid

OUT = Path(__file__).resolve().parents[1] / "out" / "roundtrip"
TAG = ""  # which occupancy threshold to draw: "" = logit 0 as released (the one chosen), "_cal" = logit ln 20 (ws360/roundtrip.py)
SLAB = 64  # the slab is one layer of 64^3 cells (8.2 mm), i.e. two layers of 128^3 cells


def figure(run):
    report = json.loads((OUT / f"{run}.json").read_text())
    files = {int(re.search(r"_ep(\d+)_frame", f.name).group(1)): f for f in OUT.glob(f"{run}_roundtrip_ep*_frame*.npz")}
    eps = [int(k) for k in report["sessions"] if int(k) in files]
    fig, axes = plt.subplots(len(eps), 4, figsize=(22, 5.2 * len(eps)), squeeze=False)
    for row, ep in enumerate(eps):
        d, r = np.load(files[ep]), report["sessions"][str(ep)]
        t = int(re.search(r"_frame(\d+)", files[ep].name).group(1))
        tracked = d["tracked"]
        iy = int(grid.cell_index(np.array([0.0, np.median(tracked[:, 1]), 0.0]), SLAB)[1])
        y_lo = grid.LO[1] + iy * grid.cell_size(SLAB)[1]
        y_hi = y_lo + grid.cell_size(SLAB)[1]
        slab = lambda q: q[(q[:, 1] >= y_lo) & (q[:, 1] < y_hi)]
        b = slab(tracked)
        ax = axes[row, 0]
        ax.scatter(tracked[:, 0] * 100, tracked[:, 2] * 100, s=1, c=tracked[:, 1], cmap="viridis", lw=0)
        ax.set_title(f"session {ep} ({r['role']}), frame {t} (most deformed):\nall {len(tracked)} tracked points, side view (colour = depth)", fontsize=10)
        panels = (
            ("cloud", "what goes in: the dense cloud", "#f4a261", 3, "input"),
            ("cells" + TAG, "what comes out: occupied finest cells", "#2a6f97", 9, "cells" + TAG),
            ("gauss" + TAG, "what comes out: Gaussian centres of the head", "#2a9d8f", 2, "gauss" + TAG),
        )
        for ax, (key, name, colour, size, score) in zip(axes[row, 1:], panels):
            a = slab(d[key])
            ax.scatter(a[:, 0] * 100, a[:, 2] * 100, s=size, c=colour, lw=0, label=f"{len(a)} points in this slab")
            ax.scatter(b[:, 0] * 100, b[:, 2] * 100, s=7, c="k", lw=0, label=f"tracked points ({len(b)})")
            ax.set_title(f"{name}\nwhole session: M2 {r[score]['m2_mm']:.2f} mm, M8 {r[score]['m8_mm']:.2f} mm ({r[score]['points']:.0f} points per frame)", fontsize=10)
            ax.legend(loc="upper right", fontsize=8)
        for ax in axes[row]:
            ax.set_xlim(tracked[:, 0].min() * 100 - 1, tracked[:, 0].max() * 100 + 1)
            ax.set_ylim(tracked[:, 2].min() * 100 - 1, tracked[:, 2].max() * 100 + 1)
            ax.set_aspect("equal")
            ax.set_xlabel("x (cm)")
            ax.set_ylabel("up (cm)")
    fig.suptitle(f"Autoencoder round trip of true frames, run '{run}' ({report['variant']}, epoch {report['epoch']}): one {(y_hi - y_lo) * 1000:.1f} mm slab through the middle of the bear", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / f"{run}.png", dpi=100)
    plt.close(fig)
    return OUT / f"{run}.png"


if __name__ == "__main__":
    print(figure(sys.argv[1]))
