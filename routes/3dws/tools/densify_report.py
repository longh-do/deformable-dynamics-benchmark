"""Report on the denser point clouds of S1, over all 10 bear sessions.

Three questions:
  1. What does densifying buy at the autoencoder's fine levels (points per cell, empty interior cells)?
  2. Do the added points stay with the object while it deforms (distance to tracked points, stretch, points dropped)?
  3. What M2 and M8 could a decoder reach at best against the tracked points? Scored with the shared Chamfer
     (`metrics.chamfer`) over the shared scoring window, for clouds a perfect autoencoder could output.

Run from routes/3dws:   .venv/bin/python -m tools.densify_report [--every 5]
Writes out/densify_report.md, out/densify_report.json, out/densify_bear.png.
"""
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ws360 import densify, grid, paths
from ws360.densify import Densifier
from ws360.points import load_densifier, load_tracked

import metrics  # shared: deform360/scripts (on the path through ws360.paths)

d360 = paths.d360
BEAR = "163-bear"
OUT = paths.ROUTE / "out"
TOP_FRAC = 0.05  # M8: the 5% of tracked points with the largest peak true displacement (routes/judge/score.py)
SIX = ndimage.generate_binary_structure(3, 1)
SUB = np.stack(np.meshgrid(*[[-0.25, 0.25]] * 3, indexing="ij"), -1).reshape(-1, 3)  # 2 x 2 x 2 points in a cell


def most_moved(gt, w0):
    """Bool (N,): the judge's grasped region, from the true motion inside the scoring window."""
    peak = np.linalg.norm(gt[w0:] - gt[0], axis=-1).max(0)
    return peak >= np.quantile(peak, 1 - TOP_FRAC)


def cell_centres(p, n):
    """Centres of the cells of an n^3 grid that hold at least one point of p."""
    return grid.LO + (np.unique(grid.cell_index(p, n), axis=0) + 0.5) * grid.cell_size(n)


def cells_filled(p, n):
    """8 evenly spread points in every occupied cell of an n^3 grid."""
    return (cell_centres(p, n)[:, None] + SUB * grid.cell_size(n)).reshape(-1, 3)


def distances(pred, gt, top):
    """(M2, M8, mean predicted -> true, mean true -> predicted), metres, for one frame."""
    to_true = cKDTree(gt).query(pred, workers=-1)[0]
    to_pred = cKDTree(pred).query(gt, workers=-1)[0]
    return 0.5 * (to_true.mean() + to_pred.mean()), to_pred[top].mean(), to_true.mean(), to_pred.mean()


# Clouds scored against the tracked points of the same frame. `p` tracked, `dense` the alive dense cloud, `p0` frame 0.
CLOUDS = {
    "dense cloud (the training target)": lambda p, dense, p0: dense,
    "added points only (no tracked point in it)": lambda p, dense, p0: dense[len(p) :],
    "128^3 cells of the dense cloud, centres": lambda p, dense, p0: cell_centres(dense, 128),
    "64^3 cells of the dense cloud, 8 points each": lambda p, dense, p0: cells_filled(dense, 64),
    "64^3 cells of the dense cloud, centres": lambda p, dense, p0: cell_centres(dense, 64),
    "128^3 cells of the tracked points, centres": lambda p, dense, p0: cell_centres(p, 128),
    "64^3 cells of the tracked points, centres": lambda p, dense, p0: cell_centres(p, 64),
    "frame 0 held still (static)": lambda p, dense, p0: p0,
}


def session_report(ep, every):
    p = load_tracked(BEAR, ep).astype(np.float64)
    d = load_densifier(BEAR, ep)
    ref = Densifier.fit(p[0], spacing=0.00125)  # reference solid: 4 x the points, to say which cells are interior
    T, n = len(p), d.n_tracked
    s = d360.load_session(BEAR, ep)
    assert np.array_equal(grid.to_grid(s.points).astype(np.float32), load_tracked(BEAR, ep))
    w0 = metrics.window(s.events, T)[0]
    top = most_moved(p, w0)
    out = dict(session=ep, frames=T, window_start=w0, tracked=n, added=len(d.tet), tetrahedra=len(d.tets))

    # 1 and 2: every 10th frame of the whole session
    acc = {k: [] for k in ("alive", "far_all", "far_alive", "max_alive", "per128", "per64", "h128_tr", "h128_de", "h64_tr", "h64_de")}
    peak_stretch = np.zeros(len(d.tets))
    for t in range(T):
        peak_stretch = np.maximum(peak_stretch, densify.longest_edge(p[t], d.tets) / d.edge0)
    for t in range(0, T, 10):
        dense, alive = d.apply(p[t]), d.alive(p[t])
        dist = cKDTree(p[t]).query(dense[n:], workers=-1)[0]
        acc["alive"].append(alive[n:].mean())
        acc["far_all"].append((dist > densify.R_MAX).mean())
        acc["far_alive"].append((dist[alive[n:]] > densify.R_MAX).mean())
        acc["max_alive"].append(dist[alive[n:]].max())
        dense = dense[alive]
        acc["per128"].append(grid.cell_counts(dense, 128).mean())
        acc["per64"].append(grid.cell_counts(dense, 64).mean())
        full = ref.apply(p[t])[ref.alive(p[t])]
        for res in (128, 64):
            interior = ndimage.binary_erosion(grid.occupancy(full, res), SIX)
            for name, pts in (("tr", p[t]), ("de", dense)):
                acc[f"h{res}_{name}"].append((interior & ~grid.occupancy(pts, res)).sum() / interior.sum())
    out.update(
        alive_min=float(np.min(acc["alive"])),
        far_without_guard_max=float(np.max(acc["far_all"])),
        far_with_guard_max=float(np.max(acc["far_alive"])),
        added_to_tracked_max_mm=float(np.max(acc["max_alive"]) * 1000),
        points_per_cell_128=float(np.mean(acc["per128"])),
        points_per_cell_64=float(np.mean(acc["per64"])),
        holes_128_tracked=float(np.mean(acc["h128_tr"])),
        holes_128_dense=float(np.mean(acc["h128_de"])),
        holes_128_dense_worst=float(np.max(acc["h128_de"])),
        holes_64_tracked=float(np.mean(acc["h64_tr"])),
        holes_64_dense=float(np.mean(acc["h64_de"])),
        peak_stretch_median=float(np.median(peak_stretch[d.tet])),
        peak_stretch_p99=float(np.quantile(peak_stretch[d.tet], 0.99)),
        ever_dropped=float((peak_stretch[d.tet] > densify.STRETCH).mean()),
    )

    # 3: best reachable scores, over the scoring window
    frames = list(range(w0, T, every))
    floors = {}
    for name, make in CLOUDS.items():
        ts = range(w0, T) if name.startswith("frame 0") else frames  # the static cloud is cheap: every frame, exact
        rows, count = [], 0
        for t in ts:
            dense = d.apply(p[t])[d.alive(p[t])]
            pred = make(p[t], dense, p[0])
            rows.append(distances(pred, p[t], top))
            count += len(pred)
        m = np.mean(rows, 0) * 1000
        floors[name] = dict(m2_mm=float(m[0]), m8_mm=float(m[1]), to_true_mm=float(m[2]), to_pred_mm=float(m[3]), points=count // len(rows))
    # the per-frame M2 above is the shared one
    t = frames[len(frames) // 2]
    dense = d.apply(p[t])[d.alive(p[t])]
    assert abs(metrics.chamfer(dense[None], p[t][None])[0] - distances(dense, p[t], top)[0]) < 1e-12
    out["floors"] = floors
    return out


def figure(ep=4):
    """Session `ep` at frame 0 and at its most deformed frame: a 4 mm slab through the middle of the bear."""
    p, d = load_tracked(BEAR, ep).astype(np.float64), load_densifier(BEAR, ep)
    w0 = metrics.window(d360.load_session(BEAR, ep).events, len(p))[0]
    t_peak = w0 + int(np.argmax(np.linalg.norm(p[w0:] - p[0], axis=-1).mean(1)))
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for row, t in enumerate((0, t_peak)):
        dense = d.apply(p[t])
        alive = d.alive(p[t])
        tracked, added = p[t], dense[d.n_tracked :][alive[d.n_tracked :]]
        y_mid = np.median(tracked[:, 1])
        iy = int(grid.cell_index(np.array([0.0, y_mid, 0.0]), 128)[1])
        y_lo, y_hi = grid.LO[1] + iy * grid.cell_size(128)[1], grid.LO[1] + (iy + 1) * grid.cell_size(128)[1]
        slab = lambda q: q[(q[:, 1] >= y_lo) & (q[:, 1] < y_hi)]
        ax = axes[row, 0]
        ax.scatter(tracked[:, 0] * 100, tracked[:, 2] * 100, s=1, c=tracked[:, 1], cmap="viridis", lw=0)
        ax.set_title(f"session {ep}, frame {t}: all {len(tracked)} tracked points,\nside view (colour = depth)", fontsize=10)
        ax = axes[row, 1]
        a, b = slab(added), slab(tracked)
        ax.scatter(a[:, 0] * 100, a[:, 2] * 100, s=3, c="#f4a261", lw=0, label=f"added points ({len(a)} in this slab)")
        ax.scatter(b[:, 0] * 100, b[:, 2] * 100, s=14, c="k", lw=0, label=f"tracked points ({len(b)})")
        ax.set_title(f"one {(y_hi - y_lo) * 1000:.1f} mm slab through the middle\n(one layer of 128^3 cells)", fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
        ax = axes[row, 2]
        occ_t, occ_d = grid.occupancy(tracked, 128)[:, iy, :], grid.occupancy(dense[alive], 128)[:, iy, :]
        img = np.zeros(occ_t.shape + (3,)) + 1.0
        img[occ_d] = (0.96, 0.64, 0.38)
        img[occ_t] = (0.1, 0.1, 0.1)
        ext = [grid.LO[0] * 100, grid.HI[0] * 100, grid.LO[2] * 100, grid.HI[2] * 100]
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", aspect="equal")
        ax.set_title(f"the same layer as 128^3 cells: black = has a tracked point ({occ_t.sum()}),\norange = filled by added points only ({(occ_d & ~occ_t).sum()})", fontsize=10)
        for ax in axes[row]:
            ax.set_xlim(tracked[:, 0].min() * 100 - 1, tracked[:, 0].max() * 100 + 1)
            ax.set_ylim(tracked[:, 2].min() * 100 - 1, tracked[:, 2].max() * 100 + 1)
            ax.set_aspect("equal")
            ax.set_xlabel("x (cm)")
            ax.set_ylabel("up (cm)")
    fig.suptitle("Bear tracked points and the added points that move with them (grid frame; added point = fixed mix of 4 tracked points)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "densify_bear.png", dpi=110)
    plt.close(fig)
    return t_peak


def markdown(rows, every, t_peak):
    pct = lambda x: f"{100 * x:.2f}%"
    L = ["# Denser point clouds for the autoencoder: what was measured", ""]
    L += [
        f"Made by `tools/densify_report.py` (settings: spacing {densify.SPACING * 1000:g} mm, circumradius limit {densify.R_MAX * 1000:g} mm, "
        f"stretch guard {densify.STRETCH:g}x). All 10 bear sessions. Figure: `densify_bear.png` (session 4, frames 0 and {t_peak}).",
        "",
        "## 1. Density at the fine levels",
        "",
        "Every 10th frame of each session. A cell is *interior* when it and its six neighbours are occupied by a reference cloud "
        "with 4 times as many points; a *hole* is an interior cell that the cloud in question leaves empty. "
        "Grid cells: 128^3 = 4.0 x 4.1 x 3.0 mm, 64^3 = 8.0 x 8.2 x 5.9 mm.",
        "",
        "| Session | Frames | Tracked | Added | Points per 128^3 cell | Holes 128^3: tracked only | dense (mean / worst frame) | Holes 64^3: tracked only | dense |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['session']} | {r['frames']} | {r['tracked']} | {r['added']} | {r['points_per_cell_128']:.1f} | {pct(r['holes_128_tracked'])} | "
            f"{pct(r['holes_128_dense'])} / {pct(r['holes_128_dense_worst'])} | {pct(r['holes_64_tracked'])} | {pct(r['holes_64_dense'])} |"
        )
    L += [
        "",
        "## 2. Do the added points stay with the object?",
        "",
        "An added point starts at most 7.5 mm from a tracked point (frame 0, by construction). *Far* = further than that from every tracked point "
        "of the same frame. *Peak stretch* = longest edge of the point's tetrahedron at its worst frame, relative to frame 0.",
        "",
        "| Session | Far, no guard (worst frame) | Far, with guard (worst frame) | Largest distance kept (mm) | Points kept (worst frame) | Peak stretch: median | 99th pct | Ever dropped |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['session']} | {pct(r['far_without_guard_max'])} | {pct(r['far_with_guard_max'])} | {r['added_to_tracked_max_mm']:.1f} | "
            f"{pct(r['alive_min'])} | {r['peak_stretch_median']:.2f} | {r['peak_stretch_p99']:.2f} | {pct(r['ever_dropped'])} |"
        )
    L += [
        "",
        "## 3. Best reachable scores against the tracked points",
        "",
        f"M2 (shared Chamfer) and M8 (true most-moved 5% of points to the nearest predicted point), in mm, mean over the scoring window "
        f"(every {every}th frame; the static row uses every frame). Each row is a cloud made from the TRUE frame, so it is what a perfect "
        "encoder, decoder and dynamics model would score with that kind of output. `pred -> true` and `true -> pred` are the two halves of M2.",
        "",
    ]
    for title, eps in (("One-arm sessions 0-4", range(0, 5)), ("Two-arm sessions 5-9", range(5, 10)), ("Headline test session 4", [4])):
        L += [f"**{title}**", "", "| Cloud | Points | M2 | M8 | pred -> true | true -> pred |", "|---|---|---|---|---|---|"]
        for name in CLOUDS:
            f = [rows[e]["floors"][name] for e in eps]
            mean = lambda k: np.mean([x[k] for x in f])
            L.append(f"| {name} | {int(mean('points'))} | {mean('m2_mm'):.2f} | {mean('m8_mm'):.2f} | {mean('to_true_mm'):.2f} | {mean('to_pred_mm'):.2f} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=5, help="score every n-th frame of the window in part 3")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = []
    for ep in range(10):
        t0 = time.time()
        rows.append(session_report(ep, args.every))
        print(f"session {ep}: {time.time() - t0:.0f} s", flush=True)
    t_peak = figure()
    (OUT / "densify_report.json").write_text(json.dumps(dict(every=args.every, sessions=rows), indent=1))
    (OUT / "densify_report.md").write_text(markdown(rows, args.every, t_peak))
    print(markdown(rows, args.every, t_peak))


if __name__ == "__main__":
    main()
