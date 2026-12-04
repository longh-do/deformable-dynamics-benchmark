"""How the densifier's circumradius limit trades filled interior against score, on one session.

A small limit keeps added points near tracked points and leaves pockets inside the bear empty where tracked points are
locally sparse; a large limit fills them, puts points where no tracked point is (worse M2 against the tracked points)
and bridges more gaps between limbs. The session's visual hull (frame 0, cut at the table) says what is inside.

Run from routes/3dws:   .venv/bin/python -m tools.rmax_sweep [--ep 4]      (needs the full local dataset)
Writes out/rmax_sweep.md.
"""
import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ws360 import densify, grid, paths
from ws360.densify import Densifier
from ws360.points import load_tracked

import metrics

d360 = paths.d360
BEAR = "163-bear"
PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}


def read_ply_xyz(path):
    """Vertex positions (n, 3) float64 of a binary little-endian PLY."""
    with open(path, "rb") as f:
        n, props = 0, []
        for line in iter(lambda: f.readline().decode().strip(), "end_header"):
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append((line.split()[-1], PLY_TYPES[line.split()[1]]))
        v = np.fromfile(f, dtype=np.dtype(props), count=n)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def hull_sites(ep):
    """The visual hull's lattice sites above the table, grid frame, with their depth below the hull surface."""
    hull = read_ply_xyz(d360.episode_dir(BEAR, ep) / "visual_hull_simple_full.ply")
    hull = grid.to_grid(hull[hull[:, 1] > d360.TABLE_Y])
    step = np.median(cKDTree(hull).query(hull, k=2)[0][:, 1])
    idx = np.rint((hull - hull.min(0)) / step).astype(int) + 3
    occ = np.zeros(idx.max(0) + 4, bool)
    occ[tuple(idx.T)] = True
    return hull, (ndimage.distance_transform_edt(occ) * step)[tuple(idx.T)], step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=4)
    ep = ap.parse_args().ep
    p = load_tracked(BEAR, ep).astype(np.float64)
    w0 = metrics.window(d360.load_session(BEAR, ep).events, len(p))[0]
    hull, depth, step = hull_sites(ep)
    frames = range(w0, len(p), 10)
    to_tracked = cKDTree(p[0]).query(hull)[0]
    L = [
        f"# Circumradius limit of the densifier, session {ep}",
        "",
        f"Made by `tools/rmax_sweep.py`. Visual hull above the table: {len(hull) * step**3 * 1e6:.0f} cm^3 (it is larger than the bear). "
        f"Of its sites deeper than 10 mm, {100 * (to_tracked[depth > 0.01] > 0.0075).mean():.1f} % have no tracked point within 7.5 mm "
        f"and {100 * (to_tracked[depth > 0.01] > 0.01).mean():.1f} % none within 10 mm. Scores over every 10th frame of the scoring window.",
        "",
        "| Limit (mm) | Added points | Their volume (cm^3) | Hull deeper than 10 mm that is filled | M2 of the dense cloud (mm) | Points kept, worst frame | Added points over 10 mm from any tracked point, worst frame |",
        "|---|---|---|---|---|---|---|",
    ]
    for r_max in (0.0075, 0.010, 0.0125, 0.015, 0.020):
        d = Densifier.fit(p[0], r_max=r_max)
        n = d.n_tracked
        filled = cKDTree(d.apply(p[0])[n:]).query(hull[depth > 0.01])[0] < step
        m2, kept, far = [], [], []
        for t in frames:
            dense, alive = d.apply(p[t]), d.alive(p[t])
            dist = cKDTree(p[t]).query(dense[n:][alive[n:]], workers=-1)[0]
            m2.append(0.5 * dist.sum() / alive.sum())  # tracked points are in the cloud: the other half of M2 is 0
            kept.append(alive[n:].mean())
            far.append((dist > 0.01).mean())
        L.append(
            f"| {r_max * 1000:g} | {len(d.tet)} | {len(d.tet) * densify.SPACING**3 * 1e6:.0f} | {100 * filled.mean():.1f} % | {np.mean(m2) * 1000:.2f} | "
            f"{100 * min(kept):.2f} % | {100 * max(far):.2f} % |"
        )
    text = "\n".join(L) + "\n"
    (paths.ROUTE / "out" / "rmax_sweep.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
