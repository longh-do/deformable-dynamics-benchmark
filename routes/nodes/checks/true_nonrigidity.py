"""Reference for task 1.4: how non-rigid is the bear's TRUE motion at the node scale?
For each node, its rotation and position at frame t come from the true points around it (weighted
Kabsch with the node's skinning weights); the as-rigid-as-possible edge residual of those data-derived
node frames, relative to edge length, is what a physically consistent node state should show.
Run from routes/nodes/: .venv/bin/python -I checks/true_nonrigidity.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
import nodes as nd  # noqa: E402

out = {}
for ep in range(10):
    s = C.load(ep)
    Y = s.points
    w0 = C.window_start(s)
    for K in (64, 128):
        m = nd.NodeModel(Y[0], K, sigma_scale=0.5)
        j, k = m.edges[:, 0], m.edges[:, 1]
        L = np.linalg.norm(m.g[k] - m.g[j], axis=1)
        rel = []
        for t in range(w0, len(Y), 6):
            R = np.empty((K, 3, 3))
            p = np.empty((K, 3))
            for n in range(K):
                sel = np.where(m.nn == n)
                w = m.w[sel]
                pts = sel[0]
                R[n], tr = nd.kabsch(Y[0][pts], Y[t][pts], w)
                p[n] = R[n] @ m.g[n] + tr  # where the node's local rigid motion puts the node
            e = np.einsum("eij,ej->ei", R[j], m.g[k] - m.g[j]) + p[j] - p[k]
            rel.append((np.linalg.norm(e, axis=1) / L).mean())
        out[(ep, K)] = float(np.mean(rel))
        print(f"session {ep} K={K}: data-derived node frames, mean edge residual / edge length = {out[(ep, K)]:.3f}", flush=True)
summary = {f"K{K}": dict(mean=float(np.mean([out[(e, K)] for e in range(10)])), per_session=[out[(e, K)] for e in range(10)]) for K in (64, 128)}
for K in (64, 128):
    print(f"K={K}: mean over sessions {summary[f'K{K}']['mean']:.3f}")
import json  # noqa: E402
(Path(__file__).resolve().parent.parent / "out" / "true_nonrigidity.json").write_text(json.dumps(summary, indent=1))
