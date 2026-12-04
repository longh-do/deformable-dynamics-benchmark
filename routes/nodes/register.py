"""Frame-0 correspondence between sessions (tracked points never correspond across sessions).

Used by the modes experiment (stage 1, task 1.3): node k must sit on the same part of the bear in
every session, so the template's nodes are carried onto each session's P[0]:
  1. rigid: trimmed point-to-point ICP from 12 yaw angles about the up axis (+y); best by Chamfer;
  2. non-rigid: ICP with an embedded-deformation node model on the template (nodes.NodeModel,
     rotation + translation per node, as-rigid-as-possible term relaxed in stages), source point ->
     nearest target point correspondences, trimmed;
  3. each template node is moved with the fitted deformation and snapped to the nearest P[0] point.
Only frame-0 points are used, which every model may see.
"""
import numpy as np
from scipy.spatial import cKDTree

import nodes as nd


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def chamfer(A, B):
    """Symmetric mean nearest-neighbour distance (same definition as metrics.chamfer), metres."""
    return 0.5 * (cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean())


def rigid_icp(src, dst, R, t, iters=60, trim=0.9):
    tree = cKDTree(dst)
    for _ in range(iters):
        d, j = tree.query(src @ R.T + t)
        keep = d <= np.quantile(d, trim)
        Rn, tn = nd.kabsch(src[keep], dst[j[keep]])
        if np.abs(Rn - R).max() < 1e-9 and np.abs(tn - t).max() < 1e-10:
            R, t = Rn, tn
            break
        R, t = Rn, tn
    return R, t


def register_rigid(src, dst, n_yaw=12):
    """Best rigid (R, t) with dst ~ R src + t, over ICP runs started from n_yaw yaw angles."""
    best = None
    for a in np.arange(n_yaw) * 2 * np.pi / n_yaw:
        R0 = rot_y(a)
        R, t = rigid_icp(src, dst, R0, dst.mean(0) - R0 @ src.mean(0))
        c = chamfer(src @ R.T + t, dst)
        if best is None or c < best[2]:
            best = (R, t, c)
    return best


def register_nonrigid(src, dst, R, t, K=64, stages=(10.0, 3.0, 1.0, 0.3), iters=8, trim=0.9):
    """Non-rigid ICP of src onto dst starting from the rigid (R, t). Returns the node model on the
    rigidly placed source, its fitted state, and the deformed source points."""
    X0 = src @ R.T + t
    m = nd.NodeModel(X0, K)
    tree = cKDTree(dst)
    state = np.zeros((K, 6))
    X = X0
    for lam in stages:
        for _ in range(iters):
            d, j = tree.query(X)
            keep = d <= np.quantile(d, trim)
            Y = X.copy()  # trimmed points pull towards where they are (no force)
            Y[keep] = dst[j[keep]]
            state, _ = m.fit(Y, init=state, arap=lam, max_iter=30, tol=1e-9)
            X = m.points(state)
    return m, state, X


def carry_nodes(template, target, K_nodes, K_reg=64):
    """Template node indices (FPS on the template, K_nodes) carried to indices of `target`.

    Returns dict(idx=target indices (K_nodes,), R, t (rigid template -> target), chamfer before /
    after rigid / after non-rigid (cm), node_shift_cm = distance from each carried node to its
    snapped target point)."""
    R, t, c_rigid = register_rigid(template, target)
    m, state, X = register_nonrigid(template, target, R, t, K=K_reg)
    tidx = nd.fps(template, K_nodes)
    moved = X[tidx]
    d, idx = cKDTree(target).query(moved)
    return dict(idx=idx, R=R, t=t, chamfer_cm=dict(start=chamfer(template, target) * 100, rigid=c_rigid * 100,
                nonrigid=chamfer(X, target) * 100), node_snap_cm=d * 100, template_idx=tidx)
