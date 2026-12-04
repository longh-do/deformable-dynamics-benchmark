"""Stage 1, task 1.3: how many independent numbers? Linear modes of the node state, learned on the
training sessions of a fold and tested on the held-out session (oracle fit of the coefficients:
a ceiling for any predictor that outputs rigid pose + m mode coefficients).

Per session: K template nodes carried onto its P[0] (register.carry_nodes, template = session 0's
P[0]), weights from its own P[0]. Per frame: best rigid motion of all points (Kabsch), then the
translation-per-node fit of the points in the body frame -> node displacements (K, 3), rotated
into the template frame. Modes = right singular vectors of the training frames' stacked node
displacements (uncentred: zero = the session's frame-0 shape). Test: per frame, fit 6 rigid numbers
and m mode coefficients to the true points (alternating Kabsch / linear least squares, warm-started).

Reported per test session and m: window-mean M1, M7 top 5% / other 95%; also the same with modes
learned on the test session itself ("self", how compact that session's motion is) and the share of
node-displacement energy the m training modes capture on the test session.

Usage: .venv/bin/python -I stage1_modes.py --K 64 [--procs 10]   ->  out/stage1_modes_K<K>.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_LIST = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384]


def prepare(args):
    """Per session: carried nodes, node model, rigid motion per frame, body-frame node displacements."""
    ep, K, template, sigma = args
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import numpy as np

    import common as C
    import nodes as nd
    import register as rg

    s = C.load(ep)
    Y = s.points
    P0 = Y[0]
    reg = rg.carry_nodes(template, P0, K)
    idx = dedupe(reg["idx"], reg["template_idx"], template, reg, P0)
    m = nd.NodeModel(P0, K, nodes=idx, sigma_scale=sigma)
    Rt = np.empty((len(Y), 3, 3))
    tt = np.empty((len(Y), 3))
    for t in range(len(Y)):
        Rt[t], tt[t] = nd.kabsch(P0, Y[t])
    Yb = np.einsum("tni,tij->tnj", Y - tt[:, None, :], Rt)  # body frame: R_t^T (y - t_t)
    D = m.fit_translation(Yb)  # (T, K, 3) node displacements in the session's frame-0 coordinates
    D_tmpl = D @ reg["R"]  # rows: R_s^T d (template frame)
    return dict(ep=ep, D_tmpl=D_tmpl, R_s=reg["R"], idx=idx, sigma=sigma, chamfer=reg["chamfer_cm"],
                snap_cm=float(reg["node_snap_cm"].mean()))


def dedupe(idx, tidx, template, reg, P0):
    """Make carried node indices unique (two template nodes may snap to one point)."""
    import numpy as np
    from scipy.spatial import cKDTree
    idx = np.array(idx)
    if len(set(idx.tolist())) == len(idx):
        return idx
    tree = cKDTree(P0)
    used = set()
    out = []
    target = P0[idx]
    for k in range(len(idx)):
        _, cand = tree.query(target[k], k=16)
        c = next(int(c) for c in cand if int(c) not in used)
        used.add(c)
        out.append(c)
    return np.array(out)


def fit_modes(m, Y, U, iters=50):
    """Per frame: rigid (R, t) and coefficients a minimising |R (X0 + B a) + t - Y|^2, where the point
    basis B = W U (U: (K, 3, n) node displacement modes in this session's frame). Returns points."""
    import numpy as np

    import nodes as nd
    X0 = m.P0
    n = U.shape[2]
    B = np.einsum("nk,kim->nim", m.W, U).reshape(-1, n) if n else np.zeros((3 * len(X0), 0))
    Bp = np.linalg.pinv(B) if n else None
    out = np.empty_like(Y)
    a = np.zeros(n)
    for t in range(len(Y)):
        for _ in range(iters):
            Xd = X0 + (B @ a).reshape(-1, 3)
            R, tr = nd.kabsch(Xd, Y[t])
            if not n:
                break
            an = Bp @ (((Y[t] - tr) @ R) - X0).ravel()
            done = np.abs(an - a).max() < 1e-7
            a = an
            if done:
                break
        Xd = X0 + (B @ a).reshape(-1, 3)
        R, tr = nd.kabsch(Xd, Y[t])
        out[t] = Xd @ R.T + tr
    return out


def evaluate(args):
    """Test session `ep` with modes V (3K, M) learned elsewhere; returns rows per m."""
    ep, K, prep, V, label, m_list = args
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import numpy as np

    import common as C
    import nodes as nd

    s = C.load(ep)
    Y = s.points
    m = nd.NodeModel(Y[0], K, nodes=prep["idx"], sigma_scale=prep["sigma"])
    D = prep["D_tmpl"].reshape(len(Y), -1)  # test session's own node displacements (template frame)
    w0 = C.window_start(s)
    rows = []
    for mm in m_list:
        if mm > V.shape[1]:
            continue
        U = V[:, :mm].reshape(K, 3, mm)
        U = np.einsum("ij,kjm->kim", prep["R_s"], U)  # template frame -> this session's frame
        X = fit_modes(m, Y, U)
        sc = C.scores(X, s)
        Dw = D[w0:]
        cap = float(((Dw @ V[:, :mm]) ** 2).sum() / max((Dw**2).sum(), 1e-30)) if mm else 0.0
        rows.append(dict(test=ep, modes=label, m=mm, n_state=6 + mm, energy_captured=cap,
                         **{k: v for k, v in sc.items() if k != "m1_frames"}))
        print(f"test s{ep} [{label}] m={mm:3d}: M1 {sc['m1']:.3f} top5 {sc['m7_top']:.3f} rest {sc['m7_rest']:.3f} cm, "
              f"energy captured {cap:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--template", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=1.0, help="weights: sigma = this x covering radius")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import numpy as np

    import common as C
    t0 = time.time()
    template = C.load(a.template).points[0]
    eps = list(range(10))
    ctx = get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        preps = {p["ep"]: p for p in pool.map(prepare, [(e, a.K, template, a.sigma) for e in eps])}
    print(f"prepared {len(preps)} sessions ({time.time() - t0:.0f} s); registration chamfer (cm): "
          + ", ".join(f"s{e} {preps[e]['chamfer']['nonrigid']:.2f}" for e in eps), flush=True)

    def modes(train):
        A = np.concatenate([preps[e]["D_tmpl"].reshape(len(preps[e]["D_tmpl"]), -1) for e in train])
        _, S, Vt = np.linalg.svd(A, full_matrices=False)
        return Vt.T, (S**2).cumsum() / (S**2).sum()

    jobs, spectra = [], {}
    for mode, group in C.MODES.items():
        for k in group:
            train = [e for e in group if e != k]
            V, ev = modes(train)
            spectra[f"{mode}_test{k}"] = ev.tolist()
            jobs.append((k, a.K, preps[k], V, f"{mode} train {train}", M_LIST))
            Vs, _ = modes([k])
            jobs.append((k, a.K, preps[k], Vs, "self", M_LIST))
    V1, ev1 = modes(C.MODES["onearm"])
    spectra["onearm_all"] = ev1.tolist()
    for k in C.MODES["twoarm"]:
        jobs.append((k, a.K, preps[k], V1, "onearm modes -> twoarm", M_LIST))
    with ctx.Pool(a.procs) as pool:
        rows = [r for rs in pool.map(evaluate, jobs) for r in rs]
    out = HERE / "out" / f"stage1_modes_K{a.K}{a.tag}.json"
    out.write_text(json.dumps(dict(K=a.K, template=a.template, sigma=a.sigma, rows=rows, spectra=spectra,
                                   registration={e: dict(chamfer_cm=preps[e]["chamfer"], snap_cm=preps[e]["snap_cm"]) for e in eps},
                                   wall_s=time.time() - t0), indent=0, default=float))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
