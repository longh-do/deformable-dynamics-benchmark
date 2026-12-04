"""Stage 1, task 1.1: oracle error vs number of control nodes K (a ceiling: the fits read the truth).

For each session and K, nodes and weights come from the session's own P[0]; then every frame's node
state is fitted to the true points by least squares (translation per node: exact; rotation +
translation per node: Newton-LM, warm-started from the previous frame). Scores are this route's
identity metrics (common.scores: window-mean M1, M7 top 5% / other 95%, M4) in cm.

Usage (from routes/nodes/):
  .venv/bin/python -I stage1.py --tag main                          # all sessions, K = 1..256
  .venv/bin/python -I stage1.py --tag s4 --sessions 4 --K 1,16 --every 2
Writes out/stage1_<tag>.json (and out/states/<tag>/s<k>_K<K>_<variant>.npz with --save-states).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I does not add the script's folder


def interp_frames(Xf, frames, T):
    """Linear interpolation in time of per-frame arrays Xf (len(frames), ...) onto frames 0..T-1."""
    import numpy as np
    t = np.arange(T)
    j = np.clip(np.searchsorted(frames, t, side="right") - 1, 0, len(frames) - 2)
    a = ((t - frames[j]) / (frames[j + 1] - frames[j])).reshape((-1,) + (1,) * (Xf.ndim - 1))
    return (1 - a) * Xf[j] + a * Xf[j + 1]


def run_session(args):
    ep, Ks, variants, knn, sigma, every, arap, save_states, tag = args
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import numpy as np

    import common as C
    import nodes as nd

    s = C.load(ep)
    Y = s.points
    frames = np.arange(0, len(Y), every)
    if frames[-1] != len(Y) - 1:
        frames = np.r_[frames, len(Y) - 1]
    rows = []
    for K in Ks:
        t0 = time.time()
        m = nd.NodeModel(Y[0], K, knn=knn, sigma_scale=sigma)
        t_build = time.time() - t0
        for var in variants:
            t0 = time.time()
            if var == "trans":
                S = m.fit_translation(Y[frames])
                info = {}
            else:
                S, info = m.fit_sequence(Y[frames], arap=arap)
            t_fit = time.time() - t0
            Xf = m.points(S)
            X = Xf if every == 1 else interp_frames(Xf, frames, len(Y))  # every > 1: in-between frames interpolated
            sc = C.scores(X, s)
            if var == "rot" and len(m.edges):  # as-rigid-as-possible residual of the fitted states, window frames
                w0 = C.window_start(s)
                sel = frames >= w0
                Rs = nd.rotvec_to_matrix(S[sel, :, :3])
                j, k = m.edges[:, 0], m.edges[:, 1]
                q = np.einsum("teij,ej->tei", Rs[:, j], m.g[k] - m.g[j])
                e = q + m.g[j] + S[sel][:, j, 3:] - m.g[k] - S[sel][:, k, 3:]
                L = np.linalg.norm(m.g[k] - m.g[j], axis=1)
                info = dict(info, arap_resid_mm=float(np.linalg.norm(e, axis=-1).mean() * 1000),
                            arap_resid_rel=float((np.linalg.norm(e, axis=-1) / L).mean()),
                            rot_spread_deg=float(np.degrees(np.linalg.norm(S[sel, :, :3] - S[sel, :, :3].mean(1, keepdims=True), axis=-1).mean())))
            row = dict(session=ep, K=K, variant=var, n_state=K * (3 if var == "trans" else 6), knn=m.knn, sigma_scale=sigma,
                       sigma_cm=m.sigma * 100, arap=arap if var == "rot" else 0.0, every=every, build_s=t_build, fit_s=t_fit,
                       frames=len(frames), **{k: v for k, v in info.items()}, **sc)
            rows.append(row)
            if save_states:
                d = HERE / "out" / "states" / tag
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"s{ep}_K{K}_{var}.npz", state=S.astype(np.float32), frames=frames, nodes=m.idx,
                                    knn=m.knn, sigma=m.sigma)
            print(f"s{ep} K={K:3d} {var:5s}: M1 {sc['m1']:.3f}  top5 {sc['m7_top']:.3f}  rest {sc['m7_rest']:.3f}  "
                  f"M4 {sc['m4']:.3f} cm  ({t_fit:.1f} s{', ' + str(info) if info else ''})", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sessions", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--K", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--variants", default="trans,rot")
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=1.0, help="sigma = this x covering radius of the node set")
    ap.add_argument("--every", type=int, default=1, help="fit every n-th frame (others interpolated)")
    ap.add_argument("--arap", type=float, default=0.0)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--save-states", action="store_true")
    a = ap.parse_args()
    eps = [int(x) for x in a.sessions.split(",")]
    Ks = [int(x) for x in a.K.split(",")]
    variants = a.variants.split(",")
    jobs = [(e, Ks, variants, a.knn, a.sigma, a.every, a.arap, a.save_states, a.tag) for e in eps]
    t0 = time.time()
    with get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        rows = [r for rs in pool.map(run_session, jobs) for r in rs]
    out = HERE / "out" / f"stage1_{a.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(a), wall_s=time.time() - t0, rows=rows), indent=0))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
