"""Real-versus-predicted Gaussian video for one held-out session.

Left: the dataset's own Gaussians for each frame (splat_t.ply, the real bear). Right: the frame-0
Gaussians carried by this route's fitted anchors (open loop from frame 0 and the gripper only), the
way the company's cloth/rope demo moves its Gaussians. Same camera and renderer (splats.py). The anchor
trajectory is re-simulated from the saved fit and checked against the saved prediction file.

Usage: .venv/bin/python -I viz_splats.py --session 4 --variant full [--views 2]
Writes out/splats_s<k>_<variant>.mp4 and a still at the peak frame.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body as B  # noqa: E402
import model as M  # noqa: E402
import splats as SP  # noqa: E402
import d360  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, default=4)
    ap.add_argument("--variant", default="full")
    ap.add_argument("--W", type=int, default=520)
    ap.add_argument("--H", type=int, default=390)
    args = ap.parse_args()
    k, v = args.session, args.variant
    mode = "onearm" if k < 5 else "twoarm"
    s = d360.load_session("163-bear", k)
    start, grip = d360.model_inputs(s)
    fit = json.loads((HERE / "fits" / v / f"{mode}_test{k}.json").read_text())
    cfg = M.Config(**{f: fit["config"][f] for f in ("K", "radius_factor", "min_degree", "skin_m", "skin_reg", "attach_min",
                                                     "creep", "push")})
    prep = M.prepare(start, grip, cfg)
    q, pts, ok, _ = M.simulate(prep, fit["params"], cfg)
    saved = np.load(HERE / "pred" / v / f"{mode}_test{k}.npz")["points"]
    dev = np.abs(pts - saved).max()
    assert dev < 1e-5, f"re-simulated rollout differs from the saved prediction by {dev} m"
    arc = SP.SplatArchive(k)
    g0 = arc.load(0)
    b = prep.body
    Sg, cg = B.skin(g0["mean"], b.X, b.edges, b.solid, m=cfg.skin_m, reg=cfg.skin_reg)
    I, W = SP.anchor_weights(g0["mean"], b.X, b.solid, m=cfg.skin_m)
    nb, Minv = B.frame_coeffs(b.X, b.edges, cfg.skin_reg)
    P = s.points
    lo, hi = P.min((0, 1)), P.max((0, 1))
    lo[1] = min(lo[1], grip.tips[:, :, 1].min())
    cams = [SP.Camera((lo + hi) / 2, np.linalg.norm(hi - lo) * 0.62, azim=-30, elev=35, W=args.W, H=args.H),
            SP.Camera((lo + hi) / 2, np.linalg.norm(hi - lo) * 0.62, azim=60, elev=20, W=args.W, H=args.H)]
    out = HERE / "out" / f"splats_s{k}_{v}.mp4"
    Wt, Ht = 2 * args.W, 2 * args.H + 40
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wt}x{Ht}",
                           "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                          stdin=subprocess.PIPE)
    peak = s.events["peak"]
    err = np.linalg.norm(pts - P, axis=-1).mean(1)
    for t in range(len(P)):
        real = arc.load(t)
        # predicted Gaussians at frame t
        F = np.repeat(np.eye(3)[None], len(b.X), 0)
        for a in range(len(b.X)):
            D = b.X[nb[a]] - b.X[a]
            F[a] += (q[t, nb[a]] - q[t, a] - D).T @ D @ Minv[a]
        Fp = np.einsum("pk,pkij->pij", W, F[I])
        mean = Sg @ q[t] + cg
        cov = np.einsum("pij,pjk,plk->pil", Fp, g0["cov"], Fp)
        canvas = Image.new("RGB", (Wt, Ht), (245, 245, 240))
        for r, cam in enumerate(cams):
            for c, (m_, C_, rgb, al) in enumerate(((real["mean"], real["cov"], real["rgb"], real["alpha"]),
                                                    (mean, cov, g0["rgb"], g0["alpha"]))):
                img = cam.render(m_, C_, rgb, al)
                canvas.paste(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), (c * args.W, 40 + r * args.H))
        d = ImageDraw.Draw(canvas)
        d.text((10, 4), f"163-bear session {k} ({mode}) t = {t / 30:5.2f} s   left: real (dataset Gaussians)   "
                        f"right: predicted by the fitted springs ({v}), open loop from frame 0", fill=(20, 40, 40))
        d.text((10, 20), f"mean tracked-point error now {err[t] * 100:.1f} cm", fill=(20, 40, 40))
        ff.stdin.write(np.asarray(canvas).tobytes())
        if t == peak:
            canvas.save(out.with_name(out.stem + "_peak.png"))
    ff.stdin.close()
    ff.wait()
    print(out)


if __name__ == "__main__":
    main()
