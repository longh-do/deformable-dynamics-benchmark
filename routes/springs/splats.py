"""Gaussians riding on the anchors, and a small CPU splat renderer for real-versus-predicted videos.

Predicted: the frame-0 Gaussians (splatfacto/splat_0.ply; their centres are the frame-0 tracked
points plus extra ones) move with the anchors exactly like tracked points (body.skin), and each
Gaussian's covariance is mapped by the blend of its anchors' affine frames, Sigma' = F Sigma F^T
(the demo's `maps` does the same for cloth). Real: the dataset's own Gaussians for that frame
(splat_t.ply). Both are rendered by the same orthographic EWA splatter (front-to-back alpha
compositing, colour from the SH DC term), a numba port of the demo page's `SplatView.render` idea.

The splat archives are read in place (deform360 data is read-only); nothing is extracted.
"""
import io
import math
import sys
import tarfile
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "deform360" / "scripts"))
import body as B  # noqa: E402
import d360  # noqa: E402

C0 = 0.28209479177387814  # SH band-0 constant


class SplatArchive:
    def __init__(self, ep):
        self.tf = tarfile.open(d360.episode_dir("163-bear", ep) / "splatfacto.tar")

    def load(self, j):
        from plyfile import PlyData
        v = PlyData.read(io.BytesIO(self.tf.extractfile(f"splatfacto/splat_{j}.ply").read()))["vertex"]
        g = lambda *n: np.stack([np.asarray(v[x], dtype=np.float64) for x in n], 1)
        mean = g("x", "y", "z")
        scale = np.exp(g("scale_0", "scale_1", "scale_2"))
        quat = g("rot_0", "rot_1", "rot_2", "rot_3")  # w, x, y, z
        R = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        cov = np.einsum("nij,nj,nkj->nik", R, scale ** 2, R)
        rgb = np.clip(0.5 + C0 * g("f_dc_0", "f_dc_1", "f_dc_2"), 0, 1)
        alpha = 1 / (1 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
        return dict(mean=mean, cov=cov, rgb=rgb, alpha=alpha)


def anchor_weights(P, X, sol, m=6, power=2.0):
    """The same anchor choice and weights as body.skin: (idx (N, m), w (N, m)), padded with weight 0."""
    tree = cKDTree(X)
    kq = min(len(X), 3 * m)
    dist, idx = tree.query(P, k=kq)
    ins = sol.segment_inside(np.repeat(P, kq, axis=0), X[idx.reshape(-1)], frac=0.9).reshape(len(P), kq)
    ins[:, 0] = True
    I = np.zeros((len(P), m), dtype=np.int64)
    W = np.zeros((len(P), m))
    for p in range(len(P)):
        cand = idx[p][ins[p]][:m]
        w = 1.0 / np.maximum(dist[p][ins[p]][:m], 1e-4) ** power
        I[p, :len(cand)] = cand
        W[p, :len(cand)] = w / w.sum()
    return I, W


def anchor_frames(X, edges, q, reg=0.05):
    """Per-anchor affine frames F_a(t) = I + sum_j (q_j - q_a - d_j) d_j^T Minv_a, (T, n, 3, 3)."""
    nb, Minv = B.frame_coeffs(X, edges, reg)
    T, n = q.shape[:2]
    F = np.repeat(np.eye(3)[None, None], T, 0).repeat(n, 1)
    for a in range(n):
        D = X[nb[a]] - X[a]  # (deg, 3)
        dq = q[:, nb[a]] - q[:, a:a + 1] - D[None]  # (T, deg, 3)
        F[:, a] += np.einsum("tjc,jd,de->tce", dq, D, Minv[a])
    return F


def predicted_gaussians(g0, S, c, I, W, F, q):
    """Gaussians at every frame: centres S @ q + c, covariances F_p Sigma F_p^T with F_p = sum_a w F_a."""
    T = len(q)
    mean = (S @ q.transpose(1, 0, 2).reshape(q.shape[1], -1)).reshape(len(S), T, 3).transpose(1, 0, 2) + c[None]
    Fp = np.einsum("pk,tpkij->tpij", W, F[:, I])  # (T, G, 3, 3)
    cov = np.einsum("tpij,pjk,tplk->tpil", Fp, g0["cov"], Fp)
    return mean, cov


@njit(cache=True)
def _render(px, py, depth, c00, c01, c11, rgb, alpha, W, H, bg):
    order = np.argsort(depth)  # nearest first
    img = np.zeros((H, W, 3))
    acc = np.zeros((H, W))
    for o in range(len(order)):
        i = order[o]
        a, b, d = c00[i], c01[i], c11[i]
        det = a * d - b * b
        if det <= 0:
            continue
        ia, ib, idd = d / det, -b / det, a / det
        rx = int(math.ceil(3.0 * math.sqrt(a)))
        ry = int(math.ceil(3.0 * math.sqrt(d)))
        x0 = max(0, int(px[i]) - rx)
        x1 = min(W - 1, int(px[i]) + rx)
        y0 = max(0, int(py[i]) - ry)
        y1 = min(H - 1, int(py[i]) + ry)
        for y in range(y0, y1 + 1):
            dy = y + 0.5 - py[i]
            for x in range(x0, x1 + 1):
                if acc[y, x] > 0.996:
                    continue
                dx = x + 0.5 - px[i]
                pw = 0.5 * (ia * dx * dx + 2 * ib * dx * dy + idd * dy * dy)
                if pw > 4.5:
                    continue
                al = min(0.99, alpha[i] * math.exp(-pw))
                if al < 0.003:
                    continue
                wgt = (1.0 - acc[y, x]) * al
                for ch in range(3):
                    img[y, x, ch] += wgt * rgb[i, ch]
                acc[y, x] += wgt
    for y in range(H):
        for x in range(W):
            for ch in range(3):
                img[y, x, ch] += (1.0 - acc[y, x]) * bg[ch]
    return img


class Camera:
    """Orthographic camera looking at `centre` from azimuth/elevation (degrees), y up."""

    def __init__(self, centre, extent, azim=-35.0, elev=30.0, W=480, H=360):
        az, el = math.radians(azim), math.radians(elev)
        fwd = -np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])  # view direction
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.R = np.stack([right, up, fwd])  # rows: camera x (right), y (up), z (depth, away)
        self.centre, self.W, self.H = np.asarray(centre, float), W, H
        self.s = 0.9 * min(W, H) / extent  # pixels per metre

    def render(self, mean, cov, rgb, alpha, bg=(0.96, 0.96, 0.94)):
        u = (mean - self.centre) @ self.R.T
        px = self.W / 2 + self.s * u[:, 0]
        py = self.H / 2 - self.s * u[:, 1]
        C = np.einsum("ij,njk,lk->nil", self.R, cov, self.R) * self.s ** 2
        return _render(px, py, u[:, 2], C[:, 0, 0] + 0.3, -C[:, 0, 1], C[:, 1, 1] + 0.3, rgb, alpha, self.W, self.H,
                       np.asarray(bg, float))
