"""B3 pivot + falloff: a rigid body pose that pivots about the grasp, plus B2's falloff on the grasped patch.

Phase 1 found that the grasped patch follows the fingertip 1:1 while the centroid moves only 23-60% as
far, and the bear turns 13-46 degrees: it pivots about the grasp. B3 gives the body a rigid pose
T(t) = (R(t), centroid c(t)) and adds B2's falloff on top:

    x_i(t) = T(t) x_i(0) + sum over grasps a of F_a,i(t)
    c(t)   = c(0) + alpha * (fingertip displacement since each grasp started, summed; frozen after release)
    R(t)   = the rotation that turns each held grasp's direction from the centroid onto the current
             direction from the centroid to its fingertip, with its angle scaled by gamma (one arm: the
             smallest such rotation; two arms: the least-squares rotation of both directions)
    F_a(t) = w_a * (tip_a(t) - T(t) g_a) while held, with g_a the grasped point (the fingertip at grasp
             start, in frame-0 body coordinates) and w_a = exp(-d^2 / 2 sigma^2) from the predicted
             points at grasp start; after release it is frozen and scaled by beta (as in B2)

The body keeps its last pose after release. With alpha = gamma = 0 the body never moves and B3 is B2
exactly. It is a hand-built pose-space deformable state: one rigid frame plus a skinning weight per
grasp. Parameters alpha, gamma, sigma, beta and the release threshold (grasp.RELEASE_FRACS) are fit on
the training sessions (window-mean M1) by coordinate descent over two grids. Uses only model_inputs.
"""
import numpy as np
from scipy.spatial.transform import Rotation

import d360
import metrics

from .grasp import RELEASE_FRACS, grasps, tip_shift
from .grasp_falloff import BETAS, FIT_POINTS, SIGMAS

ALPHAS = tuple(round(a, 1) for a in np.linspace(0, 0.8, 9))
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
PARALLEL = np.sin(np.radians(15))  # two grasp directions within 15 degrees of (anti)parallel only fix a line


def scaled(R, gamma):
    """Rotations (n, 3, 3) with their angles multiplied by gamma (about the same axes)."""
    if gamma == 1.0:
        return R
    return Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec() * gamma).as_matrix()


def turn(u, v):
    """(n, 3, 3): the smallest rotations taking direction u (3,) onto each direction v (n, 3)."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    axis = np.cross(u, v)
    angle = np.arctan2(np.linalg.norm(axis, axis=1), v @ u)
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    return Rotation.from_rotvec(np.where(norm > 1e-12, axis / np.maximum(norm, 1e-12), 0.0) * angle[:, None]).as_matrix()


def fit_rotation(U, V):
    """(n, 3, 3): least-squares rotations taking source directions U (k, 3) onto targets V (n, k, 3)."""
    H = np.einsum("ki,nkj->nij", U, V)
    W, _, Zt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("nji,nkj->nik", Zt, W)))  # reflection guard
    D = np.zeros((len(V), 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    return np.einsum("nji,njk,nlk->nil", Zt, D, W)  # Z D W^T


def body(grip, c0, gr, alpha, gamma):
    """Rigid body pose per frame: rotations R (T, 3, 3) about the centroid and centroid positions c (T, 3)."""
    T = len(grip.tips)
    c = c0 + alpha * sum((tip_shift(grip, a, s, e) for a, s, e in gr), np.zeros((T, 3)))
    R = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
    if gamma == 0.0 or not gr:
        return R, c
    bounds = sorted({0, T} | {s for _, s, _ in gr} | {min(e + 1, T) for _, _, e in gr})
    for b, b2 in zip(bounds[:-1], bounds[1:]):
        held = [(a, s) for a, s, e in gr if s <= b and e >= b2 - 1]
        Rb = R[b - 1] if b > 0 else np.eye(3)
        if not held:
            R[b:b2] = Rb
            continue
        ref = [b - 1 if s < b else b for _, s in held]  # continuing grasps from the previous frame, new ones from their start
        U = np.array([grip.tips[r, a] - c[r] for (a, _), r in zip(held, ref)])
        V = np.stack([grip.tips[b:b2, a] - c[b:b2] for a, _ in held], 1)  # (n, k, 3)
        if len(held) == 1:
            Ri = turn(U[0], V[:, 0])
        elif np.linalg.norm(np.cross(*U[:2])) < PARALLEL * np.prod(np.linalg.norm(U[:2], axis=1)):
            sign = 1.0 if U[0] @ U[1] >= 0 else -1.0  # (anti)parallel grasp directions only fix the line through them
            Ri = turn(U[0] + sign * U[1], V[:, 0] + sign * V[:, 1])
        else:
            Ri = fit_rotation(U, V)
        R[b:b2] = scaled(Ri, gamma) @ Rb
    return R, c


class PivotFalloff:
    name, label, oracle = "pivot_falloff", "B3 pivot + falloff", False

    def __init__(self, alpha=0.0, gamma=0.0, sigma=0.05, beta=1.0, release=None):
        self.alpha, self.gamma, self.sigma, self.beta, self.release = alpha, gamma, sigma, beta, release

    def _rollout(self, X0, c0, grip, gr, pose=None):
        """Rollout of points X0 (n, 3) for the given grasps; `pose` = body(...) if already computed."""
        R, c = pose if pose is not None else body(grip, c0, gr, self.alpha, self.gamma)
        X = np.matmul(X0 - c0, R.transpose(0, 2, 1)) + c[:, None]  # body motion: R(t) (x - c0) + c(t)
        for a, s, e in gr:
            g0 = R[s].T @ (grip.tips[s, a] - c[s]) + c0  # grasped point in frame-0 body coordinates
            w = np.exp(-((X[s] - grip.tips[s, a]) ** 2).sum(1) / (2 * self.sigma**2))  # predicted points at grasp start
            gap = grip.tips[:, a] - (R @ (g0 - c0) + c)  # (T, 3): fingertip minus the body-moved grasped point
            gap[:s] = 0.0
            gap[e + 1 :] = self.beta * gap[e]
            X += w[None, :, None] * gap[:, None, :]
        return X

    def rollout(self, start, grip):
        P0 = start.points
        return self._rollout(P0, P0.mean(0), grip, grasps(grip, P0, release=self.release))

    def fit(self, train):
        rng = np.random.default_rng(0)
        data = []
        for s in train:
            start, grip = d360.model_inputs(s)
            P0 = start.points
            sub = rng.choice(len(P0), min(FIT_POINTS, len(P0)), replace=False)  # points move independently given the pose
            gr = {f: grasps(grip, P0, release=f) for f in RELEASE_FRACS}
            data.append((P0[sub], P0.mean(0), grip, gr, s.points[:, sub], metrics.window(s.events, len(s.points))[0]))
        poses, memo = {}, {}  # release thresholds that give the same grasps share poses and losses

        def loss(alpha, gamma, sigma, beta, f):
            self.alpha, self.gamma, self.sigma, self.beta, self.release = alpha, gamma, sigma, beta, f
            out = []
            for i, (X0, c0, grip, gr, P, w0) in enumerate(data):
                key = (i, alpha, gamma, tuple(gr[f]))
                if key + (sigma, beta) not in memo:
                    if key not in poses:
                        poses[key] = body(grip, c0, gr[f], alpha, gamma)
                    memo[key + (sigma, beta)] = metrics.point_error(self._rollout(X0, c0, grip, gr[f], poses[key]), P)[w0:].mean()
                out.append(memo[key + (sigma, beta)])
            return float(np.mean(out))

        best = (0.0, 0.0, 0.06, 0.3, None)  # start: no body motion (B2 with typical sigma, beta)
        seen = {}
        for _ in range(3):  # coordinate descent: body and release, then falloff
            prev = best
            for make in (lambda b: [(al, ga, b[2], b[3], f) for f in RELEASE_FRACS for ga in GAMMAS for al in ALPHAS],
                         lambda b: [(b[0], b[1], sg, bt, b[4]) for sg in SIGMAS for bt in BETAS]):
                grid = make(best)  # built from the latest best, after the previous grid has been searched
                for p in grid:
                    if p not in seen:
                        seen[p] = loss(*p)
                best = min(grid, key=lambda p: seen[p])  # first minimum: ties keep the simpler setting
            if best == prev:
                break
        self.alpha, self.gamma, self.sigma, self.beta, self.release = best
        self.fit_info = dict(train_m1_cm=seen[best] * 100, evaluated=len(seen),
                             on_grid_edge=best[0] == ALPHAS[-1] or best[1] == GAMMAS[-1] or best[2] in (SIGMAS[0], SIGMAS[-1]),
                             train_m1_without_body_cm=min(v for p, v in seen.items() if p[0] == 0 and p[1] == 0) * 100)
        return dict(alpha=float(best[0]), gamma=float(best[1]), sigma=float(best[2]), beta=float(best[3]), release=best[4])
