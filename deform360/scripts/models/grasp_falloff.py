"""B2 grasp-falloff: kinematic deformation without physics.

When a grasp starts (see grasp.grasps), every point gets a weight w_i = exp(-d_i^2 / 2 sigma^2),
d_i its distance to that arm's fingertip. While held, points move by w_i * (fingertip displacement
since the grasp started), summed over grasps; after release each grasp's contribution is scaled by
beta and kept. sigma, beta and the release threshold (grasp.RELEASE_FRACS) are fit by grid search on
the training sessions (window-mean M1).
"""
import numpy as np

import d360
import metrics

from .grasp import RELEASE_FRACS, grasps, tip_shift

SIGMAS = (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50, 1.00)  # metres
BETAS = tuple(round(b, 1) for b in np.linspace(0, 1, 11))
FIT_POINTS = 2000  # random points per training session used in the grid search (points move independently)


class GraspFalloff:
    name, label, oracle = "grasp_falloff", "B2 grasp-falloff", False

    def __init__(self, sigma=0.05, beta=1.0, release=None):
        self.sigma, self.beta, self.release = sigma, beta, release

    def _rollout(self, X0, grip, gr):
        """Rollout of points X0 (n, 3) for the given grasps."""
        U = np.zeros((len(grip.tips),) + X0.shape)
        for a, s, e in gr:
            w = np.exp(-((X0 + U[s] - grip.tips[s, a]) ** 2).sum(1) / (2 * self.sigma**2))  # at grasp start
            c = w[None, :, None] * tip_shift(grip, a, s, e)[:, None, :]
            c[e + 1 :] *= self.beta
            U += c
        return X0[None] + U

    def rollout(self, start, grip):
        return self._rollout(start.points, grip, grasps(grip, start.points, release=self.release))

    def fit(self, train):
        rng = np.random.default_rng(0)
        data = []
        for s in train:
            start, grip = d360.model_inputs(s)
            sub = rng.choice(len(start.points), min(FIT_POINTS, len(start.points)), replace=False)
            w0 = metrics.window(s.events, len(s.points))[0]
            data.append((start.points, start.points[sub], grip, s.points[:, sub], w0))
        memo = [{} for _ in data]  # per session: grasps -> {(sigma, beta): loss}; many thresholds give the same grasps
        loss = {}
        for f in RELEASE_FRACS:
            per = []
            for i, (P0, X0, g, P, w0) in enumerate(data):
                gr = tuple(grasps(g, P0, release=f))  # grasps use the full frame-0 surface, exactly as in rollout()
                if gr not in memo[i]:
                    tab = memo[i][gr] = {}
                    for sigma in SIGMAS:
                        for beta in BETAS:
                            self.sigma, self.beta = sigma, beta
                            tab[sigma, beta] = metrics.point_error(self._rollout(X0, g, gr), P)[w0:].mean()
                per.append(memo[i][gr])
            for key in per[0]:
                loss[key + (f,)] = float(np.mean([tab[key] for tab in per]))
        self.sigma, self.beta, self.release = min(loss, key=loss.get)  # first minimum: ties keep the plain release rule
        self.fit_info = dict(
            train_m1_cm=loss[self.sigma, self.beta, self.release] * 100,
            on_grid_edge=self.sigma in (SIGMAS[0], SIGMAS[-1]),
            loss_by_sigma_cm={str(sg): min(v for k, v in loss.items() if k[0] == sg) * 100 for sg in SIGMAS},
            loss_by_release_cm={str(f): min(v for k, v in loss.items() if k[2] == f) * 100 for f in RELEASE_FRACS},
        )
        return dict(sigma=float(self.sigma), beta=float(self.beta), release=self.release)
