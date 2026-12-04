"""B1 rigid-follow: a rigid-state model in the spirit of World Simulator v0.

While a gripper holds the object (see grasp.grasps), the whole object translates by
alpha * (fingertip displacement since the grasp started), summed over arms; after release it keeps
its last pose. alpha is fit by least squares on the training sessions, for each candidate release
threshold (grasp.RELEASE_FRACS); the threshold with the lowest training window-mean M1 is kept.
"""
import numpy as np

import d360
import metrics

from .grasp import RELEASE_FRACS, grasps, tip_shift


class RigidFollow:
    name, label, oracle = "rigid_follow", "B1 rigid-follow", False

    def __init__(self, alpha=1.0, release=None):
        self.alpha, self.release = alpha, release

    def held_shift(self, start, grip):
        """(T, 3) fingertip displacement while held, summed over grasps (alpha = 1 translation)."""
        D = np.zeros((len(grip.tips), 3))
        for a, s, e in grasps(grip, start.points, release=self.release):
            D += tip_shift(grip, a, s, e)
        return D

    def fit(self, train):
        # min_alpha sum_sessions sum_t mean_i |P0_i + alpha D(t) - P_i(t)|^2 has the closed form
        # alpha = sum D(t) . dc(t) / sum |D(t)|^2, with dc(t) the true centroid shift since frame 0
        inputs = [(d360.model_inputs(s), s, metrics.window(s.events, len(s.points))[0]) for s in train]
        loss, alpha = {}, {}
        for f in RELEASE_FRACS:
            self.release = f
            num = den = 0.0
            Ds = []
            for (start, grip), s, _ in inputs:
                Ds.append(self.held_shift(start, grip))
                dc = s.points.mean(1) - s.points[0].mean(0)
                num += (Ds[-1] * dc).sum()
                den += (Ds[-1] * Ds[-1]).sum()
            alpha[f] = float(num / den) if den > 0 else 0.0
            loss[f] = float(np.mean([metrics.point_error(s.points[0] + alpha[f] * D[:, None], s.points)[w0:].mean()
                                     for ((_, _), s, w0), D in zip(inputs, Ds)]))
        self.release = min(loss, key=loss.get)  # first minimum: ties keep the more conservative rule
        self.alpha = alpha[self.release]
        self.fit_info = dict(train_m1_cm=loss[self.release] * 100, loss_by_release_cm={str(f): v * 100 for f, v in loss.items()})
        return dict(alpha=self.alpha, release=self.release)

    def rollout(self, start, grip):
        return start.points[None] + self.alpha * self.held_shift(start, grip)[:, None, :]
