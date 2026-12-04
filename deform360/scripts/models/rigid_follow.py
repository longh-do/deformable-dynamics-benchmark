"""B1 rigid-follow: a rigid-state model in the spirit of World Simulator v0.

While a gripper holds the object (see grasp.grasps), the whole object translates by
alpha * (fingertip displacement since the grasp started), summed over arms; after release it keeps
its last pose. The release threshold is fit to the training sessions' release timing
(grasp.fit_release), then alpha by least squares on the training sessions.
"""
import numpy as np

import d360

from .grasp import fit_release, grasps, tip_shift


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
        # release threshold: fit to the training sessions' release timing (grasp.fit_release); then
        # min_alpha sum_sessions sum_t mean_i |P0_i + alpha D(t) - P_i(t)|^2 has the closed form
        # alpha = sum D(t) . dc(t) / sum |D(t)|^2, with dc(t) the true centroid shift since frame 0
        self.release, timing = fit_release(train)
        num = den = 0.0
        for s in train:
            D = self.held_shift(*d360.model_inputs(s))
            dc = s.points.mean(1) - s.points[0].mean(0)
            num += (D * dc).sum()
            den += (D * D).sum()
        self.alpha = float(num / den) if den > 0 else 0.0
        self.fit_info = dict(release_timing_err_frames={str(f): v for f, v in timing.items()})
        return dict(alpha=self.alpha, release=self.release)

    def rollout(self, start, grip):
        return start.points[None] + self.alpha * self.held_shift(start, grip)[:, None, :]
