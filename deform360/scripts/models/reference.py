"""Reference rows of the scoring ladder (../routes/SCORING.md section 3). Each reads the ground truth
after frame 0, so they are controls and ceilings, not predictors (oracle = True). Frame 0 = P[0].

  oracle_mean_pose  frozen at each point's time-average true position over the scoring window: a bear
                    that never animates but sits in a well-chosen pose (collects position skill, never
                    motion skill)
  oracle_shift      best whole-body shift per frame: the true centroid motion, no rotation, no deformation
  truth_noise1mm    the truth plus 1 mm Gaussian noise per axis (rough measurement ceiling; the tracking
                    noise of the data is about 0.5 mm)
"""
import numpy as np

import d360
import metrics


class _Reference:
    oracle = True

    def fit(self, train):
        return {}


class MeanPose(_Reference):
    name, label = "oracle_mean_pose", "Frozen at the time-average true pose (reads the truth)"

    def rollout(self, start, grip, truth):
        w0 = metrics.window(d360.events(truth, grip.tips), len(truth))[0]
        out = np.repeat(truth[w0:].mean(0)[None], len(truth), axis=0)
        out[0] = start.points
        return out


class BodyShift(_Reference):
    name, label = "oracle_shift", "Best whole-body shift (reads the truth)"

    def rollout(self, start, grip, truth):
        return start.points[None] + (truth.mean(1) - start.points.mean(0))[:, None]


class TruthNoise(_Reference):
    name, label = "truth_noise1mm", "Truth + 1 mm noise (measurement ceiling)"

    def rollout(self, start, grip, truth):
        out = truth + np.random.default_rng(0).normal(0, 0.001, truth.shape)
        out[0] = start.points
        return out
