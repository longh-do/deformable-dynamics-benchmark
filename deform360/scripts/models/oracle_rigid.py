"""B1* oracle rigid (a ceiling, not a predictor): the best rigid transform of P[0] onto the true
points at each frame (Kabsch, least squares). It reads the ground truth after frame 0, which the
benchmark forbids for real models; its error is the part of the motion no rigid state can express.
"""
import numpy as np


def kabsch(X, Y):
    """Proper rotation R and translation t minimising sum_i |R x_i + t - y_i|^2."""
    cx, cy = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - cx).T @ (Y - cy))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cy - R @ cx


class OracleRigid:
    name, label, oracle = "oracle_rigid", "B1* oracle rigid (ceiling)", True

    def fit(self, train):
        return {}

    def rollout(self, start, grip, truth):
        X = start.points
        out = np.empty((len(truth),) + X.shape)
        for t in range(len(truth)):
            R, tr = kabsch(X, truth[t])
            out[t] = X @ R.T + tr
        return out
