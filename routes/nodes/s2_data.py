"""Stage 2 data: the node state used by the predictor, and the model-visible inputs, per session.

State (6 + 3K numbers per frame): the object's rigid pose (R_t, t_t), relative to frame 0, plus K node
displacements u_k(t) in the object's frame-0 (body) coordinates. Points decode as

    x_i(t) = R_t (x_i(0) + sum_k w_ik u_k(t)) + t_t          (nodes.NodeModel weights, fixed at frame 0)

Training targets come from the oracle fit of each TRAINING session (stage 1): (R_t, t_t) = Kabsch of all
points onto the truth, u(t) = translation-per-node fit of the truth brought back into the body frame.
At test time only `inputs()` is used (frame-0 points and the gripper trajectory).
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import nodes as nd  # noqa: E402
from models.grasp import GRASP_FRAC  # noqa: E402  (deform360/scripts/models, read-only)

K_DEFAULT, SIGMA_DEFAULT = 64, 0.5


@dataclass
class Inputs:
    """What a model may see: frame-0 points, nodes/weights built from them, the gripper trajectory."""
    ep: int
    P0: np.ndarray  # (N, 3)
    model: nd.NodeModel
    tips: np.ndarray  # (T, A, 3)
    rots: np.ndarray  # (T, A, 3, 3)
    openings: np.ndarray  # (T, A)
    closed: np.ndarray  # (T, A) bool, opening nearer the closed than the open level (worker 1's grasp rule)
    table_y: float
    fps: int


def inputs(s, K=K_DEFAULT, sigma=SIGMA_DEFAULT, nodes=None):
    start, grip = C.d360.model_inputs(s)
    m = nd.NodeModel(start.points, K, sigma_scale=sigma, nodes=nodes)
    closed = C.metrics.closed_per_arm(grip.openings, GRASP_FRAC)
    return Inputs(s.ep, start.points, m, grip.tips, grip.rots, grip.openings, closed, start.table_y, grip.fps)


def oracle_state(m, Y):
    """Oracle (R, t, U) for true points Y (T, N, 3): Kabsch of all points, then the exact
    translation-per-node fit in the body frame. Reads the truth: training targets / ceilings only."""
    T = len(Y)
    R = np.empty((T, 3, 3))
    t = np.empty((T, 3))
    for f in range(T):
        R[f], t[f] = nd.kabsch(m.P0, Y[f])
    Yb = np.einsum("tni,tij->tnj", Y - t[:, None, :], R)  # R^T (y - t), row form
    U = m.fit_translation(Yb)
    return R, t, U


def decode(m, R, t, U):
    """Points (T, N, 3) from rigid poses (T, 3, 3), (T, 3) and body-frame node displacements (T, K, 3)."""
    Xb = m.P0[None] + np.einsum("nk,tki->tni", m.W, U)
    return np.einsum("tij,tnj->tni", R, Xb) + t[:, None, :]
