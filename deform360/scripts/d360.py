"""Loaders for Deform360 processed episodes.

robot.npy is a pickled dict; it is read with an unpickler that only allows
NumPy array/dtype reconstruction, so a tampered file cannot run code.

load_session() returns one session aligned to tracked-point frames; model_inputs()
splits it into what a model may see at test time (PLAN.md section 4).
"""
import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.lib.format as npformat
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"

SHIFT = 2  # tracked-point frame t matches gripper-log frame t + SHIFT (fit on one-arm bear sessions)
TIP = np.array([0.0068, 0.1918, -0.0025])  # fingertip point in the gripper's local frame, metres
CONTACT_M = 0.015  # fingertips within 1.5 cm of the surface counts as touching (same as inspect_episodes)
MOVE_M = 0.003  # object "moving" once its 95th-percentile point has moved 3 mm (same as inspect_episodes)
TABLE_Y = -0.012  # table plane y = TABLE_Y; up is +y, gravity is -y (NOTES.md)

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if name == "_reconstruct":
            from numpy._core.multiarray import _reconstruct
            return _reconstruct
        return getattr(np, name)


def load_robot(ep_dir):
    with open(Path(ep_dir) / "robot" / "robot.npy", "rb") as f:
        version = npformat.read_magic(f)
        read = npformat.read_array_header_1_0 if version == (1, 0) else npformat.read_array_header_2_0
        read(f)
        obj = _NumpyOnly(io.BytesIO(f.read())).load()
    return obj.item() if isinstance(obj, np.ndarray) and obj.shape == () else obj


def episode_dir(obj, ep):
    return DATA / obj / f"episode_{ep}"


def load_meta(ep_dir):
    ep_dir = Path(ep_dir)
    meta = json.loads((ep_dir / "metadata.json").read_text())
    split = json.loads((ep_dir / "split.json").read_text())
    return meta, split


def load_points(ep_dir):
    """Tracked points per frame: list of dicts with pts, vels, visibility (n_points x n_cams)."""
    files = sorted((Path(ep_dir) / "pcd_clean").glob("*.npz"))
    out = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        out.append({"pts": z["pts"], "vels": z["vels"], "vis": z["visibility_matrix"]})
    return out


@dataclass
class Session:
    """One recording session, everything aligned to tracked-point frames (gripper log shifted by SHIFT)."""
    obj: str
    ep: int
    points: np.ndarray  # (T, N, 3) tracked points, metres; N differs between sessions
    tips: np.ndarray  # (T, A, 3) fingertip positions per arm (A = 1 or 2)
    rots: np.ndarray  # (T, A, 3, 3) gripper rotations
    openings: np.ndarray  # (T, A) gripper openings (units unclear, only relative levels used)
    bimanual: bool
    fps: int
    events: dict  # near, moves, peak, release: frame indices from ground truth (None if not found)


@dataclass
class StartState:
    """What a model may see of the object: frame 0 only."""
    points: np.ndarray  # (N, 3) tracked points at frame 0
    table_y: float  # table plane y = table_y
    up: np.ndarray  # unit up vector; gravity points along -up


@dataclass
class GripperTrajectory:
    """The full gripper trajectory of the session, aligned to point frames."""
    tips: np.ndarray  # (T, A, 3)
    rots: np.ndarray  # (T, A, 3, 3)
    openings: np.ndarray  # (T, A)
    fps: int


def first(mask, start=0):
    idx = np.where(mask[start:])[0]
    return int(idx[0]) + start if len(idx) else None


def events(P, tips):
    """near / moves / peak / release frames, same definitions as inspect_episodes.py."""
    dist = np.stack([cKDTree(P[t]).query(tips[t])[0] for t in range(len(P))])  # (T, arms)
    p95 = np.percentile(np.linalg.norm(P - P[0], axis=2), 95, axis=1)
    peak = int(np.argmax(p95))
    return dict(
        near=first(dist.min(1) < CONTACT_M),
        moves=first(p95 > MOVE_M),
        peak=peak,
        # after the peak, the first frame where every gripper is back beyond 2x contact range
        release=first(dist.min(1) > 2 * CONTACT_M, peak),
    )


def load_session(obj, ep):
    ep_dir = episode_dir(obj, ep)
    meta, _ = load_meta(ep_dir)
    frames = []
    for f in sorted((ep_dir / "pcd_clean").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            frames.append(z["pts"])
    P = np.stack(frames).astype(np.float64)
    r = load_robot(ep_dir)
    T, O = np.asarray(r["T_worlds"], dtype=np.float64), np.asarray(r["openings"], dtype=np.float64)
    if not r["bimanual"]:
        T, O = T[:, None], O[:, None]
    n = len(P)
    T, O = T[SHIFT : SHIFT + n], O[SHIFT : SHIFT + n]
    if len(T) != n:
        raise ValueError(f"{obj} session {ep}: gripper log too short for {n} point frames")
    rots = T[..., :3, :3]
    tips = np.einsum("tgij,j->tgi", rots, TIP) + T[..., :3, 3]
    return Session(obj, ep, P, tips, rots, O, bool(r["bimanual"]), int(meta["fps"]), events(P, tips))


def model_inputs(s):
    """Split a session into what a model may see at test time: frame-0 state and the gripper trajectory."""
    start = StartState(points=s.points[0].copy(), table_y=TABLE_Y, up=np.array([0.0, 1.0, 0.0]))
    grip = GripperTrajectory(tips=s.tips.copy(), rots=s.rots.copy(), openings=s.openings.copy(), fps=s.fps)
    return start, grip


# Control inputs (../routes/SCORING.md section 4), shared so that every route uses the same ones.
MODES = {"onearm": [0, 1, 2, 3, 4], "twoarm": [5, 6, 7, 8, 9]}  # bear sessions by number of arms


def swap_partner(ep):
    """C2: the session whose gripper trajectory drives the wrong-gripper control of test session `ep`:
    the next session of the same mode (0->1 ... 4->0, 5->6 ... 9->5)."""
    eps = next(v for v in MODES.values() if ep in v)
    return eps[(eps.index(ep) + 1) % len(eps)]


def swapped_gripper(s, other):
    """C2 wrong gripper: session `other`'s trajectory, cut to the length of session `s` or padded by
    holding its last pose. Roll out s's start state under it and score against s's truth."""
    g = model_inputs(other)[1]
    idx = np.minimum(np.arange(len(s.points)), len(g.tips) - 1)
    return GripperTrajectory(tips=g.tips[idx], rots=g.rots[idx], openings=g.openings[idx], fps=g.fps)


def idle_gripper(s):
    """C3 idle gripper: session `s`'s gripper held at its frame-0 pose (and opening) for the whole session."""
    g = model_inputs(s)[1]
    idx = np.zeros(len(s.points), dtype=int)
    return GripperTrajectory(tips=g.tips[idx], rots=g.rots[idx], openings=g.openings[idx], fps=g.fps)
