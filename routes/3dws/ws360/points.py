"""Tracked points of a Deform360 session in the grid frame, with their denser version.

The points come from the shared loader (`d360.load_session`); a packed copy per session and the densifying weights are
cached under `paths.CACHE` so that later loads take milliseconds.
"""
import os
from dataclasses import dataclass

import numpy as np

from . import densify, grid, paths

d360 = paths.d360
VERSION = 1  # bump to ignore older cache files


def _atomic_save(path, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    with open(tmp, "wb") as f:
        save(f)
    os.replace(tmp, path)


def load_tracked(obj, ep):
    """(T, N, 3) float32 tracked points in the grid frame (exactly the recorded float32 values, axes permuted)."""
    path = paths.CACHE / "tracked" / f"{obj}_ep{ep}_v{VERSION}.npy"
    if not path.exists():
        pts = grid.to_grid(d360.load_session(obj, ep).points).astype(np.float32)
        _atomic_save(path, lambda f: np.save(f, pts))
    return np.load(path)


def load_densifier(obj, ep, spacing=densify.SPACING, r_max=densify.R_MAX):
    """The session's Densifier, fitted on its frame 0 in the grid frame."""
    path = paths.CACHE / "dense" / f"{obj}_ep{ep}_s{spacing * 1e6:.0f}_r{r_max * 1e6:.0f}_v{VERSION}.npz"
    if not path.exists():
        d = densify.Densifier.fit(load_tracked(obj, ep)[0], spacing=spacing, r_max=r_max)
        _atomic_save(path, d.save)
    return densify.Densifier.load(path)


@dataclass
class SessionPoints:
    obj: str
    ep: int
    tracked: np.ndarray  # (T, N, 3) float32, grid frame
    densifier: densify.Densifier | None  # None: tracked points only

    @classmethod
    def load(cls, obj, ep, dense=True, **kw):
        return cls(obj, ep, load_tracked(obj, ep), load_densifier(obj, ep, **kw) if dense else None)

    def __len__(self):
        return len(self.tracked)

    @property
    def n_tracked(self):
        return self.tracked.shape[1]

    def frame(self, t):
        """Object points of frame t, (n, 3) float32 in the grid frame. Rows [0, n_tracked) are the tracked points in
        their own order; the rest are the added points whose tetrahedron is not stretched in this frame."""
        p = self.tracked[t]
        if self.densifier is None:
            return p
        return self.densifier.apply(p)[self.densifier.alive(p)]
