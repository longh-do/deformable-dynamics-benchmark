"""The voxel grid of the released Deform360 code, and the frame change into it.

Recording frame: metres, y up (deform360/NOTES.md). Grid frame: the code's "packed z-up frame",
p_grid = Y_UP_TO_Z_UP @ p_recording = (x, -z, y). Both constants are copied from the vendor code and
tests/test_grid.py asserts they still match it.
"""
import numpy as np

Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)  # vendor deform360/prepare.py
BOUNDS = ((-0.025, -0.415, -0.1), (0.49, 0.11, 0.28))  # vendor deform360/model.py, metres, grid frame
LATENT = 32  # latent cells per axis
LO, HI = np.array(BOUNDS[0], np.float64), np.array(BOUNDS[1], np.float64)
X_RANGE, Y_RANGE, Z_RANGE = ((BOUNDS[0][i], BOUNDS[1][i]) for i in range(3))


def to_grid(p):
    """Recording frame -> grid frame, (..., 3): Y_UP_TO_Z_UP @ p, written out so that it is exact in any dtype."""
    p = np.asarray(p)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def to_recording(p):
    """Grid frame -> recording frame, (..., 3): the exact inverse of to_grid."""
    p = np.asarray(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def cell_size(n):
    """Edge lengths (x, y, z) in metres of one cell when each axis has n cells."""
    return (HI - LO) / n


def cell_index(p_grid, n):
    """(..., 3) grid-frame points -> integer cell (ix, iy, iz) on an n^3 grid, clamped like the vendor code."""
    return np.clip(np.floor((np.asarray(p_grid, np.float64) - LO) / (HI - LO) * n).astype(np.int64), 0, n - 1)


def inside(p_grid):
    """(..., 3) -> bool (...,): inside the grid bounds."""
    p = np.asarray(p_grid)
    return ((p >= LO) & (p <= HI)).all(-1)


def occupancy(p_grid, n):
    """(N, 3) grid-frame points -> bool (n, n, n) indexed [iz, iy, ix], the vendor code's layout."""
    i = cell_index(p_grid, n)
    occ = np.zeros((n, n, n), bool)
    occ[i[:, 2], i[:, 1], i[:, 0]] = True
    return occ


def cell_counts(p_grid, n):
    """Number of points in each occupied cell of an n^3 grid, (cells,)."""
    i = cell_index(p_grid, n)
    return np.unique((i[:, 2] * n + i[:, 1]) * n + i[:, 0], return_counts=True)[1]
