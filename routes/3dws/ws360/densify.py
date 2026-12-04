"""Denser object points that keep identity.

The bear's tracked points fill its volume (about 5 mm apart, one point for every two 4 mm cells), so the occupancy of a
frame has holes at the autoencoder's fine levels. Here every added point is a fixed mix of four tracked points:

    dense[t] = W @ P[t]        W sparse, rows sum to 1, four non-zeros per added row, built from frame 0 only

Frame 0 is split into tetrahedra (Delaunay). Tetrahedra whose circumscribed sphere is larger than `R_MAX` span empty
space (between a limb and the body, outside the object) and are left out; the rest is filled with a jittered lattice
of points, each tied to the tetrahedron that holds it by its barycentric weights. So at frame 0 no added point is
further than `R_MAX` from a tracked point, and afterwards an added point moves with its four corners.

Parts that touch at frame 0 and separate later (a paw lifted off the belly) are joined by tetrahedra that then stretch
across the gap; `Densifier.alive` drops the points of a tetrahedron while its longest edge is more than `STRETCH` times
its frame-0 length. The guard is loose on purpose: the bear's stuffing really deforms (the longest edge of a typical
tetrahedron grows by 20 to 65 % at some time in a session), and a tight rule cuts holes into the grasped region while
gaps hardly occur (measured in out/densify_report.md, part 2).

Only frame 0 is used to build W, so this is allowed for a test session too.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay

R_MAX = 0.0075  # largest circumradius of a tetrahedron that counts as inside the object, metres
SPACING = 0.002  # lattice spacing of the added points, metres (about 5 points per 4 mm cell)
JITTER = 0.5  # each lattice point is moved by up to +-JITTER/2 of the spacing, so the lattice has no regular planes
STRETCH = 3.0  # a tetrahedron is dropped while its longest edge exceeds this many times its frame-0 length
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def longest_edge(p, tets):
    """(N, 3) points, (M, 4) tetrahedra -> (M,) longest of the six edges."""
    c = p[tets]
    return np.max([np.linalg.norm(c[:, i] - c[:, j], axis=1) for i, j in PAIRS], 0)


def volumes(p, tets):
    c = p[tets]
    return np.abs(np.einsum("ij,ij->i", c[:, 1] - c[:, 0], np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0]))) / 6


def circumradius(p, tets):
    """(M,) radius of the sphere through the four corners; inf for flat tetrahedra."""
    c = p[tets]
    a = c[:, 1:] - c[:, :1]  # (M, 3, 3) edges from corner 0
    ok = volumes(p, tets) > 1e-13
    r = np.full(len(tets), np.inf)
    centre = np.linalg.solve(a[ok], 0.5 * (a[ok] ** 2).sum(-1)[..., None])[..., 0]
    r[ok] = np.linalg.norm(centre, axis=1)
    return r


@dataclass
class Densifier:
    """Fixed mixing weights for one session. Rows [0, n_tracked) of the dense cloud are the tracked points themselves."""

    n_tracked: int
    tets: np.ndarray  # (M, 4) int32 tetrahedra (indices of tracked points) that hold at least one added point
    tet: np.ndarray  # (S,) int32 tetrahedron of each added point
    bary: np.ndarray  # (S, 4) float32 weights of that tetrahedron's corners, rows sum to 1
    edge0: np.ndarray  # (M,) float32 longest edge of each tetrahedron at frame 0

    @classmethod
    def fit(cls, p0, spacing=SPACING, r_max=R_MAX, jitter=JITTER, seed=0):
        """Build from frame-0 points (N, 3). Deterministic for a given seed."""
        p0 = np.asarray(p0, np.float64)
        tri = Delaunay(p0)
        solid = circumradius(p0, tri.simplices) <= r_max
        lo, hi = p0.min(0), p0.max(0)
        axes = [lo[d] + (np.arange(int(np.ceil((hi[d] - lo[d]) / spacing))) + 0.5) * spacing for d in range(3)]
        lattice = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        lattice = lattice + (np.random.default_rng(seed).random(lattice.shape) - 0.5) * jitter * spacing
        holder = tri.find_simplex(lattice)
        keep = (holder >= 0) & solid[np.maximum(holder, 0)]
        lattice, holder = lattice[keep], holder[keep]
        t = tri.transform[holder]  # (S, 4, 3): barycentric transform of each holding tetrahedron
        b = np.einsum("sij,sj->si", t[:, :3], lattice - t[:, 3])
        bary = np.clip(np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1), 0, None)
        bary /= bary.sum(1, keepdims=True)
        used, tet = np.unique(holder, return_inverse=True)
        tets = tri.simplices[used]
        return cls(len(p0), tets.astype(np.int32), tet.astype(np.int32), bary.astype(np.float32), longest_edge(p0, tets).astype(np.float32))

    @property
    def n_dense(self):
        return self.n_tracked + len(self.tet)

    def alive(self, p):
        """(N, 3) tracked points of one frame -> bool (n_dense,): False for added points whose tetrahedron is stretched."""
        ok = longest_edge(p, self.tets) <= STRETCH * self.edge0
        return np.concatenate([np.ones(self.n_tracked, bool), ok[self.tet]])

    def apply(self, p):
        """(N, 3) tracked points of one frame -> dense points (n_dense, 3), in the dtype of p. Row i < N is p[i]."""
        p = np.asarray(p)
        added = np.einsum("sj,sjd->sd", self.bary.astype(p.dtype), p[self.tets[self.tet]])
        return np.concatenate([p, added])

    def weights(self):
        """The mixing matrix W as (rows, cols, vals) triplets, shape (n_dense, n_tracked)."""
        n, s = self.n_tracked, len(self.tet)
        rows = np.concatenate([np.arange(n), np.repeat(n + np.arange(s), 4)])
        cols = np.concatenate([np.arange(n), self.tets[self.tet].reshape(-1)])
        vals = np.concatenate([np.ones(n, np.float32), self.bary.reshape(-1)])
        return rows, cols, vals

    def save(self, path):
        np.savez_compressed(path, n_tracked=self.n_tracked, tets=self.tets, tet=self.tet, bary=self.bary, edge0=self.edge0)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(int(z["n_tracked"]), z["tets"], z["tet"], z["bary"], z["edge0"])
