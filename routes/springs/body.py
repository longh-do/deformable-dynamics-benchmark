"""Build a 3D spring body from the bear's frame-0 tracked points (model-visible only: P[0], table plane).

Steps (each choice is recorded in PLAN.md "Decisions"):
  1. solid():   voxelise the surface points, close small holes, fill the inside (the table plane
                closes the unseen bottom), so interior anchors and inside-only springs are possible.
  2. anchors(): farthest-point sampling over the solid's voxel centres (surface and interior alike).
                Anchors within `contact_frac` of an anchor spacing above the table are put on it.
  3. springs(): every anchor pair closer than `radius_factor` anchor spacings whose straight segment
                stays inside the solid (no springs across the air between two limbs).
  4. prestress(): spring tensions and table forces that hold the frame-0 shape still under gravity
                (least-norm), so the body does not sag at t = 0; rest lengths follow per stiffness.
  5. skin():    each tracked point follows its nearest anchors (inside-only) with fixed weights,
                through per-anchor affine frames estimated from spring neighbours (3D version of
                the demo's `maps`). Linear in the anchor positions: points = S @ anchors + c.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

UP = 1  # y up


@dataclass
class Solid:
    occ: np.ndarray  # (nx, ny, nz) bool
    origin: np.ndarray  # (3,) position of voxel (0, 0, 0)'s centre
    voxel: float

    def index(self, X):
        return np.round((np.asarray(X) - self.origin) / self.voxel).astype(np.int64)

    def inside(self, X):
        """(M,) bool: points whose voxel is solid (outside the grid = not inside)."""
        idx = self.index(X)
        ok = np.all((idx >= 0) & (idx < np.array(self.occ.shape)), axis=-1)
        out = np.zeros(len(idx), dtype=bool)
        out[ok] = self.occ[tuple(idx[ok].T)]
        return out

    def centres(self):
        return np.argwhere(self.occ) * self.voxel + self.origin

    def segment_inside(self, A, B, step=None, frac=1.0):
        """(M,) bool: segments A[i]-B[i] whose sample points are inside the solid (fraction >= frac)."""
        step = step or 0.5 * self.voxel
        L = np.linalg.norm(B - A, axis=1)
        ns = np.maximum(2, np.ceil(L / step).astype(int) + 1)
        m = ns.max()
        s = np.linspace(0, 1, m)
        res = np.empty(len(A), dtype=bool)
        for lo in range(0, len(A), 20000):  # chunks bound memory
            a, b, n = A[lo:lo + 20000], B[lo:lo + 20000], ns[lo:lo + 20000]
            pts = a[:, None] + s[None, :, None] * (b - a)[:, None]
            ins = self.inside(pts.reshape(-1, 3)).reshape(len(a), m)
            res[lo:lo + 20000] = ins.mean(1) >= frac
        del n
        return res


def _shift_or(a, d, s):
    """a | a shifted by s*d (voxels at v take the value at v + s*d; outside the grid = False)."""
    out = a.copy()
    src, dst = [], []
    for k in range(3):
        o = d[k] * s
        n = a.shape[k]
        if abs(o) >= n:  # shifted entirely out of the grid
            return out
        if o >= 0:
            src.append(slice(o, n))
            dst.append(slice(0, n - o))
        else:
            src.append(slice(0, n + o))
            dst.append(slice(-o, n))
    out[tuple(dst)] |= a[tuple(src)]
    return out


def ray_hits(block, max_len=64):
    """(26, grid) bool: for each of the 26 lattice directions, whether a ray from the voxel hits a
    blocking voxel within max_len steps (the voxel itself counts)."""
    dirs = [d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)]
    out = np.zeros((len(dirs),) + block.shape, dtype=bool)
    for i, d in enumerate(dirs):
        d = np.array(d) - 1
        r, s = block.copy(), 1
        while s < max_len:  # doubling: after the loop r covers offsets 0 .. 2^m - 1
            r = _shift_or(r, d, s)
            s *= 2
        out[i] = r
    return out


def solid(P0, table_y, voxel=0.004, close=1, escape=1):
    """Voxel solid of the body from its surface points, robust to holes in the tracked surface.

    The voxels holding points, dilated by `close` voxels, are the shell; everything below the table
    plane is a wall (the unseen bottom of the bear rests on the table). A voxel is inside when rays
    in all but at most `escape` of the 26 lattice directions hit the shell or the wall (a hole in
    the surface lets only a few rays out; a point outside, even in a hollow between limbs, sees the
    open sky above it). Shell voxels themselves are inside. The largest connected piece is kept."""
    lo = P0.min(0) - (close + 3) * voxel
    hi = P0.max(0) + (close + 3) * voxel
    lo[UP] = min(lo[UP], table_y - 3 * voxel)
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    occ = np.zeros(shape, dtype=bool)
    idx = np.round((P0 - lo) / voxel).astype(int)
    occ[tuple(idx.T)] = True
    st = ndimage.generate_binary_structure(3, 1)
    shell = ndimage.binary_dilation(occ, st, iterations=close) if close else occ
    floor = np.zeros_like(occ)
    yc = lo[UP] + voxel * np.arange(shape[UP])
    sl = [slice(None)] * 3
    sl[UP] = yc < table_y
    floor[tuple(sl)] = True
    hits = ray_hits(shell | floor, max_len=int(max(shape)) + 1).sum(0)
    filled = ((hits >= 26 - escape) | occ) & ~floor
    lab, nlab = ndimage.label(filled, st)
    if nlab > 1:  # keep the largest component
        sizes = ndimage.sum(filled, lab, range(1, nlab + 1))
        filled = lab == (1 + int(np.argmax(sizes)))
    return Solid(filled, lo, voxel)


def fps(X, K, seed_point=None):
    """Farthest-point sampling: indices of K points of X (start: the point farthest from seed_point,
    default the centroid)."""
    seed_point = X.mean(0) if seed_point is None else seed_point
    d = np.linalg.norm(X - seed_point, axis=1)
    idx = np.empty(K, dtype=np.int64)
    idx[0] = int(np.argmax(d))
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    for i in range(1, K):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(X - X[idx[i]], axis=1))
    return idx


@dataclass
class Body:
    X: np.ndarray  # (n, 3) anchor rest positions (the frame-0 equilibrium)
    edges: np.ndarray  # (E, 2) int64
    l0: np.ndarray  # (E,) frame-0 edge lengths
    contact: np.ndarray  # (n,) bool: anchors resting on the table at frame 0
    tension: np.ndarray  # (E,) frame-0 spring tensions (acceleration units) that balance gravity
    normal: np.ndarray  # (n,) table normal force per anchor at frame 0 (acceleration units)
    spacing: float  # mean nearest-neighbour anchor distance
    solid: Solid
    table_y: float
    gravity: float

    def rest_lengths(self, k, comp=1.0, hard=0.0, gscale=1.0):
        """Rest lengths L and pre-strains e0 = l0/L - 1 such that the demo force law gives the
        frame-0 tensions at the frame-0 lengths (so the frame-0 shape is an equilibrium). With gravity
        scaled by `gscale` the equilibrium tensions scale by the same factor."""
        e0 = strain_for_tension(gscale * self.tension / (k * self.l0), comp, hard)
        return self.l0 / (1.0 + e0), e0


def sigma(e, comp, hard):
    """Demo force law per unit k*L: (e<0 ? comp : 1)*e + hard*(g^2 + 0.5*ex)."""
    g = np.clip(e, 0, 0.25)
    ex = np.maximum(0, e - 0.25)
    return np.where(e < 0, comp, 1.0) * e + hard * (g * g + 0.5 * ex)


def strain_for_tension(tau, comp, hard):
    """Solve sigma(e) / (1 + e) = tau for e (tension t = k L sigma(e) with L = l0 / (1 + e), so
    t / (k l0) = sigma(e) / (1 + e)). Monotone in e; bisection, vectorised."""
    lo = np.full_like(tau, -0.95)
    hi = np.full_like(tau, 5.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = sigma(mid, comp, hard) / (1 + mid) - tau
        lo = np.where(f < 0, mid, lo)
        hi = np.where(f < 0, hi, mid)
    return 0.5 * (lo + hi)


def anchors(sol, K, table_y, contact_frac=0.25, layout_seed=None):
    """K anchors by farthest-point sampling of the solid's voxel centres. Returns the sampled
    positions, which anchors rest on the table (within contact_frac spacings of it; the caller puts
    them on the plane after building springs) and the mean nearest-neighbour spacing. layout_seed=None
    starts from the voxel farthest from the centroid; an integer starts from a random voxel (another,
    equally valid layout)."""
    C = sol.centres()
    seed_point = None if layout_seed is None else C[np.random.default_rng(layout_seed).integers(len(C))]
    X = C[fps(C, K, seed_point)].copy()
    s = cKDTree(X).query(X, k=2)[0][:, 1].mean()
    contact = X[:, UP] < table_y + contact_frac * s
    return X, contact, s


def springs(X, sol, radius, max_neighbours=None, inside_frac=1.0, min_degree=6, repair_frac=0.5):
    """Spring graph: anchor pairs closer than `radius` whose segment lies inside the solid (sample
    fraction >= inside_frac), optionally capped at max_neighbours per anchor (shortest first).
    Anchors left with fewer than min_degree springs (thin parts, the solid's ragged edge) are joined
    to their nearest other anchors whose segment is at least repair_frac inside, so no anchor is
    floppy or isolated."""
    pairs = np.array(sorted(cKDTree(X).query_pairs(radius)), dtype=np.int64).reshape(-1, 2)
    ok = sol.segment_inside(X[pairs[:, 0]], X[pairs[:, 1]], frac=inside_frac)
    pairs = pairs[ok]
    if max_neighbours:
        L = np.linalg.norm(X[pairs[:, 1]] - X[pairs[:, 0]], axis=1)
        keep = np.zeros(len(pairs), dtype=bool)
        count = np.zeros(len(X), dtype=int)
        for e in np.argsort(L):  # shortest first, both ends under the cap
            u, w = pairs[e]
            if count[u] < max_neighbours and count[w] < max_neighbours:
                keep[e] = True
                count[u] += 1
                count[w] += 1
        pairs = pairs[keep]
    have = set(map(tuple, pairs.tolist()))
    deg = np.bincount(pairs.ravel(), minlength=len(X))
    tree = cKDTree(X)
    extra = []
    for a in np.where(deg < min_degree)[0]:
        _, nn = tree.query(X[a], k=min(len(X), 4 * min_degree))
        for b in nn[1:]:
            if deg[a] >= min_degree:
                break
            e = (min(a, b), max(a, b))
            if e in have:
                continue
            if sol.segment_inside(X[[a]], X[[b]], frac=repair_frac)[0]:
                have.add(e)
                extra.append(e)
                deg[a] += 1
                deg[b] += 1
    if extra:
        pairs = np.vstack([pairs, np.array(extra, dtype=np.int64)])
    return pairs


def prestress(X, edges, contact, gravity=9.81):
    """Least-norm spring tensions t (E,) and table normal forces n (>= 0, contact anchors only) with
    sum_e t_e u_e (+ on edge start, - on edge end) + n_i up - g up = 0 for every anchor (unit mass).
    Contacts that would need a pulling table force are dropped (active set)."""
    n, E = len(X), len(edges)
    d = X[edges[:, 1]] - X[edges[:, 0]]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    A = np.zeros((3 * n, E))
    for c in range(3):
        A[3 * edges[:, 0] + c, np.arange(E)] += u[:, c]
        A[3 * edges[:, 1] + c, np.arange(E)] -= u[:, c]
    b = np.zeros(3 * n)
    b[3 * np.arange(n) + UP] = gravity
    active = contact.copy()
    for _ in range(50):
        ci = np.where(active)[0]
        B = np.zeros((3 * n, len(ci)))
        B[3 * ci + UP, np.arange(len(ci))] = 1.0
        M = np.hstack([A, B])
        z, *_ = np.linalg.lstsq(M, b, rcond=None)
        t, nf = z[:E], z[E:]
        if (nf >= -1e-9).all():
            break
        active[ci[nf < 0]] = False
    normal = np.zeros(n)
    normal[ci] = nf
    resid = np.abs(M @ z - b).max()
    return t, normal, active, resid


def build(P0, table_y, K=200, voxel=0.004, radius_factor=2.2, max_neighbours=None, contact_frac=0.25,
          gravity=9.81, inside_frac=1.0, min_degree=6, layout_seed=None):
    sol = solid(P0, table_y, voxel)
    X, contact, s = anchors(sol, K, table_y, contact_frac, layout_seed)
    edges = springs(X, sol, radius_factor * s, max_neighbours, inside_frac, min_degree)  # before snapping
    X[contact, UP] = table_y  # contact anchors rest exactly on the table plane
    l0 = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
    t, normal, contact, resid = prestress(X, edges, contact, gravity)
    if resid > 1e-6:
        raise ValueError(f"no equilibrium found (residual {resid:.2e}); the spring graph may be disconnected")
    return Body(X, edges, l0, contact, t, normal, s, sol, table_y, gravity)


def local_thickness(occ):
    """Local thickness map (Hildebrand & Rueegsegger 1997), in voxels: for each solid voxel, the radius of
    the largest ball that fits inside the solid and contains the voxel (a limb's radius, not the depth
    of the voxel)."""
    dt = ndimage.distance_transform_edt(occ)
    lt = np.zeros_like(dt)
    for rho in range(1, int(dt.max()) + 1):
        g = np.indices((2 * rho + 1,) * 3) - rho
        ball = (g ** 2).sum(0) <= rho ** 2
        covered = ndimage.binary_dilation(dt >= rho, structure=ball) & occ
        lt[covered] = rho
    return lt


def edge_thickness(b):
    """Local body thickness at each spring (metres): the local-thickness radius at the spring's quarter,
    middle and three-quarter points (minimum of the three). Voxels below the table count as inside, so
    the face resting on the table is not a free surface."""
    sol = b.solid
    occ = sol.occ.copy()
    yc = sol.origin[UP] + sol.voxel * np.arange(occ.shape[UP])
    sl = [slice(None)] * 3
    sl[UP] = yc < b.table_y + 0.5 * sol.voxel
    occ[tuple(sl)] = True
    lt = local_thickness(occ) * sol.voxel
    A, Bp = b.X[b.edges[:, 0]], b.X[b.edges[:, 1]]
    out = np.full(len(b.edges), np.inf)
    for f in (0.25, 0.5, 0.75):
        idx = np.clip(sol.index(A + f * (Bp - A)), 0, np.array(occ.shape) - 1)
        out = np.minimum(out, lt[tuple(idx.T)])
    return np.maximum(out, sol.voxel)


# ---------------------------------------------------------------- skinning (points from anchors)

def frame_coeffs(X, edges, reg=0.05):
    """Per-anchor least-squares affine frame from spring neighbours, as coefficients:
    F_a(q) r = r + sum_j c_aj(r) (q_j - q_a - (X_j - X_a)), with c_aj(r) = d_j^T (M_a + reg tr(M_a)/3 I)^-1 r.
    Returns neighbour lists and the regularised inverse moment per anchor."""
    n = len(X)
    nb = [[] for _ in range(n)]
    for u, w in edges:
        nb[u].append(w)
        nb[w].append(u)
    Minv = np.zeros((n, 3, 3))
    for a in range(n):
        D = X[nb[a]] - X[a]
        M = D.T @ D
        Minv[a] = np.linalg.inv(M + reg * np.trace(M) / 3 * np.eye(3))
    return nb, Minv


def skin(P, X, edges, sol, m=6, reg=0.05, power=2.0):
    """Linear skinning points = S @ anchors + c, as (S (N, n), c (N, 3)).

    Each point takes its m nearest anchors whose segment to the point stays inside the solid
    (falls back to the nearest anchor), weights ~ 1/d^power normalised, and moves with each anchor's
    affine frame (frame_coeffs). At the rest pose S @ X + c = P exactly."""
    n = len(X)
    N = len(P)
    tree = cKDTree(X)
    kq = min(n, 3 * m)
    dist, idx = tree.query(P, k=kq)
    A = np.repeat(P, kq, axis=0)
    B = X[idx.reshape(-1)]
    ins = sol.segment_inside(A, B, frac=0.9).reshape(N, kq)
    ins[:, 0] = True  # the nearest anchor is always allowed
    nb, Minv = frame_coeffs(X, edges, reg)
    S = np.zeros((N, n))
    c = np.zeros((N, 3))
    for p in range(N):
        cand = idx[p][ins[p]][:m]
        dd = np.maximum(dist[p][ins[p]][:m], 1e-4)
        w = 1.0 / dd ** power
        w /= w.sum()
        for a, wa in zip(cand, w):
            r = P[p] - X[a]
            D = X[nb[a]] - X[a]  # (deg, 3)
            cj = D @ (Minv[a] @ r)  # (deg,)
            # wa * (q_a + r + sum_j cj (q_j - q_a - D_j))
            S[p, a] += wa * (1.0 - cj.sum())
            S[p, nb[a]] += wa * cj
            c[p] += wa * (r - cj @ D)
    return S, c


def floor_fit(S, c, P_true, ridge=1e-8):
    """Best anchor positions per frame for the skinning (least squares, all coordinates at once):
    q(t) = argmin |S q + c - P(t)|^2. Returns q (T, n, 3) and the fitted points (T, N, 3)."""
    T = len(P_true)
    n = S.shape[1]
    G = S.T @ S + ridge * np.eye(n)
    rhs = np.einsum("pn,tpc->tnc", S, P_true - c[None])
    q = np.linalg.solve(G, rhs.transpose(1, 0, 2).reshape(n, -1)).reshape(n, T, 3).transpose(1, 0, 2)
    return q, np.einsum("pn,tnc->tpc", S, q) + c[None]
