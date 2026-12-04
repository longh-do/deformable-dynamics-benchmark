"""Control-node state for a deformable object (route 4, importable by other routes).

Nodes and skinning weights come from the frame-0 points P[0] only. After that the object's pose is
the node state, and every tracked point follows its nearest nodes with fixed weights:

    x_i = sum_k w_ik [ R_k (x_i(0) - g_k) + g_k + d_k ]

    g_k    node k's position at frame 0 (a point of P[0], farthest-point sampling)
    R_k    node k's rotation; in the state as a rotation vector omega_k (radians, 3 numbers)
    d_k    node k's displacement (metres, 3 numbers); node k is at g_k + d_k
    w_ik   Gaussian in the frame-0 distance from point i to node k, over the point's `knn` nearest
           nodes, normalised to sum to 1

Two variants: translation per node (R_k = I, state (K, 3), 3K numbers) and rotation + translation per
node (state (K, 6) = [omega_k, d_k], 6K numbers). With K = 1 the second is a rigid motion of the
whole object; with all R_k = I it reduces to the first, so it can never fit worse at the same K.

points -> state is a least-squares fit:
  translation per node: linear, solved exactly with one pseudo-inverse per object;
  rotation + translation: Levenberg-Marquardt. The normal equations are assembled in closed form
  from per-node-pair moments of the frame-0 geometry, so an iteration costs O(N knn) plus one dense
  (6K x 6K) solve. Optional as-rigid-as-possible term between neighbouring nodes (embedded
  deformation, Sumner et al. 2007): for each node-graph edge (j, k),
      e_jk = R_j (g_k - g_j) + g_j + d_j - (g_k + d_k),
  weighted so that `arap = 1` gives the mean squared edge residual the same weight as the mean
  squared point residual.

Usage:
    m = NodeModel(P0, K=64)                    # nodes and weights from frame 0
    S = m.fit_sequence(Y)                      # (T, K, 6) states fitted to points Y (T, N, 3)
    X = m.points(S)                            # (T, N, 3) points back from states
    S3 = m.fit_translation(Y)                  # (T, K, 3) translation-only states
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

I3 = np.eye(3)


# ----------------------------------------------------------------------------- small geometry helpers
def skew(v):
    """(..., 3) -> (..., 3, 3) cross-product matrices: skew(a) @ b = a x b."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rotvec_to_matrix(w):
    """Rodrigues: (..., 3) rotation vectors -> (..., 3, 3) rotation matrices."""
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(ths)) / ths**2)
    return I3 + a * K + b * (K @ K)


def matrix_to_rotvec(R):
    """(..., 3, 3) rotation matrices -> (..., 3) rotation vectors (angle in [0, pi])."""
    from scipy.spatial.transform import Rotation
    shp = R.shape[:-2]
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(shp + (3,))


def second_order(M):
    """Hessian of r . (exp(S(w)) v) in w at w = 0, summed: M = sum r v^T -> sym(M) - tr(M) I."""
    tr = np.trace(M, axis1=-2, axis2=-1)[..., None, None]
    return 0.5 * (M + np.swapaxes(M, -1, -2)) - tr * I3


def kabsch(X, Y, w=None):
    """Proper rotation R and translation t minimising sum_i w_i |R x_i + t - y_i|^2."""
    w = np.ones(len(X)) if w is None else w
    w = w / w.sum()
    cx, cy = w @ X, w @ Y
    U, _, Vt = np.linalg.svd((X - cx).T @ ((Y - cy) * w[:, None]))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cy - R @ cx


# ----------------------------------------------------------------------------- nodes and weights
def fps(P, K, start=None):
    """Farthest-point sampling: K indices into P. Starts at the point nearest the centroid (or at
    `start`). Greedy, so the first k of fps(P, K) equal fps(P, k): node sets are nested in K."""
    P = np.asarray(P, dtype=np.float64)
    idx = np.empty(K, dtype=np.int64)
    idx[0] = int(np.argmin(((P - P.mean(0)) ** 2).sum(1))) if start is None else int(start)
    dist = ((P - P[idx[0]]) ** 2).sum(1)
    for j in range(1, K):
        idx[j] = int(np.argmax(dist))
        dist = np.minimum(dist, ((P - P[idx[j]]) ** 2).sum(1))
    return idx


class NodeModel:
    """K control nodes on the frame-0 points P0 with fixed Gaussian k-nearest-node weights."""

    def __init__(self, P0, K, knn=8, sigma_scale=1.0, graph_k=8, nodes=None):
        self.P0 = np.asarray(P0, dtype=np.float64)
        N = len(self.P0)
        self.idx = fps(self.P0, K) if nodes is None else np.asarray(nodes, dtype=np.int64)
        self.K = K = len(self.idx)
        self.g = self.P0[self.idx]
        self.knn = kn = min(knn, K)
        tree = cKDTree(self.g)
        d, nn = tree.query(self.P0, k=kn)
        d, nn = d.reshape(N, kn), nn.reshape(N, kn)
        # sigma: covering radius of the node set (largest point-to-nearest-node distance) x scale
        self.cover = float(d[:, 0].max())
        self.sigma = sigma_scale * self.cover
        w = np.exp(-(d**2 - d[:, :1] ** 2) / (2.0 * self.sigma**2))
        self.w = w / w.sum(1, keepdims=True)
        self.nn = nn
        self.u = self.P0[:, None, :] - self.g[nn]  # (N, kn, 3) offset of point i from its node, frame 0
        self.base = np.einsum("nk,nki->ni", self.w, self.g[nn])  # sum_k w_ik g_k
        W = np.zeros((N, K))
        np.add.at(W, (np.repeat(np.arange(N), kn), nn.ravel()), self.w.ravel())
        self.W = W  # (N, K) dense weight matrix
        self._Wpinv = None
        # scatter matrix: (K, N*kn), sums w_ip * value_ip into node nn[i, p]
        self._A = csr_matrix((self.w.ravel(), (nn.ravel(), np.arange(N * kn))), shape=(K, N * kn))
        self._pair_moments()
        # node graph for the as-rigid-as-possible term: each node's graph_k nearest nodes, both ways
        gk = min(graph_k, K - 1)
        if gk > 0:
            _, gnn = cKDTree(self.g).query(self.g, k=gk + 1)
            ej = np.repeat(np.arange(K), gk)
            ek = gnn[:, 1:].ravel()
            e = np.unique(np.concatenate([np.stack([ej, ek], 1), np.stack([ek, ej], 1)]), axis=0)
            self.edges = e
        else:
            self.edges = np.zeros((0, 2), dtype=np.int64)

    # ------------------------------------------------------------------ precomputation
    def _pair_moments(self):
        """Per ordered node pair (k, l) sharing points: G = sum w_ik w_il, Ma = sum w w u_ik,
        Mb = sum w w u_il, C = sum w w u_il u_ik^T. The normal matrix is built from these."""
        N, kn, K = len(self.P0), self.knn, self.K
        ki = np.broadcast_to(self.nn[:, :, None], (N, kn, kn))
        li = np.broadcast_to(self.nn[:, None, :], (N, kn, kn))
        ww = (self.w[:, :, None] * self.w[:, None, :]).ravel()
        pid = (ki * K + li).ravel()
        uniq, inv = np.unique(pid, return_inverse=True)
        P = len(uniq)
        self.pk, self.pl = uniq // K, uniq % K
        bc = lambda v: np.bincount(inv, weights=v, minlength=P)
        uk = np.broadcast_to(self.u[:, :, None, :], (N, kn, kn, 3)).reshape(-1, 3)
        ul = np.broadcast_to(self.u[:, None, :, :], (N, kn, kn, 3)).reshape(-1, 3)
        self.G = bc(ww)
        self.Ma = np.stack([bc(ww * uk[:, a]) for a in range(3)], 1)
        self.Mb = np.stack([bc(ww * ul[:, a]) for a in range(3)], 1)
        self.C = np.stack([np.stack([bc(ww * ul[:, a] * uk[:, b]) for b in range(3)], 1) for a in range(3)], 1)

    # ------------------------------------------------------------------ state -> points
    def points(self, state):
        """Points from node state(s): (K, 3) or (K, 6) -> (N, 3); (T, K, c) -> (T, N, 3)."""
        state = np.asarray(state, dtype=np.float64)
        if state.ndim == 3:
            return np.stack([self.points(s) for s in state])
        if state.shape[1] == 3:
            return self.P0 + self.W @ state
        R = rotvec_to_matrix(state[:, :3])
        return self._points_R(R, state[:, 3:])

    def _points_R(self, R, d):
        return self._pred_v(R, d)[0]

    def _pred_v(self, R, d):
        """Points for rotations R (K, 3, 3) and displacements d (K, 3), and v_ip = R_k u_ip."""
        v = np.einsum("nkij,nkj->nki", R[self.nn], self.u)
        return np.einsum("nk,nki->ni", self.w, v) + self.base + self.W @ d, v

    def node_positions(self, state):
        """(..., K, c) -> (..., K, 3) node positions g_k + d_k."""
        state = np.asarray(state)
        return self.g + state[..., -3:]

    # ------------------------------------------------------------------ points -> state, translation only
    def fit_translation(self, Y):
        """Exact least-squares translation-per-node state(s): Y (N, 3) -> (K, 3); (T, N, 3) -> (T, K, 3)."""
        if self._Wpinv is None:
            self._Wpinv = np.linalg.pinv(self.W)
        Y = np.asarray(Y, dtype=np.float64)
        return np.einsum("kn,...ni->...ki", self._Wpinv, Y - self.P0)

    # ------------------------------------------------------------------ points -> state, rotation + translation
    def _normal(self, R, v, r, newton=False):
        """Gauss-Newton normal matrix H (as (K, K, 6, 6) blocks) and gradient g (K, 6) of
        0.5 sum |r_i|^2 at rotations R, and with `newton` the second-order rotation term Q (K, 3, 3),
        Q_k = sum_i w_ik [sym(r_i v_ik^T) - (r_i . v_ik) I], which H + Q (on the omega_k diagonal
        blocks) turns into the exact Hessian in the left-perturbation chart."""
        K = self.K
        Rk, Rl = R[self.pk], R[self.pl]
        RlC = Rl @ self.C
        tr = np.einsum("pij,pij->p", RlC, Rk)
        blk = np.zeros((len(self.pk), 6, 6))
        blk[:, :3, :3] = tr[:, None, None] * I3 - RlC @ np.transpose(Rk, (0, 2, 1))
        blk[:, :3, 3:] = skew(np.einsum("pij,pj->pi", Rk, self.Ma))
        blk[:, 3:, :3] = -skew(np.einsum("pij,pj->pi", Rl, self.Mb))
        blk[:, 3:, 3:] = self.G[:, None, None] * I3
        H4 = np.zeros((K, K, 6, 6))
        H4[self.pk, self.pl] = blk
        N, kn = len(self.P0), self.knn
        rr = np.broadcast_to(r[:, None, :], (N, kn, 3))
        gw = self._A @ np.cross(v, rr).reshape(-1, 3)
        gd = self.W.T @ r
        g = np.concatenate([gw, gd], 1)  # (K, 6)
        Q = None
        if newton:
            M = (self._A @ (rr[..., :, None] * v[..., None, :]).reshape(-1, 9)).reshape(K, 3, 3)
            Q = second_order(M)
        return H4, g, Q

    def _arap(self, R, d, lam):
        """As-rigid-as-possible edge residuals, cost, and their normal-equation terms (scaled by lam)."""
        j, k = self.edges[:, 0], self.edges[:, 1]
        q = np.einsum("eij,ej->ei", R[j], self.g[k] - self.g[j])
        e = q + self.g[j] + d[j] - self.g[k] - d[k]
        return j, k, q, e, lam * float((e**2).sum())

    def _add_arap(self, H4, g, R, d, lam, newton=False):
        """Adds the ARAP term's Gauss-Newton blocks and gradient (in place); returns its
        second-order rotation term (K, 3, 3) when `newton`, else None."""
        j, k, q, e, _ = self._arap(R, d, lam)
        A = -skew(q)  # d e / d omega_j
        At = np.transpose(A, (0, 2, 1))
        add = lambda a, b, r0, c0, M: np.add.at(H4, (a, b, slice(r0, r0 + 3), slice(c0, c0 + 3)), lam * M)
        add(j, j, 0, 0, At @ A)
        add(j, j, 0, 3, At)
        add(j, j, 3, 0, A)
        add(j, j, 3, 3, np.broadcast_to(I3, A.shape))
        add(k, k, 3, 3, np.broadcast_to(I3, A.shape))
        add(j, k, 0, 3, -At)
        add(k, j, 3, 0, -A)
        add(j, k, 3, 3, -np.broadcast_to(I3, A.shape))
        add(k, j, 3, 3, -np.broadcast_to(I3, A.shape))
        np.add.at(g, j, lam * np.concatenate([np.einsum("eji,ej->ei", A, e), e], 1))
        np.add.at(g[:, 3:], k, -lam * e)
        if not newton:
            return None
        M = np.zeros((self.K, 3, 3))
        np.add.at(M, j, lam * e[:, :, None] * q[:, None, :])
        return second_order(M)

    def arap_lambda(self, arap):
        """Internal weight for a user-facing `arap` ratio (mean squared edge vs point residual)."""
        return 0.0 if arap == 0 or len(self.edges) == 0 else arap * len(self.P0) / len(self.edges)

    def cost(self, state, Y, arap=0.0):
        """0.5 * (sum |x_i - y_i|^2 + lam * sum |e_jk|^2) for a (K, 6) state."""
        R = rotvec_to_matrix(state[:, :3])
        pred = self._points_R(R, state[:, 3:])
        c = float(((pred - Y) ** 2).sum())
        lam = self.arap_lambda(arap)
        if lam > 0:
            c += self._arap(R, state[:, 3:], lam)[4]
        return 0.5 * c

    def fit(self, Y, init=None, arap=0.0, max_iter=100, tol=1e-12, newton=True):
        """Rotation + translation state (K, 6) minimising the point error to Y (N, 3), from `init`
        (default: identity, zero displacement). Levenberg-Marquardt on the exact Hessian (`newton`)
        or its Gauss-Newton part, damping D = diag of the Gauss-Newton part, Nielsen's damping
        update. Returns (state, info)."""
        K = self.K
        Y = np.asarray(Y, dtype=np.float64)
        if init is None:
            R, d = np.broadcast_to(I3, (K, 3, 3)).copy(), np.zeros((K, 3))
        else:
            init = np.asarray(init, dtype=np.float64)
            R, d = rotvec_to_matrix(init[:, :3]), init[:, 3:].copy()
        lam = self.arap_lambda(arap)
        ar = np.arange(K)

        def evaluate(R, d):
            pred, v = self._pred_v(R, d)
            r = pred - Y
            c = float((r**2).sum())
            if lam > 0:
                c += self._arap(R, d, lam)[4]
            return 0.5 * c, r, v

        c, r, v = evaluate(R, d)
        c0, mu, nu, it, n_acc = c, 1e-6, 2.0, 0, 0
        for it in range(1, max_iter + 1):
            H4, g, Q = self._normal(R, v, r, newton)
            if lam > 0:
                Qa = self._add_arap(H4, g, R, d, lam, newton)
                Q = Q + Qa if newton else None
            H = H4.transpose(0, 2, 1, 3).reshape(6 * K, 6 * K)
            D = np.diag(H).copy()
            D = np.maximum(D, 1e-12 * max(D.max(), 1e-30))
            if newton:
                H4[ar, ar, :3, :3] += Q
                H = H4.transpose(0, 2, 1, 3).reshape(6 * K, 6 * K)
            gv = g.ravel()
            accepted = False
            while mu < 1e12:
                try:
                    step = -cho_solve(cho_factor(H + mu * np.diag(D), check_finite=False), gv, check_finite=False)
                except np.linalg.LinAlgError:
                    mu, nu = mu * nu, nu * 2
                    continue
                st = step.reshape(K, 6)
                Rn = rotvec_to_matrix(st[:, :3]) @ R
                dn = d + st[:, 3:]
                cn, rn, vn = evaluate(Rn, dn)
                pred_red = -(gv @ step + 0.5 * step @ (H @ step))
                rho = (c - cn) / pred_red if pred_red > 0 else -1.0
                if cn <= c and rho > 0:
                    mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                    nu = 2.0
                    accepted = True
                    break
                mu, nu = mu * nu, nu * 2
            if not accepted:
                break
            dc = c - cn
            R, d, c, r, v = Rn, dn, cn, rn, vn
            n_acc += 1
            if dc <= tol * max(c, 1e-30) or np.abs(step).max() < 1e-11:
                break
        state = np.concatenate([matrix_to_rotvec(R), d], 1)
        return state, dict(cost=c, cost0=c0, iters=it, accepted=n_acc, mu=mu, R=R)

    def fit_sequence(self, Y, arap=0.0, init=None, guard=True, **kw):
        """Fit every frame of Y (T, N, 3), warm-starting each frame from the previous one.
        With `guard` (and no ARAP term), a frame whose fit ends above the translation-only optimum
        is refitted from that optimum, so the result is never worse than translation-only."""
        Y = np.asarray(Y, dtype=np.float64)
        T = len(Y)
        out = np.zeros((T, self.K, 6))
        trans = self.fit_translation(Y) if guard and arap == 0 else None
        prev = init
        iters = 0
        n_guard = 0
        for t in range(T):
            s, info = self.fit(Y[t], init=prev, arap=arap, **kw)
            iters += info["iters"]
            if trans is not None:
                st = np.concatenate([np.zeros((self.K, 3)), trans[t]], 1)
                ct = 0.5 * float(((self.P0 + self.W @ trans[t] - Y[t]) ** 2).sum())
                if info["cost"] > ct * (1 + 1e-9):
                    s2, info2 = self.fit(Y[t], init=st, arap=arap, **kw)
                    iters += info2["iters"]
                    n_guard += 1
                    if info2["cost"] < info["cost"]:
                        s = s2
            out[t] = s
            prev = s
        return out, dict(iters=iters, guard_refits=n_guard)
