"""Tests for nodes.py on synthetic data (run: .venv/bin/python -I tests/test_nodes.py, or pytest).

Covers: nested farthest-point nodes; weights; the closed-form normal equations against an explicit
Jacobian and finite differences (point and as-rigid-as-possible terms); K = 1 equals Kabsch; exact
recovery of known node motions (both variants); rotation + translation never worse than
translation-only; ARAP term zero for rigid motions.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nodes as nd  # noqa: E402


def blob(n=600, seed=0):
    """A bumpy closed surface (bear-sized, metres) with a limb, so nodes have 3-D neighbourhoods."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = 0.08 * (1 + 0.25 * np.sin(3 * v[:, 0]) * np.cos(2 * v[:, 1]))
    P = v * r[:, None] * np.array([1.0, 0.7, 1.3])
    limb = rng.normal(size=(n // 4, 3)) * 0.015 + np.array([0.0, 0.0, 0.15])
    return np.concatenate([P, limb])


def random_state(K, rng, rot=0.4, trans=0.02):
    return np.concatenate([rng.uniform(-rot, rot, (K, 3)), rng.uniform(-trans, trans, (K, 3))], 1)


def dense_jacobian(m, R, d, Y):
    """Explicit J (3N x 6K) and residual r (3N) of the point term, built point by point."""
    N, K = len(m.P0), m.K
    J = np.zeros((3 * N, 6 * K))
    pred = np.zeros((N, 3))
    for i in range(N):
        for p in range(m.knn):
            k, w = m.nn[i, p], m.w[i, p]
            v = R[k] @ (m.P0[i] - m.g[k])
            pred[i] += w * (v + m.g[k] + d[k])
            J[3 * i : 3 * i + 3, 6 * k : 6 * k + 3] += -w * nd.skew(v)
            J[3 * i : 3 * i + 3, 6 * k + 3 : 6 * k + 6] += w * np.eye(3)
    return J, (pred - Y).ravel()


def test_fps_nested_and_weights():
    P = blob()
    a, b = nd.fps(P, 32), nd.fps(P, 8)
    assert np.array_equal(a[:8], b)
    assert len(set(a)) == 32
    m = nd.NodeModel(P, 16, knn=6)
    assert np.allclose(m.w.sum(1), 1) and (m.w >= 0).all()
    assert np.allclose(m.W.sum(1), 1)
    # each node's own point is weighted most towards that node
    for k, i in enumerate(m.idx):
        assert m.nn[i, 0] == k and m.w[i, 0] == m.w[i].max()
    assert np.allclose(m.points(np.zeros((16, 6))), P) and np.allclose(m.points(np.zeros((16, 3))), P)


def test_normal_equations_match_explicit_jacobian():
    rng = np.random.default_rng(1)
    P = blob(150, seed=1)
    m = nd.NodeModel(P, 7, knn=4)
    s = random_state(7, rng)
    R, d = nd.rotvec_to_matrix(s[:, :3]), s[:, 3:]
    Y = P + rng.normal(0, 0.01, P.shape)
    J, r = dense_jacobian(m, R, d, Y)
    pred, v = m._pred_v(R, d)
    assert np.allclose(pred.ravel() - Y.ravel(), r, atol=1e-14)
    H4, g, _ = m._normal(R, v, pred - Y)
    H = H4.transpose(0, 2, 1, 3).reshape(42, 42)
    assert np.abs(H - J.T @ J).max() < 1e-12, np.abs(H - J.T @ J).max()
    assert np.abs(g.ravel() - J.T @ r).max() < 1e-12


def test_gradient_matches_finite_differences_with_arap():
    rng = np.random.default_rng(2)
    P = blob(200, seed=2)
    m = nd.NodeModel(P, 9, knn=4, graph_k=4)
    s = random_state(9, rng)
    Y = P + rng.normal(0, 0.01, P.shape)
    arap = 0.7
    lam = m.arap_lambda(arap)
    R, d = nd.rotvec_to_matrix(s[:, :3]), s[:, 3:]
    pred, v = m._pred_v(R, d)
    H4, g, _ = m._normal(R, v, pred - Y)
    m._add_arap(H4, g, R, d, lam)
    eps = 1e-6
    for k in (0, 4, 8):
        for a in range(6):
            dp = np.zeros((9, 6))
            dp[k, a] = eps
            Rp = nd.rotvec_to_matrix(dp[:, :3]) @ R
            Rm = nd.rotvec_to_matrix(-dp[:, :3]) @ R
            sp = np.concatenate([nd.matrix_to_rotvec(Rp), d + dp[:, 3:]], 1)
            sm = np.concatenate([nd.matrix_to_rotvec(Rm), d - dp[:, 3:]], 1)
            fd = (m.cost(sp, Y, arap) - m.cost(sm, Y, arap)) / (2 * eps)
            assert abs(fd - g[k, a]) < 1e-6 * max(1, abs(g[k, a])), (k, a, fd, g[k, a])
    # ARAP part of H equals J_e^T J_e built explicitly
    H4a = np.zeros_like(H4)
    ga = np.zeros_like(g)
    m._add_arap(H4a, ga, R, d, lam)
    E = len(m.edges)
    Je = np.zeros((3 * E, 54))
    for n, (j, k) in enumerate(m.edges):
        q = R[j] @ (m.g[k] - m.g[j])
        Je[3 * n : 3 * n + 3, 6 * j : 6 * j + 3] = -nd.skew(q)
        Je[3 * n : 3 * n + 3, 6 * j + 3 : 6 * j + 6] += np.eye(3)
        Je[3 * n : 3 * n + 3, 6 * k + 3 : 6 * k + 6] -= np.eye(3)
    Ha = H4a.transpose(0, 2, 1, 3).reshape(54, 54)
    assert np.abs(Ha - lam * Je.T @ Je).max() < 1e-12


def test_newton_hessian_matches_finite_differences():
    """H_GN + Q (point and ARAP terms) is the exact Hessian of the cost in the left-perturbation chart."""
    rng = np.random.default_rng(6)
    P = blob(200, seed=6)
    K = 6
    m = nd.NodeModel(P, K, knn=4, graph_k=3)
    s = random_state(K, rng)
    Y = P + rng.normal(0, 0.02, P.shape)
    arap = 0.5
    lam = m.arap_lambda(arap)
    R, d = nd.rotvec_to_matrix(s[:, :3]), s[:, 3:]
    pred, v = m._pred_v(R, d)
    H4, g, Q = m._normal(R, v, pred - Y, newton=True)
    Q = Q + m._add_arap(H4, g, R, d, lam, newton=True)
    H4[np.arange(K), np.arange(K), :3, :3] += Q
    H = H4.transpose(0, 2, 1, 3).reshape(6 * K, 6 * K)

    def f(delta):
        dl = delta.reshape(K, 6)
        st = np.concatenate([nd.matrix_to_rotvec(nd.rotvec_to_matrix(dl[:, :3]) @ R), d + dl[:, 3:]], 1)
        return m.cost(st, Y, arap)

    eps = 1e-4
    for a, b in [(0, 0), (0, 1), (2, 2), (1, 4), (0, 6), (3, 9), (7, 8), (14, 20), (5, 33)]:
        e_a, e_b = np.zeros(6 * K), np.zeros(6 * K)
        e_a[a], e_b[b] = eps, eps
        fd = (f(e_a + e_b) - f(e_a - e_b) - f(-e_a + e_b) + f(-e_a - e_b)) / (4 * eps**2)
        assert abs(fd - H[a, b]) < 1e-5 * max(1, abs(H[a, b])), (a, b, fd, H[a, b])
    assert np.abs(H - H.T).max() < 1e-12


def test_k1_equals_kabsch():
    rng = np.random.default_rng(3)
    P = blob()
    R0 = nd.rotvec_to_matrix(np.array([0.3, -0.5, 0.2]))
    Y = P @ R0.T + np.array([0.05, -0.02, 0.1]) + rng.normal(0, 0.004, P.shape)  # rigid + noise
    m = nd.NodeModel(P, 1)
    s, info = m.fit(Y)
    R, t = nd.kabsch(P, Y)
    assert np.abs(m.points(s) - (P @ R.T + t)).max() < 1e-9, np.abs(m.points(s) - (P @ R.T + t)).max()


def test_recovers_known_node_motions():
    rng = np.random.default_rng(4)
    P = blob()
    for K in (4, 16, 48):
        m = nd.NodeModel(P, K, knn=6)
        s_true = random_state(K, rng, rot=0.35, trans=0.02)
        Y = m.points(s_true)
        s, info = m.fit(Y)
        assert info["cost"] < 1e-20, (K, info)
        assert np.abs(m.points(s) - Y).max() < 1e-10
        assert np.abs(s - s_true).max() < 1e-7, (K, np.abs(s - s_true).max())
        # translation-only variant: exact recovery of a known translation state
        t_true = rng.uniform(-0.02, 0.02, (K, 3))
        assert np.abs(m.fit_translation(m.points(t_true)) - t_true).max() < 1e-10


def test_rotation_never_worse_than_translation_and_sequence():
    rng = np.random.default_rng(5)
    P = blob()
    # a smooth non-model deformation: bend about the y axis growing with z, plus noise, over 6 frames
    T = 6
    Y = np.empty((T,) + P.shape)
    for t in range(T):
        a = 0.15 * t * P[:, 2] / 0.15
        c, s_ = np.cos(a), np.sin(a)
        Y[t] = np.stack([c * P[:, 0] + s_ * P[:, 2], P[:, 1] + 0.01 * t, -s_ * P[:, 0] + c * P[:, 2]], 1)
        Y[t] += rng.normal(0, 0.001, P.shape)
    Y[0] = P
    for K in (1, 4, 16):
        m = nd.NodeModel(P, K)
        S, info = m.fit_sequence(Y)
        St = m.fit_translation(Y)
        er = np.linalg.norm(m.points(S) - Y, axis=-1).mean()
        et = np.linalg.norm(m.points(St) - Y, axis=-1).mean()
        assert er <= et + 1e-12, (K, er, et)
        assert np.abs(m.points(S[0]) - P).max() < 1e-12


def test_arap_zero_for_rigid_and_recovers_rigid():
    P = blob()
    m = nd.NodeModel(P, 12, graph_k=5)
    R0 = nd.rotvec_to_matrix(np.array([0.2, 0.4, -0.1]))
    t0 = np.array([0.01, 0.02, -0.03])
    # the same rigid motion on every node, written in node form: R_k = R0, d_k = R0 g_k + t0 - g_k
    s = np.concatenate([np.tile(nd.matrix_to_rotvec(R0), (12, 1)), m.g @ R0.T + t0 - m.g], 1)
    assert np.abs(m.points(s) - (P @ R0.T + t0)).max() < 1e-12
    _, _, _, e, c = m._arap(nd.rotvec_to_matrix(s[:, :3]), s[:, 3:], 1.0)
    assert np.abs(e).max() < 1e-14
    fit, info = m.fit(P @ R0.T + t0, arap=10.0)
    assert np.abs(m.points(fit) - (P @ R0.T + t0)).max() < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests pass")
