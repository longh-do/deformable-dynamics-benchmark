"""Synthetic checks for the benchmark models in scripts/models/.

Usage: .venv/bin/python -I tests/test_models.py   (also runs under pytest)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import d360
import inspect_episodes
import metrics
import skill
from models import MODELS, BodyShift, GraspFalloff, MeanPose, OracleRigid, PivotFalloff, RigidFollow, Static, TruthNoise
from models.grasp import RELEASE_FRACS, grasps

T = 90


def cube():
    """6x6x6 grid, 1 cm spacing: a 5 cm cube resting on y = 0."""
    g = np.arange(6) * 0.01
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def arm(xz, close, open_, drag, drag_frames, close_early=None):
    """Fingertip comes down onto the top face (y = 0.05) by frame 20, is closed from `close` to
    `open_ - 1`, drags by `drag` over `drag_frames`, then lifts away. Returns tips (T, 3), openings (T,)."""
    t = np.arange(T)
    y = np.where(t <= 60, 0.15 - 0.095 * np.minimum(t, 20) / 20, 0.055 + 0.095 * (t - 60) / 29)
    a, b = drag_frames
    f = np.clip((t - a) / (b - a), 0, 1)[:, None]
    tips = np.stack([np.full(T, xz[0]), y, np.full(T, xz[1])], 1) + f * np.asarray(drag)
    o = np.full(T, 0.10)
    o[close if close_early is None else close_early : open_] = 0.05
    return tips, o


def gripper(arms):
    tips, o = zip(*arms)
    A = len(arms)
    rots = np.broadcast_to(np.eye(3), (T, A, 3, 3)).copy()
    return d360.GripperTrajectory(np.stack(tips, 1), rots, np.stack(o, 1), 30)


ONE = [arm((0.025, 0.025), 25, 61, (0.05, 0, 0), (30, 50))]
TWO = ONE + [arm((0.035, 0.015), 28, 59, (0, 0, -0.03), (35, 55))]


def session(grip, P):
    return d360.Session("synthetic", 0, P, grip.tips, grip.rots, grip.openings, grip.tips.shape[1] == 2, 30, d360.events(P, grip.tips))


def start():
    return d360.StartState(cube(), d360.TABLE_Y, np.array([0.0, 1.0, 0.0]))


def test_grasp_detection():
    assert grasps(gripper(ONE), cube()) == [(0, 25, 60)]
    # closed while still 5 cm above: the grasp starts once the tip is within 1.5 cm (frame 19)
    early = [arm((0.025, 0.025), 25, 61, (0.05, 0, 0), (30, 50), close_early=10)]
    assert grasps(gripper(early), cube()) == [(0, 19, 60)]
    # closed only far from the object: no grasp
    far = [arm((0.30, 0.30), 25, 61, (0.05, 0, 0), (30, 50))]
    assert grasps(gripper(far), cube()) == []
    assert grasps(gripper(TWO), cube()) == [(0, 25, 60), (1, 28, 58)]


def test_static():
    g = gripper(ONE)
    pred = Static().rollout(start(), g)
    assert pred.shape == (T,) + cube().shape and (pred == cube()).all()


def test_rigid_follow_recovers_alpha():
    for arms in (ONE, TWO):
        g = gripper(arms)
        D = RigidFollow().held_shift(start(), g)
        assert (D[:25] == 0).all() and np.allclose(D[60:], D[60])  # still before the grasp, frozen after release
        truth = cube()[None] + 0.7 * D[:, None, :]
        m = RigidFollow()
        assert np.isclose(m.fit([session(g, truth)])["alpha"], 0.7)
        assert np.abs(m.rollout(start(), g) - truth).max() < 1e-12
    # two arms: displacements add (arm 0 drags +5 cm x, arm 1 drags -3 cm z)
    assert np.allclose(RigidFollow().held_shift(start(), gripper(TWO))[-1], [0.05, 0, -0.03])


def test_oracle_recovers_rigid_motion_and_matches_inspect_episodes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)) * 0.05
    truth = np.empty((20, 500, 3))
    for t in range(20):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))  # proper rotation
        truth[t] = X @ Q.T + rng.normal(size=3) * 0.1
    st = d360.StartState(X, 0.0, np.array([0.0, 1.0, 0.0]))
    assert np.abs(OracleRigid().rollout(st, None, truth) - truth).max() < 1e-12
    noisy = truth + rng.normal(size=truth.shape) * 0.01  # non-rigid truth
    pred = OracleRigid().rollout(st, None, noisy)
    for t in range(20):
        res = np.linalg.norm(pred[t] - noisy[t], axis=1)
        assert np.allclose(res, inspect_episodes.kabsch_residual(X, noisy[t]))  # same quantity as `nonrigid`
        rms = np.sqrt((res**2).mean())
        for _ in range(10):  # no nearby rigid transform does better (least squares optimum)
            dQ, _ = np.linalg.qr(np.eye(3) + rng.normal(size=(3, 3)) * 0.02)
            dQ *= np.sign(np.linalg.det(dQ))
            alt = (pred[t] - pred[t].mean(0)) @ dQ.T + pred[t].mean(0) + rng.normal(size=3) * 0.002
            assert np.sqrt(((alt - noisy[t]) ** 2).sum(1).mean()) >= rms


def test_grasp_falloff_recovers_sigma_beta():
    train = []
    for arms in (ONE, TWO):
        g = gripper(arms)
        truth = GraspFalloff(sigma=0.04, beta=0.6).rollout(start(), g)
        train.append(session(g, truth))
    m = GraspFalloff()
    assert m.fit(train) == dict(sigma=0.04, beta=0.6, release=None) and m.fit_info["train_m1_cm"] < 1e-9
    near = np.argmin(np.linalg.norm(cube() - gripper(ONE).tips[25, 0], axis=1))
    far = np.argmax(np.linalg.norm(cube() - gripper(ONE).tips[25, 0], axis=1))
    held = train[0].points[60] - cube()
    assert np.linalg.norm(held[near]) > 2 * np.linalg.norm(held[far])  # it really deforms


def test_grasp_falloff_limits():
    g = gripper(TWO)
    rigid = RigidFollow(alpha=1.0).rollout(start(), g)
    assert np.abs(GraspFalloff(sigma=1e3, beta=1.0).rollout(start(), g) - rigid).max() < 1e-9  # huge sigma = rigid
    back = GraspFalloff(sigma=0.04, beta=0.0).rollout(start(), g)
    assert np.abs(back[-1] - cube()).max() < 1e-15 and np.abs(back[50] - cube()).max() > 0.01  # beta 0 springs back
    # weight formula: a point exactly sigma from the fingertip at grasp start moves exp(-1/2) as far as the tip
    g1 = gripper(ONE)
    tip0 = g1.tips[25, 0]
    pts = np.stack([tip0, tip0 + [0.0, 0.0, 0.03]])
    st = d360.StartState(pts, d360.TABLE_Y, np.array([0.0, 1.0, 0.0]))
    pred = GraspFalloff(sigma=0.03, beta=0.5).rollout(st, g1)
    held, tip = pred[60] - pts, g1.tips[60, 0] - tip0
    assert np.allclose(held[0], tip) and np.allclose(held[1], np.exp(-0.5) * tip)
    assert np.allclose(pred[-1] - pts, 0.5 * held)  # beta scales the kept displacement


def test_grasp_falloff_regrasp_uses_current_positions():
    # arm 0 drags point A 5 cm along x and lets go; arm 1 then grasps A where it is now and moves it
    A0, C0 = np.array([0.0, 0.05, 0.0]), np.array([0.05, 0.05, 0.012])
    t = np.arange(T)[:, None]
    tip0 = A0 + np.clip((t - 30) / 15, 0, 1) * [0.05, 0, 0]
    tip1 = A0 + [0.05, 0, 0] + np.clip((t - 58) / 7, 0, 1) * [0, 0, -0.02]
    o = np.full((T, 2), 0.10)
    o[25:51, 0] = 0.05
    o[55:71, 1] = 0.05
    g = d360.GripperTrajectory(np.stack([tip0, tip1], 1), np.broadcast_to(np.eye(3), (T, 2, 3, 3)).copy(), o, 30)
    st = d360.StartState(np.stack([A0, C0]), d360.TABLE_Y, np.array([0.0, 1.0, 0.0]))
    assert grasps(g, st.points) == [(0, 25, 50), (1, 55, 70)]
    pred = GraspFalloff(sigma=0.01, beta=1.0).rollout(st, g)
    assert np.allclose(pred[50, 0], A0 + [0.05, 0, 0])
    assert np.allclose(pred[-1, 0] - pred[50, 0], [0, 0, -0.02])  # weight 1 at A's current position


def test_frame0_is_start_and_interface():
    g = gripper(TWO)
    truth = GraspFalloff(sigma=0.04, beta=0.6).rollout(start(), g)
    for name, cls in MODELS.items():
        m = cls()
        params = m.fit([session(g, truth)])
        m2 = cls(**params)  # fitted params rebuild the model
        pred = m2.rollout(start(), g, truth) if cls.oracle else m2.rollout(start(), g)
        assert pred.shape == truth.shape, name
        assert np.abs(pred[0] - cube()).max() < 1e-12, name


def partial_arm():
    """One arm closed 25-74 that squeezes below its usual closed level (0.035), wobbles open a little at
    40-42, opens part way at 55-59 (still below the midpoint, so the plain rule holds on) and closes again."""
    tips, _ = arm((0.025, 0.025), 25, 75, (0.05, 0, 0), (30, 50))
    o = np.full(T, 0.10)
    o[25:35], o[35:55], o[40:43], o[55:60], o[60:75] = 0.05, 0.035, 0.059, 0.07, 0.05
    return tips, o


def test_release_at_partial_opening():
    g = gripper([partial_arm()])
    c, o = metrics.opening_levels(g.openings[:, 0])
    assert 0.4 < (0.059 - 0.035) / (o - c) < 0.5 < 0.6 < (0.07 - 0.035) / (o - c) < 0.7  # rises above the minimum
    ends = {f: grasps(g, cube(), release=f) for f in RELEASE_FRACS}
    assert ends[None] == ends[0.8] == ends[0.7] == [(0, 25, 74)]  # plain rule: until the gripper opens
    assert ends[0.6] == ends[0.5] == [(0, 25, 54)]  # the partial opening at 55
    assert ends[0.4] == [(0, 25, 39)]  # the wobble at 40
    assert grasps(gripper(TWO), cube(), release=0.4) == grasps(gripper(TWO), cube())  # flat openings: no change


def test_release_fitted_to_departure():
    from models.grasp import departures, fit_release
    tips, o = partial_arm()
    tips[56:] += np.array([0.0, 0.01, 0.0]) * (np.arange(56, T) - 55)[:, None]  # moves off right after the partial opening
    g = gripper([(tips, o)])
    truth = GraspFalloff(sigma=0.04, beta=0.6, release=0.6).rollout(start(), g)
    s = session(g, truth)
    (a, st, dep), = departures(s)
    assert (a, st) == (0, 25) and 56 <= dep <= 57, dep  # the fingertip leaves its hold just after the partial opening
    f, loss = fit_release([s])
    assert f == 0.65 and loss[0.65] == abs(55 - dep) and loss[None] == 75 - dep and loss[0.4] == dep - 40, (f, loss)
    m = GraspFalloff()  # every model takes the fitted threshold, then fits its own numbers
    assert m.fit([s]) == dict(sigma=0.04, beta=0.6, release=0.65) and m.fit_info["train_m1_cm"] < 1e-9
    m = RigidFollow()
    p = m.fit([s])
    D = RigidFollow(release=0.65).held_shift(start(), g)
    dc = truth.mean(1) - truth[0].mean(0)
    assert p["release"] == 0.65 and np.isclose(p["alpha"], (D * dc).sum() / (D * D).sum()), p
    assert PivotFalloff().fit([s])["release"] == 0.65


def rot(theta, axis="y"):
    """(T, 3, 3) rotations by angles theta (T,) about the x or y axis."""
    c, s, o, z = np.cos(theta), np.sin(theta), np.ones_like(theta), np.zeros_like(theta)
    m = [c, z, s, z, o, z, -s, z, c] if axis == "y" else [o, z, z, z, c, -s, z, s, c]
    return np.stack(m, 1).reshape(-1, 3, 3)


def turning(arms_deg=(0,), angle=60.0, axis="y"):
    """Fingertips on the cube's side faces at the centroid's height (y = 2.5 cm), each at `deg` around the vertical
    axis; closed 25-70, they carry the cube's surface through `angle` degrees about `axis` through the centroid
    during frames 30-50, then let go (open from 71) and rise. Returns the gripper and the true points: the cube
    turned rigidly about its centroid."""
    c0 = cube().mean(0)
    t = np.arange(T)
    Ry = rot(np.radians(angle) * np.clip((t - 30) / 20, 0, 1), axis)
    arms = []
    for deg in arms_deg:
        r = np.radians(deg)
        side = c0 + 0.03 * np.array([np.cos(r), 0, np.sin(r)])  # 0.5 cm outside the face
        far = side + np.array([0.0, 0.10, 0.0])
        tips = np.where((t < 20)[:, None], far, (Ry @ (side - c0)) + c0)
        tips[71:] += np.array([0.0, 0.10, 0.0]) * ((t[71:] - 70) / 19)[:, None]
        o = np.full(T, 0.10)
        o[25:71] = 0.05
        arms.append((tips, o))
    return gripper(arms), np.einsum("tij,nj->tni", Ry, cube() - c0) + c0


def regrasp():
    """Arm 0 drags the cube's top +4 cm along x (closed 25-50); arm 1 then grasps the moved part (55-70) and drags it."""
    t = np.arange(T)[:, None]
    A0 = np.array([0.02, 0.055, 0.02])
    tip0 = A0 + np.clip((t - 30) / 15, 0, 1) * [0.04, 0, 0]
    tip1 = A0 + [0.04, 0, 0] + np.clip((t - 58) / 7, 0, 1) * [0, 0, -0.02]
    o = np.full((T, 2), 0.10)
    o[25:51, 0] = 0.05
    o[55:71, 1] = 0.05
    return d360.GripperTrajectory(np.stack([tip0, tip1], 1), np.broadcast_to(np.eye(3), (T, 2, 3, 3)).copy(), o, 30)


def test_pivot_equals_grasp_falloff_without_body_motion():
    assert grasps(regrasp(), cube()) == [(0, 25, 50), (1, 55, 70)]
    for g in (gripper(ONE), gripper(TWO), gripper([partial_arm()]), regrasp()):
        for f in (None, 0.6):
            b2 = GraspFalloff(sigma=0.03, beta=0.4, release=f).rollout(start(), g)
            b3 = PivotFalloff(alpha=0.0, gamma=0.0, sigma=0.03, beta=0.4, release=f).rollout(start(), g)
            assert np.abs(b3 - b2).max() < 1e-12


def test_pivot_centroid_carries_over_grasps():
    from models.pivot_falloff import body
    from models.grasp import tip_shift
    for g in (gripper(TWO), regrasp()):
        gr = grasps(g, cube())
        _, c = body(g, cube().mean(0), gr, alpha=0.3, gamma=0.0)
        want = cube().mean(0) + 0.3 * sum(tip_shift(g, a, s, e) for a, s, e in gr)  # B1's closed form
        assert np.abs(c - want).max() < 1e-12


def test_pivot_sequential_turns():
    """One arm turns the cube 30 degrees (grasp 25-45), lets go and slides on along the surface while open, then
    grasps again while still moving (55-75) and turns it 20 degrees more: the body keeps the first turn, the second
    adds to it, and the second grasp's point is where the turned body is now."""
    c0 = cube().mean(0)
    t = np.arange(T)
    tip_deg = np.interp(t, [0, 30, 40, 45, 55, 65, T - 1], [0, 0, 30, 30, 50, 70, 70])
    body_deg = np.where(t < 55, np.minimum(tip_deg, 30), 30 + tip_deg - 50)
    tips = c0 + 0.03 * rot(np.radians(tip_deg))[:, :, 0]  # the fingertip circles at 3 cm, turning the same way as rot()
    tips[:20] += [0.0, 0.10, 0.0]
    o = np.full(T, 0.10)
    o[25:46], o[55:76] = 0.05, 0.05
    g = gripper([(tips, o)])
    assert grasps(g, cube()) == [(0, 25, 45), (0, 55, 75)]
    truth = np.einsum("tij,nj->tni", rot(np.radians(body_deg)), cube() - c0) + c0
    pred = PivotFalloff(alpha=0.0, gamma=1.0, sigma=0.04, beta=0.5).rollout(start(), g)
    assert np.abs(pred - truth).max() < 1e-9, np.abs(pred - truth).max()


def test_pivot_recovers_rigid_rotation_about_the_centroid():
    for arms_deg, axis in (((0,), "y"), ((0, 180), "y"), ((0, 90), "y"), ((0, 90), "x")):
        # one arm; two arms on opposite sides; two arms at right angles; the same about the axis through arm 0,
        # which then stays put while only arm 1 shows the turn
        g, truth = turning(arms_deg, axis=axis)
        assert grasps(g, cube()) == [(a, 25, 70) for a in range(len(arms_deg))]
        pred = PivotFalloff(alpha=0.0, gamma=1.0, sigma=0.04, beta=0.5).rollout(start(), g)
        assert np.abs(pred - truth).max() < 1e-9, (arms_deg, np.abs(pred - truth).max())  # the grasped point tracks the tip exactly
        half = PivotFalloff(alpha=0.0, gamma=0.5, sigma=0.04, beta=0.5).rollout(start(), g)
        assert np.abs(half - truth).max() > 0.005  # half the turn is visibly wrong
    m = PivotFalloff()
    p = m.fit([session(*turning((0,)))])
    assert p["gamma"] == 1.0 and p["alpha"] == 0.0 and m.fit_info["train_m1_cm"] < 1e-7, (p, m.fit_info)
    assert p["tilt_keep"] == 1.0  # a yaw: nothing to settle, so the simpler setting is kept


def test_pivot_settles_when_let_go():
    c0 = cube().mean(0)
    g, truth = turning((0, 90), axis="x")  # a pure tilt about the horizontal x axis, let go at frame 71
    for keep in (0.0, 0.5):
        pred = PivotFalloff(alpha=0.0, gamma=1.0, sigma=0.04, beta=0.5, tilt_keep=keep).rollout(start(), g)
        assert np.abs(pred[:71] - truth[:71]).max() < 1e-9  # held: unchanged
        back = np.einsum("ij,nj->ni", rot(np.radians([60.0 * keep]), "x")[0], cube() - c0) + c0
        assert np.abs(pred[71:] - back).max() < 1e-9, keep  # let go: the tilt falls back to `keep` of itself
    g, truth = turning((0,), axis="y")  # a pure yaw stays
    pred = PivotFalloff(alpha=0.0, gamma=1.0, sigma=0.04, beta=0.5, tilt_keep=0.0, shift_keep=0.0).rollout(start(), g)
    assert np.abs(pred - truth).max() < 1e-9
    drag = [arm((0.025, 0.025), 25, 61, (0.05, 0.02, 0), (30, 50))]  # drags 5 cm along x and lifts 2 cm
    pred = PivotFalloff(alpha=0.4, gamma=0.0, sigma=0.04, beta=0.0, tilt_keep=0.25, shift_keep=0.5).rollout(start(), gripper(drag))
    assert np.abs(pred[61:] - (cube() + 0.4 * np.array([0.5 * 0.05, 0.25 * 0.02, 0]))).max() < 1e-12  # body only (beta 0)


def test_pivot_recovers_parameters():
    want = dict(alpha=0.4, gamma=0.75, tilt_keep=0.25, shift_keep=0.5, sigma=0.04, beta=0.6, release=None)
    train = []
    for g in (gripper(ONE), gripper(TWO), turning((0,), 40.0)[0]):
        train.append(session(g, PivotFalloff(**want).rollout(start(), g)))
    m = PivotFalloff()
    assert m.fit(train) == want and m.fit_info["train_m1_cm"] < 1e-9, (m.fit(train), m.fit_info)


def test_reference_rows():
    g = gripper(TWO)
    truth = GraspFalloff(sigma=0.04, beta=0.6).rollout(start(), g)
    s = session(g, truth)
    w0 = metrics.window(s.events, T)[0]
    mean = MeanPose().rollout(start(), g, truth)  # frozen at the time-average true pose of the window
    assert np.allclose(mean[1:], truth[w0:].mean(0)) and skill.score(mean, s)["motion_skill"] == 0.0
    shift = BodyShift().rollout(start(), g, truth)  # P[0] translated with the true centroid
    assert np.allclose(shift.mean(1), truth.mean(1))
    assert np.allclose(shift - shift.mean(1, keepdims=True), cube() - cube().mean(0))
    for t in (40, 55):  # and no other translation has a smaller squared error
        sq = lambda d: ((shift[t] + d - truth[t]) ** 2).sum()
        assert all(sq(0) < sq(d) for d in 1e-3 * np.eye(3)) and all(sq(0) < sq(-d) for d in 1e-3 * np.eye(3))
    noise = TruthNoise().rollout(start(), g, truth) - truth
    assert abs(noise[1:].std() - 0.001) < 5e-5 and abs(noise[1:].mean()) < 5e-5 and not noise[0].any()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
