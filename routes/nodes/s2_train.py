"""Stage 2: train the node-state stepper on the training sessions of one fold, roll it out open loop on
the held-out session from frame 0, and write pred/<variant>/<mode>_test<k>.npz (contract: ../README.md).

The test session contributes only its frame-0 points and its gripper trajectory (s2_data.inputs);
training targets are oracle node states of the training sessions (s2_data.oracle_state). No early
stopping and no normalisation fitted on the test session: the schedule is fixed in advance.

Training: windows of H model calls (each C sub-steps of s frames) from random start frames, the model's own predictions
fed back (rollout training) with H growing over the schedule; noise on the starting state; loss =
mean point distance on a random subset of each session's tracked points (decoded through the fixed
weights), summed over the window. Augmentation: random node sets (farthest-point sampling started at
a random point) per training session, and mirror images of the scene.

Usage: .venv/bin/python -I s2_train.py --mode onearm --test 4 [--variant v1] [--device mps]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import nodes as nd  # noqa: E402
import s2_data as D  # noqa: E402
from models.grasp import grasps as grasp_list  # noqa: E402  (worker 1: closed + within 1.5 cm of the frame-0 surface)
from models import MODELS as W1_MODELS  # noqa: E402  (worker 1 baselines, used as an optional prior)
from s2_model import logmap  # noqa: E402
from s2_model import NodeGNN, NodeStepper  # noqa: E402


def inputs_tensors(P0, tips, rots, openings, K, sigma, start=None, n_pts=1024, rng=None, dev="cpu", prior=None):
    """Model-visible tensors of one session: frame-0 points (and the nodes/weights built from them)
    and the gripper trajectory. The same function serves training and test sessions."""
    nodes = None if start is None else nd.fps(P0, K, start=start)
    m = nd.NodeModel(P0, K, sigma_scale=sigma, nodes=nodes)
    closed = C.metrics.closed_per_arm(openings, D.GRASP_FRAC)
    A = tips.shape[1]
    pad = lambda x: np.concatenate([x, np.zeros(x.shape[:1] + (2 - A,) + x.shape[2:])], 1) if A < 2 else x
    sel = np.arange(len(P0)) if n_pts is None else (rng or np.random.default_rng(0)).choice(len(P0), min(n_pts, len(P0)), replace=False)
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    eye = np.broadcast_to(np.eye(3), rots.shape[:1] + (1, 3, 3))
    gact, gst0 = np.zeros((len(tips), 2)), np.full((len(tips), 2), -1)
    for a_, s0, e0 in grasp_list(type("G", (), dict(tips=tips, openings=openings))(), P0):
        gact[s0:e0 + 1, a_], gst0[s0:e0 + 1, a_] = 1.0, s0
    if prior is not None:  # worker 1's grasp-falloff rollout from the same model-visible inputs, in node-state form
        st = C.d360.StartState(points=P0, table_y=C.d360.TABLE_Y, up=np.array([0.0, 1.0, 0.0]))
        gr = C.d360.GripperTrajectory(tips=tips, rots=rots, openings=openings, fps=30)
        pR, pt, pU = D.oracle_state(m, W1_MODELS["grasp_falloff"](**prior).rollout(st, gr))
    S = dict(g=f(m.g), tips=f(pad(tips)), rots=f(np.concatenate([rots, eye], 1) if A < 2 else rots),
             gact=f(gact), gstart=torch.tensor(gst0, device=dev),
             open=f(pad(openings)), closed=f(pad(closed.astype(float))),
             present=torch.tensor([True] * A + [False] * (2 - A), device=dev), P0s=f(P0[sel]), Ws=f(m.W[sel]),
             table_y=float(C.d360.TABLE_Y), T=len(tips))
    if prior is not None:
        S.update(pR=f(pR), pt=f(pt), pU=f(pU))
    return S, m, sel


def training_session(s, K, sigma, start, mirror, rng, dev, n_pts=1024, prior=None):
    """Inputs plus training targets for one TRAINING session (optionally mirrored): oracle node states
    (to start rollout windows mid-session) and the true points of the sampled subset (the loss target)."""
    P0, Y, tips, rots = s.points[0].copy(), s.points.copy(), s.tips.copy(), s.rots.copy()
    if mirror:  # reflect across the vertical plane x = mean x of frame 0 (physics is mirror symmetric)
        cx = P0[:, 0].mean()
        flip = lambda X: np.concatenate([2 * cx - X[..., :1], X[..., 1:]], -1)
        P0, Y, tips = flip(P0), flip(Y), flip(tips)
        Mr = np.diag([-1.0, 1.0, 1.0])
        rots = Mr @ rots @ Mr  # proper rotation again (gripper treated as mirror symmetric)
    S, m, sel = inputs_tensors(P0, tips, rots, s.openings, K, sigma, start=start, n_pts=n_pts, rng=rng, dev=dev, prior=prior)
    R, t, U = D.oracle_state(m, Y)
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    S.update(R=f(R), t=f(t), U=f(U), Ys=f(Y[:, sel]))
    S["Pn"] = torch.einsum("tij,tkj->tki", S["R"], S["g"][None] + S["U"]) + S["t"][:, None]  # oracle node positions (grasp memory)
    return S


def chunk_inputs(S, idx, stride, C):
    """Gripper inputs for chunks starting at frames idx (B,): fingertips, openings and closed flags at
    t, t + s, ..., t + C s (clamped to the session), fingertips at t - s, rotations at t and t + C s."""
    T = S["T"]
    fr = (idx[:, None] + stride * torch.arange(C + 1, device=idx.device)[None]).clamp(0, T - 1)  # (B, C+1)
    im = (idx - stride).clamp(0, T - 1)
    return S["tips"][fr], S["tips"][im], S["rots"][fr[:, 0]], S["rots"][fr[:, -1]], S["open"][fr], S["closed"][fr]


def grasp_memory(S, idx, stride, C, Pn):
    """(B, K, 2, 8) per node and arm: where the node would be now and at the chunk end if it had moved
    rigidly with the gripper since the current grasp started, its distance to the fingertip at the grasp
    start, and whether a grasp is active. Pn (T, K, 3): node world positions per frame (oracle in
    training, the model's own prediction in a rollout)."""
    T = S["T"]
    i0 = idx.clamp(0, T - 1)
    i1 = (idx + stride * C).clamp(0, T - 1)
    act = S["gact"][i0]  # (B, 2)
    gs = S["gstart"][i0].clamp(min=0)  # (B, 2)
    p_g = Pn[gs]  # (B, 2, K, 3) node positions at each arm's grasp start
    arm = torch.arange(2, device=gs.device)[None].expand_as(gs)
    tip_g, rot_g = S["tips"][gs, arm], S["rots"][gs, arm]  # each arm at its own grasp start: (B, 2, 3), (B, 2, 3, 3)
    loc = torch.einsum("baji,bakj->baki", rot_g, p_g - tip_g[:, :, None])  # offsets in the gripper frame at grasp start
    tgt = lambda i: S["tips"][i][:, :, None] + torch.einsum("baij,bakj->baki", S["rots"][i], loc)
    d0 = (p_g - tip_g[:, :, None]).norm(dim=-1)  # (B, 2, K)
    out = torch.cat([tgt(i0), tgt(i1), d0[..., None], act[:, :, None, None].expand(-1, -1, p_g.shape[2], 1)], -1)
    return (out * act[:, :, None, None]).permute(0, 2, 1, 3)  # zero when no grasp is active


def step(net, S, state, prev, idx, stride, Pn=None):
    """One model call (C sub-steps) for a batch of start frames idx of session S. Returns lists of C states."""
    R, t, U = state
    Rp, tp, Up = prev
    B = len(idx)
    tips, tip_p, grot, grot_e, opens, closed = chunk_inputs(S, idx, stride, net.C)
    pres = S["present"].expand(B, -1)
    gmem = grasp_memory(S, idx, stride, net.C, S["Pn"] if Pn is None else Pn) if net.grasp_mem else None
    pri = prior_increments(S, idx, stride, net.C) if net.prior else None
    return net(S["g"].expand(B, -1, -1), R, t, U, Rp, tp, Up, tips, tip_p, grot, grot_e, opens, closed, pres,
               torch.full((B,), S["table_y"], device=R.device), gmem, pri)


def prior_increments(S, idx, stride, C):
    """The prior's motion over the chunk, relative to the chunk start, in the prior's body frame:
    (B, C, 6) rotation vector + centroid shift, and (B, K, C, 3) node displacement changes."""
    T = S["T"]
    i0 = idx.clamp(0, T - 1)
    fr = (idx[:, None] + stride * torch.arange(1, C + 1, device=idx.device)[None]).clamp(0, T - 1)  # (B, C)
    gbar = S["g"].mean(0)
    R0, Rf = S["pR"][i0], S["pR"][fr]  # (B, 3, 3), (B, C, 3, 3)
    c0 = torch.einsum("bij,j->bi", R0, gbar) + S["pt"][i0]
    cf = torch.einsum("bcij,j->bci", Rf, gbar) + S["pt"][fr]
    dth = logmap(torch.einsum("bji,bcjk->bcik", R0, Rf))
    dc = torch.einsum("bji,bcj->bci", R0, cf - c0[:, None])
    du = (S["pU"][fr] - S["pU"][i0][:, None]).permute(0, 2, 1, 3)
    return torch.cat([dth, dc], -1), du


def points(S, R, t, U):
    """Decode the sampled points of S for a batch of states."""
    Xb = S["P0s"] + torch.einsum("nk,bki->bni", S["Ws"], U)
    return torch.einsum("bij,bnj->bni", R, Xb) + t[:, None]


def make_net(args):
    if args.arch == "gnn":
        return NodeGNN(d=args.d, layers=args.layers, chunk=args.chunk, grasp_mem=args.grasp_mem, dropout=args.dropout,
                       prior=args.prior is not None, rigid_simple=getattr(args, "rigid_simple", False))
    return NodeStepper(d=args.d, layers=args.layers, chunk=args.chunk, grasp_mem=args.grasp_mem, restpos=not args.no_restpos,
                       dropout=args.dropout, prior=args.prior is not None)


def train(sessions, args, dev, log, n_extra=0):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = make_net(args).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.iters, pct_start=max(0.05, 3 / args.iters))
    # pool of session variants (node sets, mirror), rebuilt every `refresh` iterations
    def build_pool():
        pool = []
        for s in sessions:
            for _ in range(args.node_sets):
                pool.append(training_session(s, args.K, args.sigma, start=int(rng.integers(len(s.points[0]))),
                                             mirror=bool(rng.random() < 0.5), rng=rng, dev=dev, prior=args.prior_params))
        return pool
    n_bear = len(sessions) - n_extra

    def pool_weights():
        # bear training sessions get `bear_frac` of the draws, extra objects share the rest
        w = np.array([args.bear_frac / n_bear] * (n_bear * args.node_sets)
                     + ([(1 - args.bear_frac) / n_extra] * (n_extra * args.node_sets) if n_extra else []), dtype=float)
        return w / w.sum()
    pool = build_pool()
    pool_p = pool_weights()
    t0 = time.time()
    for it in range(args.iters):
        if it and it % args.refresh == 0:
            pool = build_pool()
        frac = it / args.iters
        H = int(min(args.H_max, max(1, round(args.H_max ** min(1.0, frac / 0.7)))))  # 1 -> H_max over 70% of training
        loss_tot = 0.0
        opt.zero_grad()
        for S in rng.choice(pool, args.batch_sessions, replace=False, p=pool_p):
            T, Cn = S["T"], args.chunk
            s_ = int(rng.choice(args.train_strides)) if args.train_strides else args.stride  # speed augmentation
            hi = max(1, T - H * Cn * s_)
            idx = torch.tensor(rng.integers(0, hi, args.batch), device=dev)
            prev_idx = (idx - s_).clamp(0, T - 1)
            state = (S["R"][idx], S["t"][idx], S["U"][idx] + torch.randn_like(S["U"][idx]) * args.noise)
            prev = (S["R"][prev_idx], S["t"][prev_idx], S["U"][prev_idx] + torch.randn_like(S["U"][idx]) * args.noise)
            loss = 0.0
            for j in range(H):
                Rs, ts, Us = step(net, S, state, prev, idx, s_)
                for c in range(Cn):
                    f = (idx + (c + 1) * s_).clamp(0, T - 1)
                    X = points(S, Rs[c], ts[c], Us[c])
                    loss = loss + (X - S["Ys"][f]).norm(dim=-1).mean()  # true points of the subset
                idx = (idx + Cn * s_).clamp(0, T - 1)
                prev = (Rs[-2], ts[-2], Us[-2]) if Cn > 1 else state
                state = (Rs[-1], ts[-1], Us[-1])
            loss = loss / (H * Cn)
            loss.backward()
            loss_tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0 or it == args.iters - 1:
            log(f"it {it:5d}  H {H:3d}  loss {loss_tot / args.batch_sessions * 1000:.3f} mm  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f} s")
    return net


@torch.no_grad()
def rollout(net, start, grip, args, dev):
    """Open loop from frame 0 using only d360.model_inputs (frame-0 points, gripper trajectory)."""
    S, m, _ = inputs_tensors(start.points, grip.tips, grip.rots, grip.openings, args.K, args.sigma, n_pts=1, dev=dev,
                             prior=getattr(args, "prior_params", None))
    T, s_ = len(grip.tips), args.stride
    eye = torch.eye(3, device=dev)[None]
    state = prev = (eye, torch.zeros(1, 3, device=dev), torch.zeros(1, args.K, 3, device=dev))
    frames, Rs, ts, Us = [0], [state[0][0]], [state[1][0]], [state[2][0]]
    Pn = S["g"][None].repeat(T, 1, 1)  # predicted node positions per frame (held until the next prediction)
    while frames[-1] < T - 1:  # the last chunk may pass the end (gripper clamped there), then interpolated back
        Rc, tc, Uc = step(net, S, state, prev, torch.tensor([frames[-1]], device=dev), s_, Pn)
        f0 = frames[-1]
        for c in range(net.C):
            frames.append(f0 + (c + 1) * s_)
            Rs.append(Rc[c][0]), ts.append(tc[c][0]), Us.append(Uc[c][0])
            pos = torch.einsum("ij,kj->ki", Rc[c][0], S["g"] + Uc[c][0]) + tc[c][0]
            Pn[min(frames[-1], T - 1):] = pos
        prev = (Rc[-2], tc[-2], Uc[-2]) if net.C > 1 else state
        state = (Rc[-1], tc[-1], Uc[-1])
    from scipy.spatial.transform import Rotation, Slerp
    R, t, U = (torch.stack(x).cpu().double().numpy() for x in (Rs, ts, Us))
    fr, allf = np.array(frames), np.arange(T)
    Ri = Slerp(fr, Rotation.from_matrix(R))(allf).as_matrix()
    ti = np.stack([np.interp(allf, fr, t[:, a]) for a in range(3)], 1)
    Uf = U.reshape(len(fr), -1)
    Ui = np.stack([np.interp(allf, fr, Uf[:, j]) for j in range(Uf.shape[1])], 1).reshape(T, args.K, 3)
    return D.decode(m, Ri, ti, Ui), dict(R=Ri, t=ti, U=Ui)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=list(C.MODES))
    ap.add_argument("--test", type=int, required=True)
    ap.add_argument("--train", default="", help="comma list; default: the other sessions of the mode")
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--out_root", default="pred", help="pred (contract files) or dev (development runs)")
    ap.add_argument("--K", type=int, default=D.K_DEFAULT)
    ap.add_argument("--sigma", type=float, default=D.SIGMA_DEFAULT)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=4, help="sub-steps predicted per model call")
    ap.add_argument("--train_strides", default="", help="e.g. 2,3,4: sample the training stride per batch (test uses --stride)")
    ap.add_argument("--H_max", type=int, default=8, help="model calls per training window at the end of the curriculum")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batch_sessions", type=int, default=2)
    ap.add_argument("--node_sets", type=int, default=2)
    ap.add_argument("--refresh", type=int, default=500)
    ap.add_argument("--noise", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="other Deform360 objects to add to training (downloaded with data_extra.py)")
    ap.add_argument("--bear_frac", type=float, default=0.5, help="share of training draws from the bear sessions when --extra is used")
    ap.add_argument("--grasp_mem", action="store_true", help="node inputs: positions if rigidly held since the grasp started")
    ap.add_argument("--no_restpos", action="store_true", help="drop the node's frame-0 position on the body (where-on-the-bear feature)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--arch", default="tf", choices=["tf", "gnn"])
    ap.add_argument("--rigid_simple", action="store_true", help="gnn: rigid motion from a few physical inputs only")
    ap.add_argument("--prior", default=None, choices=[None, "b2"], help="learn corrections to worker 1's grasp-falloff (fold's own fitted parameters)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.train_strides = [int(x) for x in args.train_strides.split(",")] if args.train_strides else []
    dev = torch.device(args.device)
    train_eps = [int(x) for x in args.train.split(",")] if args.train else [e for e in C.MODES[args.mode] if e != args.test]
    assert args.test not in train_eps
    args.prior_params = None
    if args.prior == "b2":  # grasp-falloff parameters worker 1 fitted on this fold's training sessions (never the test session)
        r = json.loads((C.DEFORM / "results" / "grasp_falloff" / f"{args.mode}_test{args.test}.json").read_text())
        assert args.test not in r["train_sessions"]
        args.prior_params = r["params"]
    out_dir = HERE / args.out_root / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.mode}_test{args.test}.log"
    logf = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"train {train_eps} -> test {args.test}; args {vars(args)}")
    sessions = [C.load(e) for e in train_eps]
    extra = []
    if args.extra:
        import s2_extra as X
        for obj in args.extra.split(","):
            for ep in X.episodes(obj):
                e = X.load_extra(obj, ep)
                if e is not None and e.events["near"] is not None:
                    extra.append(e)
        log(f"extra training sessions: {len(extra)} from {args.extra}")
    t0 = time.time()
    net = train(sessions + extra, args, dev, log, n_extra=len(extra))
    fit_s = time.time() - t0
    s = C.load(args.test)
    start, grip = C.d360.model_inputs(s)  # the only test-session data the model sees
    t0 = time.time()
    pred, st = rollout(net.eval(), start, grip, args, dev)
    roll_s = time.time() - t0
    sc = C.scores(pred, s)
    log(f"test s{args.test}: M1 {sc['m1']:.3f}  top5 {sc['m7_top']:.3f}  rest {sc['m7_rest']:.3f}  M4 {sc['m4']:.3f} cm")
    meta = dict(route="nodes", variant=args.variant, mode=args.mode, test_session=args.test, train_sessions=train_eps,
                extra_data=(args.extra or "none"), hardware=f"{platform.machine()} {args.device} (torch {torch.__version__})",
                fit_seconds=fit_s, rollout_seconds=roll_s,
                notes=f"node-state transformer stepper, K={args.K} sigma={args.sigma} stride={args.stride}; open loop from frame 0; args {vars(args)}")
    np.savez_compressed(out_dir / f"{args.mode}_test{args.test}.npz", points=pred.astype(np.float32), identity=np.array(True),
                        meta=np.array(json.dumps(meta)))
    torch.save(net.state_dict(), out_dir / f"{args.mode}_test{args.test}.pt")
    (out_dir / f"{args.mode}_test{args.test}.json").write_text(json.dumps(dict(meta=meta, args=vars(args), scores={k: v for k, v in sc.items() if k != "m1_frames"},
                                                                                m1_frames=sc["m1_frames"]), indent=1))


if __name__ == "__main__":
    main()


def load_saved(json_path, dev="cpu"):
    """Rebuild a trained model and its args from <run>.json + <run>.pt (written by main())."""
    d = json.loads(Path(json_path).read_text())
    if "args" in d:
        args = d["args"]
    else:  # older runs: args only inside the notes string
        txt = d["meta"]["notes"].split("args ")[1]
        args = json.loads(txt.replace("'", '"').replace("True", "true").replace("False", "false").replace("None", "null"))
    defaults = dict(grasp_mem=False, no_restpos=False, dropout=0.0, arch="tf", prior=None, prior_params=None, train_strides=[],
                    rigid_simple=False, extra="", bear_frac=0.5)
    A = type("A", (), {**defaults, **args})
    if A.prior == "b2" and not A.prior_params:
        meta = d["meta"]
        A.prior_params = json.loads((C.DEFORM / "results" / "grasp_falloff" / f"{meta['mode']}_test{meta['test_session']}.json").read_text())["params"]
    net = make_net(A)
    net.load_state_dict(torch.load(Path(json_path).with_suffix(".pt"), map_location=dev))
    return net.to(dev).eval(), A, d["meta"]

