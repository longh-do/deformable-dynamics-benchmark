"""Slim autoencoder trainer for Deform360: the terms of the released trainer that need only the point cloud.

The released `scripts/train_vae.py` cannot run on Deform360 (it needs packed camera episodes for its background bank,
render targets and validation). This file keeps, with the same weights and schedule shape, the terms of its `step`
that read nothing but points:

    occupancy and colour at every decoder level     models/losses.py::compute_occupancy_loss
    robot class trained to stay empty               10 x, the released "minimal" recipe (no robot labels)
    object class                                    10 x, binary cross-entropy at every level
    Gaussian head: local Chamfer to the points      models/seed_upsample.py::local_chamfer_loss, kernel 3
    latent consistency                              100 x, full cloud against a random half of it

and leaves out the render, depth, carving and tactile terms. As released: batch of one frame, latent noise up to 0.03
in training, AdamW 2e-4 -> 1e-5, gradient clip 10, and three phases (voxel terms only; autoencoder frozen while the head
starts; both together with the Chamfer term at 0.3).

Not in the released trainer: each training cloud is, with probability `aug`, turned about the vertical axis and moved
on the table (ws360/augment.py), and progress is judged by the round trip of a held-out session (ws360/roundtrip.py).

Only runs where spconv is installed (the Modal image): `modal run modal_app.py::train --name <run> ...`.
"""
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import grid
from .augment import rotate_shift
from .dataset import OBJECT_RGB, TrackedPointsDataset
from .vae import build_vae

BEAR = "163-bear"
MAX_SEEDS = 100000  # as released
DEFAULTS = dict(
    variant="released3",
    train=[0, 1, 2, 3, 5, 6, 7, 8],  # sessions the autoencoder may see: never the fold's test session
    val=9,  # held-out session for the round trip during training (not the test session either)
    epochs=40,
    iters=500,  # steps per epoch
    phase_a=4,  # epochs with the voxel terms only
    phase_b=2,  # epochs with the autoencoder frozen and the Gaussian head alone
    lr=2e-4,
    min_lr=1e-5,
    warmup=500,  # steps
    aug=0.5,  # share of training clouds that are rotated and shifted
    K=16,  # Gaussians per finest cell
    val_interval=2,  # epochs between round trips of the held-out session
    val_frames=16,
    workers=4,
    seed=0,
)


def build(variant, K, device):
    """(autoencoder, Gaussian head, dict that receives the finest decoder features of the last decode)."""
    from models.big_head import BigHeadRoundShim

    model = build_vae(variant).to(device)
    head = BigHeadRoundShim(feat_dim=model.decoder.channels[-1], K=K, shape="aniso").to(device)
    features = {}
    model.decoder.up_finest.register_forward_hook(lambda mod, i, o: features.__setitem__("feat_2", o))
    return model, head, features


def state(model, head, features, pos_mean, pos_std, device):
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
    return SimpleNamespace(model=model, head=head, features=features, device=device, pos_mean=t(pos_mean), pos_std=t(pos_std), rgb=t(OBJECT_RGB).view(1, 1, 3))


def encode(m, xyz_world):
    """Normalised latent (1, 8, 32, 32, 32) of one cloud (1, N, 3) in metres, grid frame."""
    from models.build import normalize_latent

    xyz = (xyz_world - m.pos_mean) / m.pos_std
    rgb = m.rgb.expand(1, xyz.shape[1], 3)
    return normalize_latent(m.model.encode(xyz, rgb, pos_mean=m.pos_mean, pos_std=m.pos_std)[0], m.model.latent_split)


def step(m, xyz_world, train, seed_active, chamfer_w):
    """Loss of one frame. Returns (total, dict of the weighted terms as floats)."""
    from models.cached_robot_labels import masked_robot_bce
    from models.losses import compute_occupancy_loss, compute_occupancy_targets, compute_rgb_target, rasterize_object_voxel_masks_multi
    from models.seed_upsample import local_chamfer_loss

    model, dev = m.model, m.device
    m.features.pop("feat_2", None)
    n = xyz_world.shape[1]
    rgb = m.rgb.expand(1, n, 3)
    mean = encode(m, xyz_world)
    z = mean + torch.randn_like(mean) * (torch.rand(1).item() * 0.03) if train else mean
    out = model.decode(z)
    levels = len(model.grid_shapes)
    occ_logits, robot_logits, object_logits = ([out[f"{k}_{i}"] for i in range(levels)] for k in ("scene_occ", "tac_occ", "signal"))
    bmin, bmax = model.bounds_min_world, model.bounds_max_world
    occ_targets = compute_occupancy_targets(xyz_world, bmin, bmax, model.grid_shapes)
    nx, ny, nz = model.grid_shapes[-1]
    rgb_target = compute_rgb_target(xyz_world, rgb, bmin, bmax, nx, ny, nz)
    is_object = torch.ones(1, n, dtype=torch.bool, device=dev)  # Deform360 clouds hold only the object
    object_grids = rasterize_object_voxel_masks_multi(xyz_world, is_object, bmin, bmax - bmin, [(s[2], s[1], s[0]) for s in model.grid_shapes])
    parts = dict(occ=compute_occupancy_loss(occ_logits, occ_targets, out["rgb_2"], rgb_target, occ_targets[-1], rgb_weight=1.0)[0])
    parts["robot"] = 10.0 * sum(masked_robot_bce(l, torch.zeros_like(l), torch.ones_like(l)) for l in robot_logits) / levels
    cloth = 0.0
    for logit, g in zip(object_logits, object_grids):
        t = g.float()
        pw = ((t.numel() - t.sum()) / t.sum().clamp(min=1.0)).clamp(max=20.0)
        cloth = cloth + F.binary_cross_entropy_with_logits(logit, t, pos_weight=pw.expand_as(logit))
    parts["object"] = 10.0 * cloth / levels
    if seed_active:
        # Seeds = cells the decoder calls occupied, plus the truly occupied ones half of the time (the released
        # `use_gt` draw). The released trainer splits seeds and points into object, robot and table classes and compares
        # class with class; a Deform360 cloud is all object, and the union of its three classes' seeds is this set.
        occupied = occ_logits[-1].detach() > 0
        if train and torch.rand(1).item() < 0.5:
            occupied = occupied | (occ_targets[-1] > 0.5)
        seeds = occupied.squeeze(1).nonzero()
        if seeds.shape[0] > MAX_SEEDS:
            seeds = seeds[torch.randperm(seeds.shape[0], device=dev)[:MAX_SEEDS]]
        if seeds.shape[0] > 0:
            vsize = (bmax - bmin) / torch.tensor([nx, ny, nz], device=dev, dtype=bmin.dtype)
            r = m.head(m.features["feat_2"], seeds, bmin, vsize)[0]
            # the released call is two_round_chamfer_loss(..., round2_weight=0.0)[0], which is this value computed twice
            parts["chamfer"] = chamfer_w * local_chamfer_loss(seeds, r["xyz"], r["rgb"], xyz_world, rgb, bmin, vsize, fine_shape=(nz, ny, nx), rgb_weight=0.1, kernel=3, bwd_weight=1.0)
    half = torch.randperm(n, device=dev)[: max(1, n // 2)]
    mean2 = encode(m, xyz_world[:, half])
    occ_mask = model.encoder._compute_bottleneck_occ_mask(xyz_world.reshape(-1, 3), batch_size=1)
    parts["consistency"] = 100.0 * F.mse_loss(mean[occ_mask.expand_as(mean)], mean2[occ_mask.expand_as(mean2)])
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def lr_at(step_i, total, warmup, lr, min_lr):
    if step_i < warmup:
        return lr * (step_i + 1) / warmup
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, (step_i - warmup) / max(1, total - warmup))))


def save(path, m, optimizer, epoch, cfg):
    tmp = path.with_name("." + path.name)
    torch.save(
        dict(
            model_state_dict=m.model.state_dict(),
            seed_head_state_dict=m.head.state_dict(),
            new_head=m.head.export_spec(),
            optimizer_state_dict=optimizer.state_dict(),
            epoch=epoch,
            pos_mean=m.pos_mean.cpu().numpy(),
            pos_std=m.pos_std.cpu().numpy(),
            args=dict(grid=[grid.LATENT] * 3, x_range=grid.X_RANGE, y_range=grid.Y_RANGE, z_range=grid.Z_RANGE),
            cfg=cfg,
        ),
        tmp,
    )
    tmp.replace(path)


def load(path, device="cuda"):
    """The trainer state of a checkpoint, in eval mode, and the checkpoint itself."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model, head, features = build(ck["cfg"]["variant"], ck["cfg"]["K"], device)
    model.load_state_dict(ck["model_state_dict"])
    head.load_state_dict(ck["seed_head_state_dict"])
    m = state(model.eval(), head.eval(), features, ck["pos_mean"], ck["pos_std"], device)
    return m, ck


def run(cfg, commit=lambda: None):
    """Train; cfg overrides DEFAULTS and names the output folder `out`. Resumes from `out/latest.pth` when it exists."""
    from . import roundtrip

    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = "cuda"
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    assert cfg["val"] not in cfg["train"], "the held-out session is in the training set"
    ds = TrackedPointsDataset([(BEAR, k) for k in cfg["train"]])
    model, head, features = build(cfg["variant"], cfg["K"], dev)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=cfg["lr"], weight_decay=1e-4)
    latest, start = out / "latest.pth", 0
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        head.load_state_dict(ck["seed_head_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        pos_mean, pos_std, start = ck["pos_mean"], ck["pos_std"], ck["epoch"] + 1
        print(f"resumed {latest} after epoch {ck['epoch']}", flush=True)
    else:
        pos_mean, pos_std = ds.compute_norm_params()
        (out / "cfg.json").write_text(json.dumps(cfg, indent=1))
    m = state(model, head, features, pos_mean, pos_std, dev)
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=cfg["workers"], pin_memory=True, drop_last=True, persistent_workers=cfg["workers"] > 0)
    val = roundtrip.Session(BEAR, cfg["val"])
    val_frames = val.spread(cfg["val_frames"])
    total, it = cfg["epochs"] * cfg["iters"], iter(loader)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    row = {}
    for epoch in range(start, cfg["epochs"]):
        seed_active, phase_b = epoch >= cfg["phase_a"], cfg["phase_a"] <= epoch < cfg["phase_a"] + cfg["phase_b"]
        chamfer_w = 1.0 if epoch < cfg["phase_a"] + cfg["phase_b"] else 0.3
        model.requires_grad_(not phase_b)
        (model.eval if phase_b else model.train)()
        head.train()
        sums, skipped, t0 = {}, 0, time.time()
        torch.cuda.reset_peak_memory_stats()
        for i in range(cfg["iters"]):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(epoch * cfg["iters"] + i, total, cfg["warmup"], cfg["lr"], cfg["min_lr"])
            xyz = batch["xyz"].to(dev, non_blocking=True)
            if torch.rand(1).item() < cfg["aug"]:
                xyz = rotate_shift(xyz[0])[0][None]
            loss, parts = step(m, xyz, True, seed_active, chamfer_w)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            optimizer.zero_grad(set_to_none=True)
            if not loss.requires_grad or not bool(torch.isfinite(loss.detach())):
                skipped += 1
                continue
            loss.backward()
            if not bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 10.0))):
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                continue
            optimizer.step()
        row = dict(epoch=epoch, phase="A" if not seed_active else "B" if phase_b else "C", lr=optimizer.param_groups[0]["lr"], s_per_step=(time.time() - t0) / cfg["iters"], peak_GB=torch.cuda.max_memory_allocated() / 2**30, skipped=skipped)
        row["train"] = {k: v / cfg["iters"] for k, v in sums.items()}
        if seed_active and (epoch % cfg["val_interval"] == 0 or epoch == cfg["epochs"] - 1):
            model.eval(), head.eval()
            row["val"] = val.score(m, val_frames)
            save(out / f"epoch_{epoch:03d}.pth", m, optimizer, epoch, cfg)
        save(latest, m, optimizer, epoch, cfg)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        commit()
        v = row.get("val")
        print(
            f"[ep {epoch} {row['phase']}] " + " ".join(f"{k} {x:.4f}" for k, x in row["train"].items()) + f" | {row['s_per_step']:.2f} s/step, {row['peak_GB']:.1f} GB"
            + (" | val " + roundtrip.line(v) if v else ""),
            flush=True,
        )
    return row
