"""S0 check, run on a Modal GPU: the environment, the data on the volume, and one bear frame through the autoencoder."""
import hashlib
import platform
import subprocess
import time

import numpy as np

from . import grid, paths
from .dataset import TrackedPointsDataset
from .points import load_tracked
from .vae import build_vae

BEAR = "163-bear"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def data_inventory():
    """Per bear session: frames, points, a digest of the tracked points (compare with the laptop's), files present."""
    out = {}
    for ep in range(10):
        d = paths.d360.episode_dir(BEAR, ep)
        p = load_tracked(BEAR, ep)
        out[ep] = dict(
            frames=int(p.shape[0]),
            points=int(p.shape[1]),
            sha=digest(p),
            robot=(d / "robot" / "robot.npy").stat().st_size,
            splats=sorted(f.name for f in (d / "splatfacto").glob("*.ply")),
        )
    return out


def run(variants=("released",)):
    import h5py
    import scipy
    import spconv
    import spconv.pytorch  # noqa: F401  (the S0 check)
    import torch
    from models.big_head import BigHeadRoundShim
    from models.build import normalize_latent
    from models.losses import compute_occupancy_loss, compute_occupancy_targets, compute_rgb_target

    dev = "cuda"
    report = dict(
        versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, spconv=spconv.__version__, numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__),
        gpu=torch.cuda.get_device_name(0),
        nvidia_smi=subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        data=data_inventory(),
        models={},
    )
    ds = TrackedPointsDataset([(BEAR, 0)])
    pos_mean, pos_std = ds.compute_norm_params()
    ds.pos_mean, ds.pos_std = pos_mean, pos_std
    item = ds[100]
    xyz, rgb = item["xyz"][None].to(dev), item["rgb"][None].to(dev)
    xyz_world = xyz * torch.as_tensor(pos_std, device=dev) + torch.as_tensor(pos_mean, device=dev)
    report["frame"] = dict(session=ds.files[0], frame=item["frame_idx"], points=int(xyz.shape[1]), n_tracked=item["n_tracked"], pos_mean=pos_mean.tolist(), pos_std=pos_std.tolist())
    for variant in variants:
        torch.manual_seed(0)
        model = build_vae(variant).to(dev)
        feats = {}
        model.decoder.up_finest.register_forward_hook(lambda m, i, o: feats.__setitem__("feat", o))
        r = dict(
            parameters_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            encoder_input_grid_zyx=list(model.encoder.spatial_shape),
            encoder_voxel_mm=[round(float(v) * 1000, 2) for v in model.encoder.voxel_sizes],
            decoder_levels=[list(s) for s in model.grid_shapes],
            finest_cell_mm=[round(float(v) * 1000, 2) for v in model.spacing_fine],
        )
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        mean, _ = model.encode(xyz, rgb, pos_mean=pos_mean, pos_std=pos_std)
        z = normalize_latent(mean, model.latent_split)
        out = model.decode(z)
        torch.cuda.synchronize()
        r["first_forward_s"] = round(time.time() - t, 2)
        levels = len(model.grid_shapes)
        occ_logits = [out[f"scene_occ_{i}"] for i in range(levels)]
        r["latent_shape"] = list(z.shape)
        r["latent_norm_geometry_colour"] = [round(float(z[:, :4].norm(dim=1).mean()), 4), round(float(z[:, 4:].norm(dim=1).mean()), 4)]
        r["outputs"] = {k: list(v.shape) for k, v in out.items()}
        r["all_finite"] = bool(all(torch.isfinite(v).all() for v in out.values()) and torch.isfinite(z).all())
        # the voxel part of the training loss, and one backward pass
        bmin, bmax = model.bounds_min_world, model.bounds_max_world
        targets = compute_occupancy_targets(xyz_world, bmin, bmax, model.grid_shapes)
        nx, ny, nz = model.grid_shapes[-1]
        loss = compute_occupancy_loss(occ_logits, targets, out["rgb_2"], compute_rgb_target(xyz_world, rgb, bmin, bmax, nx, ny, nz), targets[-1])[0]
        loss.backward()
        r["target_cells_per_level"] = [int(t_.sum()) for t_ in targets]
        r["target_matches_numpy_grid"] = bool(all(np.array_equal(t_[0, 0].cpu().numpy() > 0.5, grid.occupancy(xyz_world[0].cpu().numpy(), s[0])) for t_, s in zip(targets, model.grid_shapes)))
        r["voxel_loss"] = round(float(loss), 4)
        r["grad_finite"] = bool(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        r["train_step_peak_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        # the Gaussian head on the occupied finest cells: 16 Gaussians per cell, each within its cell's neighbourhood
        head = BigHeadRoundShim(feat_dim=model.decoder.channels[-1], K=16, shape="aniso").to(dev)
        seeds = (targets[-1][:, 0] > 0.5).nonzero()
        vsize = (bmax - bmin) / torch.tensor([nx, ny, nz], device=dev)
        with torch.no_grad():
            g = head(feats["feat"], seeds, bmin, vsize)[1]
        centre = bmin + (seeds[:, [3, 2, 1]].float() + 0.5) * vsize
        r["head"] = dict(seed_cells=int(seeds.shape[0]), gaussians=int(g["xyz"].shape[0] * g["xyz"].shape[1]), max_offset_cells=round(float(((g["xyz"] - centre[:, None]).abs() / vsize).max()), 3))
        # timing once warm
        with torch.no_grad():
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(5):
                model.decode(normalize_latent(model.encode(xyz, rgb, pos_mean=pos_mean, pos_std=pos_std)[0], model.latent_split))
            torch.cuda.synchronize()
        r["warm_forward_ms"] = round((time.time() - t) / 5 * 1000, 1)
        report["models"][variant] = r
        del model, head, out, loss, feats
        torch.cuda.empty_cache()
    return report


def gsplat_check():
    """gsplat's CUDA extension is built into the image and rasterises a few Gaussians."""
    import gsplat
    import torch

    dev = "cuda"
    n = 1000
    torch.manual_seed(0)
    means = torch.randn(n, 3, device=dev) * 0.1 + torch.tensor([0.0, 0.0, 1.0], device=dev)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
    k = torch.tensor([[200.0, 0, 64], [0, 200.0, 64], [0, 0, 1]], device=dev)
    img, alpha, _ = gsplat.rasterization(means, quats, torch.full((n, 3), 0.01, device=dev), torch.full((n,), 0.8, device=dev), torch.rand(n, 3, device=dev), torch.eye(4, device=dev)[None], k[None], 128, 128)
    return dict(gsplat=gsplat.__version__, image=list(img.shape), alpha_mean=round(float(alpha.mean()), 4), finite=bool(torch.isfinite(img).all()))
