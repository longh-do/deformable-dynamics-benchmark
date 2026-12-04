"""Round trip of true frames through the autoencoder: the best score the dynamics can ever reach.

A frame's dense cloud is encoded (eval mode), the latent is rounded to float16 as it will be stored for the dynamics,
decoded, and read out as points:

    cells       centres of the occupied cells of the finest decoder level (vendor `WorldModel.particles`)
    gauss       centres of the Gaussians the head predicts on those cells (vendor `WorldModel.decode_raw`: all classes)
    gauss_40k   a random 40,000 of those (what a capped prediction file would hold; the report also tries other sizes)

each for two definitions of "occupied": logit above 0 as released, and (suffix `_cal`) logit above ln 20. The occupancy
loss weights occupied cells 20 times on this data (vendor `compute_occupancy_loss`: empty / occupied, capped at 20; the
bear's ratio is 38 to 79 at the three levels), so a logit of 0 means a probability of 1 / 21 and ln 20 means one half.

Each readout is scored against the tracked points of the same frame with M2 and M8 (ws360/scoring.py). The finest-level
occupancy is also compared cell by cell with the occupancy of the cloud that went in.
"""
import math
import time

import numpy as np
import torch

from . import scoring
from .points import SessionPoints
from .train_vae import BEAR, encode, load

SUBSAMPLES = (40000,)
REPORT_SUBSAMPLES = (10000, 20000, 40000, 80000, 160000)
THRESHOLDS = {"": 0.0, "_cal": math.log(20.0)}


@torch.no_grad()
def decode_points(m, z):
    """Readouts of one latent (1, 8, 32, 32, 32). Per suffix in THRESHOLDS: `cells<suffix>` (n, 3), `gauss<suffix>`
    (16 n, 3) and `scene<suffix>`, the occupancy as bool [iz, iy, ix]. Also `object_cells`, the size of the object class."""
    model = m.model
    m.features.pop("feat_2", None)
    out = model.decode(z)
    bmin, bmax = model.bounds_min_world, model.bounds_max_world
    vsize = (bmax - bmin) / torch.tensor(model.grid_shapes[-1], device=z.device, dtype=bmin.dtype)
    d = dict(object_cells=int((out["signal_2"] > 0).sum()))
    for tag, threshold in THRESHOLDS.items():
        scene = out["scene_occ_2"] > threshold
        seeds = scene.squeeze(1).nonzero()  # (n, 4): batch, iz, iy, ix
        d["scene" + tag] = scene[0, 0]
        d["cells" + tag] = bmin + (seeds[:, [3, 2, 1]].float() + 0.5) * vsize
        d["gauss" + tag] = m.head(m.features["feat_2"], seeds, bmin, vsize)[0]["xyz"].reshape(-1, 3) if seeds.shape[0] else d["cells" + tag]
    return d


def _target(m, cloud):
    """Occupancy of the cloud (1, N, 3) on the finest decoder level, bool [iz, iy, ix]."""
    from models.losses import compute_occupancy_targets

    model = m.model
    return compute_occupancy_targets(cloud, model.bounds_min_world, model.bounds_max_world, model.grid_shapes[-1:])[0][0, 0] > 0.5


def line(v):
    """One line of a score dict for the log."""
    return " ".join(f"[{k}] M2 {v[k]['m2_mm']:.2f} M8 {v[k]['m8_mm']:.2f}" for k in ("gauss", "gauss_cal", "cells", "cells_cal")) + f" IoU {v['iou']:.3f} / cal {v['iou_cal']:.3f}"


class Session:
    """One session's dense clouds and tracked points, and the round-trip score of a set of its frames."""

    def __init__(self, obj, ep):
        self.obj, self.ep = obj, ep
        self.points = SessionPoints.load(obj, ep)
        self.truth, self.w0, self.top = scoring.session_truth(obj, ep)

    def window(self, every=5):
        """Frames of the scoring window, every `every`-th (as in out/densify_report.md)."""
        return list(range(self.w0, len(self.truth), every))

    def spread(self, n):
        """n frames spread evenly over the scoring window."""
        return sorted(set(np.linspace(self.w0, len(self.truth) - 1, n).round().astype(int).tolist()))

    def round_trip(self, m, t):
        """(cloud that went in (1, N, 3), readouts) of frame t."""
        cloud = torch.from_numpy(self.points.frame(t)).to(m.device)[None]
        return cloud, decode_points(m, encode(m, cloud).half().float())

    @torch.no_grad()
    def score(self, m, frames, per_frame=False, with_input=False, subsamples=SUBSAMPLES):
        """Mean over `frames` of M2 and M8 in mm per readout, and of the finest-level occupancy agreement.
        with_input: also score the cloud that went in (known from out/densify_report.md: about 1.3 mm M2, 0 M8)."""
        gen = torch.Generator().manual_seed(0)
        rows = []
        for t in frames:
            cloud, d = self.round_trip(m, t)
            target = _target(m, cloud)
            row = dict(frame=int(t), target_cells=int(target.sum()), object_cells=d["object_cells"])
            clouds = dict(input=cloud[0]) if with_input else {}
            for tag in THRESHOLDS:
                scene, gauss = d["scene" + tag], d["gauss" + tag]
                inter, n_scene = int((scene & target).sum()), int(scene.sum())
                row.update({"iou" + tag: inter / max(1, n_scene + row["target_cells"] - inter), "recall" + tag: inter / max(1, row["target_cells"]), "precision" + tag: inter / max(1, n_scene), "scene_cells" + tag: n_scene})
                clouds.update({"cells" + tag: d["cells" + tag], "gauss" + tag: gauss})
                order = torch.randperm(gauss.shape[0], generator=gen).to(gauss.device)
                clouds.update({f"gauss{tag}_{n // 1000}k": gauss[order[:n]] for n in subsamples})
            for name, pts in clouds.items():
                if pts.shape[0] == 0:
                    row[name] = dict(m2_mm=float("nan"), m8_mm=float("nan"), pred_to_true_mm=float("nan"), true_to_pred_mm=float("nan"), points=0)
                    continue
                m2, m8, p2t, t2p = scoring.distances(pts.double().cpu().numpy(), self.truth[t], self.top)
                row[name] = dict(m2_mm=1e3 * m2, m8_mm=1e3 * m8, pred_to_true_mm=1e3 * p2t, true_to_pred_mm=1e3 * t2p, points=int(pts.shape[0]))
            rows.append(row)
        out = dict(frames=len(rows))
        for k in rows[0]:
            if k == "frame":
                continue
            out[k] = {j: float(np.mean([r[k][j] for r in rows])) for j in rows[0][k]} if isinstance(rows[0][k], dict) else float(np.mean([r[k] for r in rows]))
        if per_frame:
            out["per_frame"] = rows
        return out


@torch.no_grad()
def report(ckpt, sessions, every=5, example_dir=None):
    """Round-trip scores of a checkpoint on whole sessions (scoring window, every `every`-th frame).
    example_dir: also save, per session, the clouds of its peak-deformation frame there (for a figure)."""
    m, ck = load(ckpt)
    cfg = ck["cfg"]
    out = dict(ckpt=str(ckpt), epoch=int(ck["epoch"]), variant=cfg["variant"], train_sessions=cfg["train"], val_session=cfg["val"], every=every, sessions={})
    for ep in sessions:
        s = Session(BEAR, ep)
        frames = s.window(every)
        r = s.score(m, frames, per_frame=True, with_input=True, subsamples=REPORT_SUBSAMPLES)
        r["role"] = "train" if ep in cfg["train"] else "validation" if ep == cfg["val"] else "held out"
        torch.cuda.synchronize()
        t0 = time.time()
        for t in frames[:10]:
            s.round_trip(m, t)
        torch.cuda.synchronize()
        r["encode_decode_ms"] = 1e3 * (time.time() - t0) / len(frames[:10])
        out["sessions"][str(ep)] = r
        if example_dir is not None:
            t = int(np.clip(scoring.load_events(BEAR, ep)["peak"], 0, len(s.truth) - 1))
            cloud, d = s.round_trip(m, t)
            rng = np.random.default_rng(0)
            pick = lambda a, n: a[rng.choice(len(a), min(n, len(a)), replace=False)]
            np.savez_compressed(
                f"{example_dir}/roundtrip_ep{ep}_frame{t}.npz",
                tracked=s.truth[t].astype(np.float32),
                cloud=pick(cloud[0].cpu().numpy(), 100000),
                **{k: d[k].cpu().numpy() for k in ("cells", "cells_cal")},
                **{k: pick(d[k].cpu().numpy(), 200000) for k in ("gauss", "gauss_cal")},
            )
        print(f"session {ep} ({r['role']}): input M2 {r['input']['m2_mm']:.2f} M8 {r['input']['m8_mm']:.2f} | " + line(r), flush=True)
    return out
