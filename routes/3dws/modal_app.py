"""Modal image, volume and jobs for the 3D World Simulator port (worker 2).

Run from routes/3dws:

    modal run modal_app.py::upload_bear     laptop -> volume: tracked points, gripper logs, first splats of the 10 bear sessions
    modal run modal_app.py::smoke           S0 check: spconv import, make_vae((32, 32, 32)), one forward pass on a GPU
    modal run modal_app.py::tests           the route's tests inside the image (CPU)
    modal run --detach modal_app.py::train --name <run> [--gpu L40S] [--cfg '{"variant": "released"}']
                                            S2: train the autoencoder into /vol/runs/vae/<run> (resumes if it exists)
    modal run modal_app.py::roundtrip --name <run> [--sessions 9,4,0]
                                            S2: round-trip floor of a checkpoint, written to out/roundtrip_<run>.json
    WS360_GSPLAT=1 modal run modal_app.py::gsplat    build gsplat's CUDA extension into the image and rasterise once

The image mirrors the laptop layout under /root/Physic_Solver, so the same paths work in both places; the volume holds the
data (/vol/data/processed/<object>/episode_<k>), the cache (/vol/cache) and later the runs (/vol/runs).
Environment = the repository's environment.yml, but on Python 3.11 because Modal's image builder no longer accepts 3.10 (PyTorch 2.11.0 + CUDA 12.8, spconv-cu126 2.3.8, gsplat 1.5.3)
without the demo and viewer packages. The CUDA "devel" base image is there for gsplat, which compiles CUDA code.
"""
import os
import pathlib

import modal

ROUTE = pathlib.Path(__file__).resolve().parent
# Inside a container this file is imported from /root/modal_app.py; the laptop paths below are only read on the laptop.
PROJECT = ROUTE.parents[1] if modal.is_local() else ROUTE
REMOTE = "/root/Physic_Solver"
REMOTE_ROUTE = f"{REMOTE}/routes/3dws"
BEAR = "163-bear"

app = modal.App("3dws-bear")
vol = modal.Volume.from_name("3dws-bear", create_if_missing=True, version=2)

base = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git", "build-essential")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "numpy==2.2.6",
        "scipy==1.15.3",
        "h5py==3.16.0",
        "einops==0.8.2",
        "spconv-cu126==2.3.8",
        "lpips==0.1.4",
        "gsplat==1.5.3",
        "ninja",
        "av",
        "opencv-python-headless",
        "transforms3d==0.4.2",
        "tqdm",
        "pytest",
        "huggingface_hub",
        "matplotlib",
    )
    .env({"D360_DATA": "/vol/data/processed", "WS360_CACHE": "/vol/cache"})
)


def with_code(img):
    return (
        img.add_local_dir(ROUTE / "vendor" / "3d-world-simulator", f"{REMOTE_ROUTE}/vendor/3d-world-simulator", ignore=[".git", "**/__pycache__"])
        .add_local_dir(ROUTE / "ws360", f"{REMOTE_ROUTE}/ws360", ignore=["**/__pycache__"])
        .add_local_dir(ROUTE / "tests", f"{REMOTE_ROUTE}/tests", ignore=["**/__pycache__"])
        .add_local_dir(PROJECT / "deform360" / "scripts", f"{REMOTE}/deform360/scripts", ignore=["**/__pycache__"])
    )


image = with_code(base)
# gsplat builds its CUDA extension at first import; doing that in an image layer means containers do not rebuild it.
# Only defined with WS360_GSPLAT=1, so a failed gsplat build cannot block the jobs that do not need it. The gsplat image
# sets the variable too: its container imports this file and has to find the function.
WITH_GSPLAT = os.environ.get("WS360_GSPLAT") == "1"


def _route_on_path():
    import sys

    if REMOTE_ROUTE not in sys.path:
        sys.path.insert(0, REMOTE_ROUTE)


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=1800)
def smoke_gpu(variants: list[str]):
    _route_on_path()
    import json

    from ws360 import smoke

    return json.dumps(smoke.run(variants))  # plain text: the laptop has no torch to unpickle torch types with


if WITH_GSPLAT:
    # the build step needs a GPU: without one PyTorch has no list of CUDA architectures to compile for
    image_gsplat = with_code(base.run_commands("python -c 'import gsplat.cuda._backend as b; print(b._C)'", gpu="L4").env({"WS360_GSPLAT": "1"}))

    @app.function(image=image_gsplat, gpu="L4", timeout=1800)
    def gsplat_gpu():
        _route_on_path()
        from ws360 import smoke

        return smoke.gsplat_check()

    @app.local_entrypoint()
    def gsplat():
        import json

        print(json.dumps(gsplat_gpu.remote(), indent=1))


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, cpu=4, memory=8192)
def tests_cpu(args: list[str]):
    import subprocess

    r = subprocess.run(["python", "-m", "pytest", "-x", "-q", "-rs", *(args or ["tests"])], cwd=REMOTE_ROUTE, capture_output=True, text=True)
    vol.commit()
    return r.returncode, r.stdout[-6000:] + r.stderr[-3000:]


def _train(cfg):
    _route_on_path()
    import json

    from ws360 import train_vae

    return json.dumps(train_vae.run(cfg, commit=vol.commit))


# one implementation on two GPU types (a Modal function's GPU is fixed where it is defined)
@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=12 * 3600, cpu=8, memory=24576)
def train_l4(cfg: dict):
    return _train(cfg)


@app.function(image=image, gpu="L40S", volumes={"/vol": vol}, timeout=12 * 3600, cpu=8, memory=24576)
def train_l40s(cfg: dict):
    return _train(cfg)


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=3600, cpu=8, memory=24576)
def roundtrip_gpu(run: str, ckpt: str, sessions: list[int], every: int):
    _route_on_path()
    import json

    from ws360 import roundtrip

    folder = f"/vol/runs/vae/{run}"
    report = roundtrip.report(f"{folder}/{ckpt}", sessions, every=every, example_dir=folder)
    vol.commit()
    return json.dumps(report)


@app.local_entrypoint()
def train(name: str, gpu: str = "L4", cfg: str = "{}"):
    """cfg: JSON that overrides ws360/train_vae.py::DEFAULTS. Start with `modal run --detach` so the run survives the laptop."""
    import json

    fn = {"L4": train_l4, "L40S": train_l40s}[gpu]
    print(fn.remote({**json.loads(cfg), "out": f"/vol/runs/vae/{name}"}))


@app.local_entrypoint()
def roundtrip(name: str, ckpt: str = "latest.pth", sessions: str = "9,4,0", every: int = 5):
    import json

    eps = [int(k) for k in sessions.split(",")]
    report = json.loads(roundtrip_gpu.remote(name, ckpt, eps, every))
    out = ROUTE / "out" / "roundtrip"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    for entry in vol.listdir(f"/runs/vae/{name}"):  # the example clouds for the figure
        if entry.path.endswith(".npz"):
            (out / f"{name}_{pathlib.Path(entry.path).name}").write_bytes(b"".join(vol.read_file(entry.path)))
    for ep, r in report["sessions"].items():
        print(f"session {ep} ({r['role']}): " + ", ".join(f"{k} M2 {r[k]['m2_mm']:.2f} M8 {r[k]['m8_mm']:.2f}" for k in ("input", "cells", "cells_cal", "gauss", "gauss_cal", "gauss_cal_40k")) + f", IoU {r['iou']:.3f} / calibrated {r['iou_cal']:.3f}")


@app.local_entrypoint()
def smoke(variants: str = "released"):
    import json

    report = json.loads(smoke_gpu.remote(variants.split(",")))
    (ROUTE / "out").mkdir(exist_ok=True)
    (ROUTE / "out" / "s0_smoke.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


@app.local_entrypoint()
def tests(args: str = ""):
    code, out = tests_cpu.remote(args.split())
    print(out)
    print("exit code", code)


@app.local_entrypoint()
def upload_bear(n_splats: int = 3):
    """Tracked points, gripper log and metadata of every bear session, plus the first `n_splats` splats (which splat index
    belongs to tracked-point frame 0 is not settled: index 0, or the gripper-log offset 2)."""
    import tarfile
    import tempfile

    src = PROJECT / "deform360" / "data" / "processed" / BEAR
    with tempfile.TemporaryDirectory() as tmp, vol.batch_upload(force=True) as batch:
        for k in range(10):
            ep, dst = src / f"episode_{k}", f"/data/processed/{BEAR}/episode_{k}"
            batch.put_directory(str(ep / "pcd_clean"), f"{dst}/pcd_clean")
            for name in ("robot/robot.npy", "metadata.json", "split.json"):
                batch.put_file(str(ep / name), f"{dst}/{name}")
            wanted = {f"splatfacto/splat_{j}.ply" for j in range(n_splats)}
            with tarfile.open(ep / "splatfacto.tar") as tf:
                for member in tf:
                    if member.name in wanted:
                        out = pathlib.Path(tmp) / f"ep{k}_{pathlib.Path(member.name).name}"
                        out.write_bytes(tf.extractfile(member).read())
                        batch.put_file(str(out), f"{dst}/{member.name}")
                        wanted.discard(member.name)
                    if not wanted:
                        break
            assert not wanted, f"episode_{k}: missing {wanted}"
            print(f"episode_{k}: queued {len(list((ep / 'pcd_clean').glob('*.npz')))} point frames", flush=True)
    print("upload done")
