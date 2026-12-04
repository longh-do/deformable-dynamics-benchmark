"""Run s2_train.py fold jobs on Modal GPUs, for the variant trained with other Deform360 toys only
(handoff budget: at most $25; every run's GPU type, hours and cost go in PLAN.md).

Setup (once):
  .venv/bin/python -I cache_export.py /tmp/nodes_cache          # compact sessions (bear + toys)
  modal volume create nodes-route4-cache
  modal volume put nodes-route4-cache /tmp/nodes_cache /
Run (jobs = mode:test:seed, comma separated; outputs land in pred/<variant>_s<seed>/):
  modal run modal_run.py --variant x1 --jobs onearm:4:0,onearm:4:1 --extra-args "--arch gnn --grasp_mem ..."
The container gets this folder's code, worker 1's loaders/models and the grasp-falloff fold parameters
(read-only copies), and the cache volume; it never sees anything else of the test session than
s2_train.py itself reads (frame 0 and the gripper trajectory at rollout time).
"""
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DEFORM = HERE.parent.parent / "deform360"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "scipy==1.18.1", "torch==2.15.0")
    # container layout mirrors the laptop: /root/nodes and /deform360 (common.py: DEFORM = HERE/../../deform360)
    .add_local_dir(str(HERE), remote_path="/root/nodes",
                   ignore=["data", ".venv", "pred", "dev", "out", "__pycache__", "*.pt", "*.npz", "checks", "tests"])
    .add_local_dir(str(DEFORM / "scripts"), remote_path="/deform360/scripts", ignore=["__pycache__"])
    .add_local_dir(str(DEFORM / "results" / "grasp_falloff"), remote_path="/deform360/results/grasp_falloff")
)
vol = modal.Volume.from_name("nodes-route4-cache")
app = modal.App("nodes-route4")


@app.function(image=image, gpu="L4", cpu=4.0, memory=16384, volumes={"/cache": vol}, timeout=3 * 3600)
def run(argv: list) -> dict:
    import subprocess
    env = dict(os.environ, NODES_CACHE="/cache/nodes_cache")
    out_root = "/tmp/out"
    cmd = [sys.executable, "-I", "/root/nodes/s2_train.py", *argv, "--out_root", out_root, "--device", "cuda"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    files = {str(p.relative_to(out_root)): p.read_bytes() for p in Path(out_root).rglob("*") if p.is_file()}
    return dict(returncode=r.returncode, stdout=r.stdout[-4000:], stderr=r.stderr[-4000:], files=files)


@app.local_entrypoint()
def main(variant: str, jobs: str, extra_args: str = ""):
    argvs = []
    for j in jobs.split(","):
        mode, k, seed, *train = j.split(":")  # optional 4th field: training sessions "5-6-7" (development splits)
        tr = ["--train", train[0].replace("-", ",")] if train else []
        argvs.append(["--mode", mode, "--test", k, "--seed", seed, "--variant", f"{variant}_s{seed}", *tr, *extra_args.split()])
    for argv, res in zip(argvs, run.map(argvs)):
        for rel, data in res["files"].items():
            dst = HERE / "pred" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        tail = res["stdout"].strip().splitlines()[-1:] or [res["stderr"][-400:]]
        print(" ".join(argv[:8]), "->", res["returncode"], tail[0], flush=True)
