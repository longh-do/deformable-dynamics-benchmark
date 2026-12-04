"""Run scripts/evaluate.py on Modal: one CPU container per model and mode.

The laptop is shared with the other workers' jobs (load average 40+ on 2026-12-04), which slowed the
benchmark run several-fold and made its runtimes (M6) meaningless. Each container here runs one
model on one test session alone (fit on the other sessions of its mode, roll out, score), so the run
is fast and the runtimes are clean. Same scripts, same NumPy and
SciPy versions as the laptop's .venv; results come back into results/ and out/results.md is rebuilt.

From deform360/:
    modal run modal_eval.py::upload                         laptop -> volume deform360-bear (tracked points, gripper logs, metadata)
    modal run modal_eval.py::main [--models a,b] [--modes onearm]  evaluate in parallel containers
"""
import pathlib
import subprocess

import modal

ROOT = pathlib.Path(__file__).resolve().parent
REMOTE = "/root/deform360"
CPU = 8
OBJ = "163-bear"

app = modal.App("deform360-eval")
vol = modal.Volume.from_name("deform360-bear", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "scipy==1.18.1")
    .env({k: str(CPU) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "D360_WORKERS")})
    .add_local_dir(ROOT / "scripts", f"{REMOTE}/scripts", ignore=["__pycache__", "**/__pycache__"])
)


@app.function(image=image, volumes={f"{REMOTE}/data": vol}, cpu=CPU, memory=16384, timeout=4 * 3600)
def run(model, mode, fold):
    import os
    import platform

    import time

    t0 = time.time()
    info = open("/proc/cpuinfo").read()
    cpu = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.lower().startswith(("model name", "cpu model"))), "") or platform.machine()
    env = dict(os.environ, D360_HARDWARE=f"Modal CPU container, {CPU} vCPU ({cpu})")
    os.makedirs(f"{REMOTE}/out", exist_ok=True)
    print(f"{model} {mode} {fold}: start, os.cpu_count {os.cpu_count()}, affinity {len(os.sched_getaffinity(0))}, cpu {cpu}", flush=True)
    p = subprocess.Popen(["python", "-u", "-I", f"{REMOTE}/scripts/evaluate.py", "--model", model, "--mode", mode, "--fold", str(fold)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REMOTE, env=env)
    log = []
    for line in p.stdout:  # stream to the container log with elapsed time, and keep a copy
        log.append(line)
        print(f"[{time.time() - t0:6.0f} s] {model} {mode} {fold}: {line.rstrip()}", flush=True)
    code = p.wait()
    files = {str(q.relative_to(REMOTE)): q.read_text() for q in pathlib.Path(f"{REMOTE}/results").glob("*/*.json")}
    return dict(model=model, mode=mode, fold=fold, code=code, log="".join(log), files=files)


@app.local_entrypoint()
def main(models: str = "static,rigid_follow,grasp_falloff,pivot_falloff,oracle_rigid,oracle_mean_pose,oracle_shift,truth_noise1mm",
         modes: str = "onearm,twoarm"):
    folds = {"onearm": [0, 1, 2, 3, 4], "twoarm": [5, 6, 7, 8, 9]}
    jobs = [(m, mode, k) for m in models.split(",") for mode in modes.split(",") for k in folds[mode]]
    failed = []
    for res in run.starmap(jobs, order_outputs=False):
        print(f"--- {res['model']} {res['mode']} test {res['fold']} (exit {res['code']})\n{res['log'].strip()}", flush=True)
        if res["code"]:
            failed.append((res["model"], res["mode"], res["fold"]))
            continue
        for rel, text in res["files"].items():
            (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / rel).write_text(text)
    subprocess.run([str(ROOT / ".venv/bin/python"), "-I", "-c", "import sys; sys.path.insert(0, 'scripts'); import evaluate; evaluate.summarize()"],
                   cwd=ROOT, check=True)
    print("failed:", failed if failed else "none")


@app.local_entrypoint()
def upload():
    """Tracked points (pcd_clean), gripper logs (robot/) and metadata of the 10 bear sessions."""
    src = ROOT / "data" / "processed" / OBJ
    with vol.batch_upload(force=True) as batch:
        for ep in sorted(src.glob("episode_*")):
            for name in ("pcd_clean", "robot"):
                batch.put_directory(str(ep / name), f"/processed/{OBJ}/{ep.name}/{name}")
            for name in ("metadata.json", "split.json"):
                batch.put_file(str(ep / name), f"/processed/{OBJ}/{ep.name}/{name}")
            print("queued", ep.name, flush=True)
