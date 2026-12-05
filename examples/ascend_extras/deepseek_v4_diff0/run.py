"""Run isolated trainer/serving processes and validate their saved receipts."""

import hashlib
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
from support import experiment_config, publish
from verify import verify


def main():
    root = Path(os.environ["DIFF0_ROOT"])
    scripts = Path(__file__).resolve().parent
    run_name = os.environ.get("DIFF0_RUN", time.strftime("acceptance-%Y%m%d-%H%M%S"))
    run = root / "runs" / run_name
    run.mkdir(parents=True, exist_ok=False)
    config = experiment_config()
    publish(run / "experiment-config.json", config)
    env = dict(os.environ, DIFF0_RUN=run_name, VLLM_BATCH_INVARIANT="1")
    devices = {
        "training": os.environ.get("TRAIN_DEVICES", "0,1,2,3,4,5,6,7"),
        "inference": os.environ.get("ROLLOUT_DEVICE", "9"),
    }
    training_devices = devices["training"].split(",")
    assert len(training_devices) == 8 and len(set(training_devices)) == 8
    assert "," not in devices["inference"] and devices["inference"] not in training_devices
    commands = {
        "training": [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=8",
            str(scripts / "train.py"),
        ],
        "inference": [sys.executable, str(scripts / "rollout.py")],
    }
    repo = scripts.parents[2]
    package = repo / "verl/experimental/deepseek_v4_batch_invariant"
    sources = [*scripts.glob("*.py"), *package.glob("*.py")]
    manifest = {
        "commands": commands,
        "devices": devices,
        "source_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "scope": "4-layer BF16; TP1/EP1/SP1; controlled NLL optimizer updates",
        "experiment": config,
    }
    manifest["packages"] = {}
    for name in ("torch", "torch-npu", "transformers", "vllm", "vllm-ascend"):
        try:
            manifest["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            manifest["packages"][name] = "unknown"
    manifest["repositories"] = {}
    for checkout in (
        repo,
        Path(os.environ.get("VLLM_ROOT", "/vllm")),
        Path(os.environ.get("VLLM_ASCEND_ROOT", "/vllm-ascend")),
        Path(os.environ["FSDPTURBO_ROOT"]),
    ):
        head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(checkout), "diff", "--binary"])
        manifest["repositories"][str(checkout)] = {
            "head": head,
            "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        }
    manifest["model_metadata_sha256"] = {
        name: hashlib.sha256((root / "proxy4" / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors.index.json")
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    import shutil

    for source in sources:
        dest = run / "source" / source.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    descendants = {}

    def remember_descendants():
        for job in jobs.values():
            try:
                for process in psutil.Process(job.pid).children(recursive=True):
                    descendants[(process.pid, process.create_time())] = process
            except psutil.NoSuchProcess:
                pass

    jobs = {}
    logs = {}
    try:
        for kind in ("inference", "training"):
            logs[kind] = (run / f"{kind}.log").open("w")
            jobs[kind] = subprocess.Popen(
                commands[kind],
                env=dict(env, ASCEND_RT_VISIBLE_DEVICES=devices[kind]),
                stdout=logs[kind],
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        pending = set(jobs)
        while pending:
            remember_descendants()
            for kind in tuple(pending):
                code = jobs[kind].poll()
                if code is None:
                    continue
                (run / f"{kind}-exit-code").write_text(f"{code}\n")
                pending.remove(kind)
                if code:
                    raise RuntimeError(f"{kind} failed ({code}); see {run / (kind + '.log')}")
            time.sleep(1)
        verify(run)
    finally:
        remember_descendants()
        for process in descendants.values():
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        for job in jobs.values():
            # Descendant vLLM workers may outlive their parent after a failure.
            try:
                os.killpg(job.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 15
        surviving_groups = {job.pid for job in jobs.values()}
        while surviving_groups and time.monotonic() < deadline:
            for job in jobs.values():
                job.poll()
            for pgid in tuple(surviving_groups):
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    surviving_groups.remove(pgid)
            if surviving_groups:
                time.sleep(0.2)
        for pgid in surviving_groups:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for job in jobs.values():
            job.wait()
        _, alive = psutil.wait_procs(list(descendants.values()), timeout=3)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        for log in logs.values():
            log.close()


if __name__ == "__main__":
    main()
