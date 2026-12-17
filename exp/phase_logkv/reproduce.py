"""Rerun the recorded fits and selected evaluations on a fresh output tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "doc/experiments/phase-logkv-20261216/audit.json"


def commands(root, reference):
    items = json.loads(reference.read_text())
    for name, record in items.items():
        meta = record["meta"]
        schedule = meta.get("schedule", "standard")
        expected = f'{meta["task"]}-{meta["variant"]}-{meta["seed"]}'
        assert name == expected + ("" if schedule == "standard" else "-" + schedule)
        path = str(root/name)
        args = [("train", meta["variant"], str(meta["seed"]), path,
                 "--task", meta["task"], "--schedule", schedule)]
        if meta["variant"] in ("active", "read", "margin"):
            args = [("intervene", str(root/meta["parent"]), "--variant", meta["variant"])]
        for kind in ("copy_eval", "full", "probe", "variable", "confirm", "dialogue", "association", "pcfg"):
            if kind in record:
                args.append(("copy_eval", path, "--full") if kind == "full" else (kind, path))
        yield name, args


def execute(args, env, log):
    module, *rest = args
    subprocess.run([sys.executable, "-m", "exp.phase_logkv." + module, *rest],
                   env=env, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)


def main(root, devices, reference, dry_run):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    devices = devices.split(",")
    root = root.resolve()
    jobs = list(commands(root, reference))
    if dry_run:
        for name, args in jobs:
            print(name, *(cmd[0] + ("-full" if "--full" in cmd else "") for cmd in args))
        return
    root.mkdir(parents=True, exist_ok=False)
    pending = queue.Queue()

    def worker(device):
        while True:
            try:
                name, args = pending.get_nowait()
            except queue.Empty:
                return
            print("start", name, "on", device, flush=True)
            with (root / (name + ".log")).open("x") as log:
                for cmd in args:
                    execute(cmd, dict(env, CUDA_VISIBLE_DEVICES=device), log)
            print("done", name, flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for derived in (False, True):
            for job in jobs:
                if (job[1][0][0] == "intervene") == derived:
                    pending.put(job)
            list(pool.map(worker, devices))
    out = root / "report"
    execute(("audit", str(root), str(out)), env, None)
    execute(("report", str(out)), env, None)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--dry-run", action="store_true")
    main(**vars(parser.parse_args()))
