"""Freeze sources and train 12 runs in six independent GPU lanes."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    temp.replace(path)


def prepare(root, steps):
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    for folder in ('exp', 'models'):
        shutil.copytree(repo/folder, root/'source'/folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copy2(repo/name, root/'source'/name)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (root/'source').rglob('*') if p.is_file()}
    write(root/'manifest.json', dict(files=hashes,
          base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
          created=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    write(root/'plan.json', dict(steps=steps, seeds=[0,1,2], tasks=['pcfg','dialogue'],
          architectures=['transformer','logkv'], batch_size=16, max_length=2048,
          width=256, layers=2, evaluation_length=65536, evaluation_replicas=4,
          evaluation_modes=['gold','free','corrupt'], checkpoints=['best','final']))


def train_lane(root, gpu, arch, seed):
    processes = []
    plan = json.loads((root/'plan.json').read_text())
    for task in plan['tasks']:
        run = root/'runs'/f'{task}-{arch}-seed{seed}'
        command = [sys.executable, '-m', 'exp.streaming.train', '--run-dir', str(run),
                   '--task', task, '--arch', arch, '--seed', str(seed), '--steps', str(plan['steps'])]
        with (root/f'{task}-{arch}-seed{seed}.log').open('x') as log:
            process = subprocess.Popen(command, cwd=root/'source', stdout=log, stderr=subprocess.STDOUT,
                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                               MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1'))
            processes.append(dict(task=task, pid=process.pid, command=command))
            write(root/f'lane-{gpu}.json', dict(jobs=processes, complete=False))
            status = process.wait()
            processes[-1]['exit_code'] = status
            if status:
                write(root/f'lane-{gpu}.json', dict(jobs=processes, complete=False, failed=True))
                raise RuntimeError(f'{run.name}: exit {status}')
    write(root/f'lane-{gpu}.json', dict(jobs=processes, complete=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'train', 'lane'], required=True)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--arch')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.phase == 'prepare':
        prepare(root, args.steps)
        return
    manifest = json.loads((root/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Frozen source changed: {name}')
    if args.phase == 'lane':
        train_lane(root, args.gpu, args.arch, args.seed)
        return
    processes, handles, jobs = [], [], []
    for gpu in range(6):
        arch, seed = ('transformer' if gpu < 3 else 'logkv'), gpu % 3
        log = (root/f'lane-{gpu}.log').open('x')
        handles.append(log)
        command = [sys.executable, '-m', 'exp.streaming.campaign', '--phase', 'lane',
                   '--root', str(root), '--gpu', str(gpu), '--arch', arch, '--seed', str(seed)]
        processes.append(subprocess.Popen(command, cwd=root/'source', stdout=log, stderr=subprocess.STDOUT))
        jobs.append(dict(pid=processes[-1].pid, gpu=gpu, arch=arch, seed=seed))
    write(root/'training-status.json', dict(jobs=jobs, complete=False, supervisor_pid=os.getpid()))
    while any(p.poll() is None for p in processes):
        time.sleep(5)
    codes = [p.returncode for p in processes]
    write(root/'training-status.json', dict(jobs=jobs, exit_codes=codes, complete=all(c == 0 for c in codes)))
    for log in handles:
        log.close()
    if any(codes):
        raise RuntimeError(f'Failed lanes: {codes}')


if __name__ == '__main__':
    main()
