"""Six evaluation lanes, waiting for each corresponding training lane to exit.

Best/final evaluations are shared only after exact tensor equality is verified.
The index records that reuse explicitly; checkpoint files are never modified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .campaign import write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    repo = Path(__file__).resolve().parents[2]
    target = root/'evaluation-source'
    target.mkdir(exist_ok=False)
    # The model and data definitions used to evaluate must match training.
    for directory in ('models',):
        for path in (repo/directory).rglob('*.py'):
            relative = path.relative_to(repo)
            assert digest(path) == digest(root/'source'/relative), str(relative)
    for name in ('models.py', 'tasks.py', 'train.py'):
        relative = Path('exp/streaming')/name
        assert digest(repo/relative) == digest(root/'source'/relative), str(relative)
    for directory in ('models', 'exp'):
        shutil.copytree(repo/directory, target/directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    files = {str(p.relative_to(root)): digest(p) for p in target.rglob('*') if p.is_file()}
    write(root/'evaluation-manifest.json', dict(files=files,
          training_manifest_sha256=digest(root/'manifest.json'),
          model_data_match_training=True))


def alive(pid):
    path = Path('/proc')/str(pid)/'stat'
    try:
        return path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def wait_training(root, gpu):
    while True:
        lane = json.loads((root/f'lane-{gpu}.json').read_text())
        if lane.get('complete'):
            assert all(job['exit_code'] == 0 for job in lane['jobs'])
            return
        if lane.get('failed'):
            raise RuntimeError(f'Training lane {gpu} failed')
        training = json.loads((root/'training-status.json').read_text())
        parent = next(j['pid'] for j in training['jobs'] if j['gpu'] == gpu)
        # A live parent can be between its two jobs. Missing children alone
        # are not treated as failure or permission to restart anything.
        if not alive(parent):
            lane = json.loads((root/f'lane-{gpu}.json').read_text())
            if lane.get('complete'):
                return
            raise RuntimeError(f'Training lane {gpu} is no longer live and is incomplete')
        time.sleep(10)


def state_hash(state):
    h = hashlib.sha256()
    for key, value in state.items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lane(root, gpu):
    wait_training(root, gpu)
    import torch
    from .audit import audit_result
    torch.set_num_threads(1)
    arch, seed = ('transformer' if gpu < 3 else 'logkv'), gpu % 3
    plan = json.loads((root/'plan.json').read_text())
    status_path = root/f'eval-lane-{gpu}.json'
    status = dict(gpu=gpu, arch=arch, seed=seed, pid=os.getpid(), complete=False, jobs=[])
    write(status_path, status)
    try:
        for task in plan['tasks']:
            run = root/'runs'/f'{task}-{arch}-seed{seed}'
            assert json.loads((run/'complete.json').read_text())['steps'] == plan['steps']
            best = torch.load(run/'best.pt', map_location='cpu', weights_only=False)
            final = torch.load(run/'final.pt', map_location='cpu', weights_only=False)
            shared = best['model'].keys() == final['model'].keys() and all(torch.equal(v, final['model'][k]) for k,v in best['model'].items())
            index = dict(exact_best_final_weights_equal=shared, checkpoints={
                name: dict(step=saved['step'], model_sha256=state_hash(saved['model']),
                           file_sha256=digest(run/f'{name}.pt'))
                for name, saved in [('best', best), ('final', final)]}, results={})
            del best, final
            for checkpoint in plan['checkpoints']:
                index['results'][checkpoint] = {}
                for mode in plan['evaluation_modes']:
                    if checkpoint == 'final' and shared:
                        index['results'][checkpoint][mode] = dict(
                            **index['results']['best'][mode], reused_from='best', reason='exact model tensor equality')
                        write(run/'evaluation-index.json', index)
                        continue
                    output = run/f'evaluation-{checkpoint}-{mode}.json'
                    command = [sys.executable, '-m', 'exp.streaming.evaluate', '--checkpoint', str(run/f'{checkpoint}.pt'),
                               '--output', str(output), '--mode', mode, '--length', str(plan['evaluation_length']),
                               '--replicas', str(plan['evaluation_replicas'])]
                    with (run/f'evaluation-{checkpoint}-{mode}.log').open('x') as log:
                        process = subprocess.Popen(command, cwd=root/'evaluation-source', stdout=log, stderr=subprocess.STDOUT,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
                        status['jobs'].append(dict(task=task, checkpoint=checkpoint, mode=mode,
                                                  pid=process.pid, command=command, complete=False))
                        write(status_path, status)
                        code = process.wait()
                        status['jobs'][-1]['exit_code'] = code
                        if code:
                            raise RuntimeError(f'{task} {checkpoint} {mode}: exit {code}')
                    audited = audit_result(output)
                    audit_path = output.with_name(output.stem+'-audit.json')
                    write(audit_path, audited)
                    status['jobs'][-1]['complete'] = True
                    write(status_path, status)
                    index['results'][checkpoint][mode] = dict(result=output.name, audit=audit_path.name)
                    write(run/'evaluation-index.json', index)
            index['complete'] = True
            write(run/'evaluation-index.json', index)
        status['complete'] = True
        write(status_path, status)
    except Exception as exc:
        status['error'] = repr(exc)
        write(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'run', 'lane'], required=True)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.phase == 'prepare':
        prepare(root)
        return
    manifest = json.loads((root/'evaluation-manifest.json').read_text())
    for name, expected in manifest['files'].items():
        assert digest(root/name) == expected, name
    if args.phase == 'lane':
        lane(root, args.gpu)
        return
    processes, jobs, handles = [], [], []
    for gpu in range(6):
        log = (root/f'eval-lane-{gpu}.log').open('x')
        handles.append(log)
        command = [sys.executable, '-m', 'exp.streaming.eval_campaign', '--root', str(root), '--phase', 'lane', '--gpu', str(gpu)]
        p = subprocess.Popen(command, cwd=root/'evaluation-source', stdout=log, stderr=subprocess.STDOUT)
        processes.append(p)
        jobs.append(dict(gpu=gpu, pid=p.pid, command=command))
    write(root/'evaluation-status.json', dict(supervisor_pid=os.getpid(), jobs=jobs, complete=False))
    while any(p.poll() is None for p in processes):
        time.sleep(5)
    codes = [p.returncode for p in processes]
    write(root/'evaluation-status.json', dict(jobs=jobs, exit_codes=codes, complete=all(c == 0 for c in codes)))
    for handle in handles:
        handle.close()
    if any(codes):
        raise RuntimeError(f'Failed evaluation lanes: {codes}')


if __name__ == '__main__':
    main()
