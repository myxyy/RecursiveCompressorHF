"""Run two isolated preflight -> train -> best/final evaluation campaigns."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from exp.mamba2_logkv.campaign import REPO, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--conv-kernel-size', type=int, choices=[0, 4], default=0)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env['CPATH'] = '/mnt/raid0/RecursiveCompressor/python-headers/root/usr/include/python3.12:/mnt/raid0/RecursiveCompressor/python-headers/root/usr/include'
    status = dict(conv_kernel_size=args.conv_kernel_size, state='running', started_unix=time.time(), pid=os.getpid(), tasks={})
    write(root/'suite.json', status)

    def job(task, gpu):
        commands = []
        for mode in ('preflight', 'run'):
            command = [sys.executable, '-m', 'exp.mamba2_logkv.campaign', mode,
                       '--root', str(root/task), '--task', task, '--gpu', str(gpu),
                       '--layout', 'interleaved', '--conv-kernel-size', str(args.conv_kernel_size)]
            commands.append(command)
            with (root/f'{task}-{mode}.log').open('x') as log:
                result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                return dict(state='failed', phase=mode, returncode=result.returncode, commands=commands)
        return dict(state='complete', commands=commands)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {task: pool.submit(job, task, gpu)
                   for gpu, task in enumerate(('copying', 'selective-copying'))}
        for task, future in futures.items():
            try:
                status['tasks'][task] = future.result()
            except Exception as error:
                status['tasks'][task] = dict(state='failed', error=repr(error))
            write(root/'suite.json', status)
    status.update(state='complete' if all(r['state']=='complete' for r in status['tasks'].values()) else 'failed',
                  finished_unix=time.time())
    write(root/'suite.json', status)


if __name__ == '__main__':
    main()
