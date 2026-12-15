"""Plot fixed-set validation during the completed scratch trainings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root, args.output
    assert json.loads((root/'training-status.json').read_text())['complete']
    manifest = json.loads((root/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
    plan = json.loads((root/'plan.json').read_text())
    rows = []
    for task in plan['tasks']:
        for arch in plan['architectures']:
            for seed in plan['seeds']:
                run = root/'runs'/f'{task}-{arch}-seed{seed}'
                for line in (run/'train.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    if 'validation' in row:
                        rows.append(dict(task=task, arch=arch, seed=seed, step=row['step'], **row['validation']))
    output.mkdir(parents=True, exist_ok=True)
    with (output/'training-metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout='constrained')
    colors = {'transformer': '#2466b0', 'logkv': '#d4791f'}
    for ax, task in zip(axes, plan['tasks']):
        for arch in plan['architectures']:
            values = [r for r in rows if (r['task'], r['arch']) == (task, arch)]
            steps = sorted({r['step'] for r in values})
            y = np.array([[next(r['nll'] for r in values if r['step'] == step and r['seed'] == seed)
                           for step in steps] for seed in plan['seeds']])
            ax.plot(steps, y.mean(0), color=colors[arch], label=arch)
            ax.fill_between(steps, y.min(0), y.max(0), color=colors[arch], alpha=.14)
        if task == 'pcfg':
            oracle = json.loads((root/'oracle-validation.json').read_text())
            ax.axhline(oracle['nll'], color='grey', linestyle=':', label='oracle NLL')
        ax.set_title('PCFG: all-token NLL' if task == 'pcfg' else 'SET / GET: assistant-token NLL')
        ax.set_xlabel('Training step')
        ax.set_ylabel('Fixed validation NLL (nats)')
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('Mean and min-max over 3 seeds; 32 fixed sequences of length 2048')
    fig.savefig(output/'training-curves.png', dpi=160)
    fig.savefig(output/'training-curves.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
