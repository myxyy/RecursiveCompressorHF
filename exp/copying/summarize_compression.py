"""Audit saved predictions and compare the two tasks with historical controls."""
import argparse
import json
from pathlib import Path
import time

from exp.copying.compression_campaign import NAME, TASKS, save, verify


def summarize(root):
    verify(root)
    baseline = {(r['task'], r['checkpoint'], r['T']): r
                for r in json.loads((root / 'baseline-metrics.json').read_text())}
    rows = []
    for task in TASKS:
        run = root / 'exp' / task / NAME
        for checkpoint in ('best', 'final'):
            report = json.loads((run / f'evaluation-{checkpoint}.json').read_text())
            assert report['complete']
            assert len(report['results']) == 41
            for horizon, result in report['results'].items():
                observed = result['observations']
                assert len(observed) == result['n'] == 256
                tokens = sum(sum(a == b for a, b in zip(r['target'], r['prediction'])) for r in observed)
                strings = sum(r['target'] == r['prediction'] for r in observed)
                assert tokens == result['token_correct'] and strings == result['string_correct']
                assert tokens/2560 == result['token_acc'] and strings/256 == result['string_acc']
                old = baseline[task, checkpoint, int(horizon)]
                rows.append(dict(task=task, checkpoint=checkpoint, T=int(horizon), n=256,
                                 token_acc=tokens/2560, string_correct=strings,
                                 baseline_token_acc=old['token_acc'], baseline_string_correct=old['string_correct']))
    out = root / 'analysis'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    save(out / 'comparison.json', rows)
    lines = ['# next Query / mean Key / amplification', '',
             'Historical fixed-decay control; same initial weights, different implementation revisions.', '',
             '| Task | Checkpoint | T | Exact / 256 | Control / 256 | Token accuracy | Control |',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['T'] in (1, 16, 64, 256, 1024, 2048, 8192, 131072):
            lines.append(f"| {r['task']} | {r['checkpoint']} | {r['T']} | {r['string_correct']} | "
                         f"{r['baseline_string_correct']} | {r['token_acc']:.2%} | {r['baseline_token_acc']:.2%} |")
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for index, task in enumerate(TASKS):
        for checkpoint in ('best', 'final'):
            data = [r for r in rows if r['task'] == task and r['checkpoint'] == checkpoint]
            for col, metric, denom in [(0, 'string_correct', 256), (1, 'token_acc', 1)]:
                axes[index, col].plot([r['T'] for r in data], [r[metric]/denom for r in data], label=f'new {checkpoint}')
                axes[index, col].plot([r['T'] for r in data], [r['baseline_'+metric]/denom for r in data], '--', label=f'control {checkpoint}')
                axes[index, col].set(xscale='log', ylim=(-.02, 1.02), title=f'{task}: {metric}', xlabel='T')
                axes[index, col].grid(alpha=.2)
                axes[index, col].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)
    save(out / 'review.json', dict(passed=True, cells=len(rows), source_hashes_match=True,
         predictions_recounted=True, historical_baseline=True, independent_training_seeds=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    while True:
        state = json.loads((args.root / 'run.json').read_text())['state']
        if state == 'complete':
            break
        if state != 'running' or not args.wait:
            raise RuntimeError(f'Campaign is {state}')
        preflight = json.loads((args.root / 'preflight.json').read_text())
        if time.time() > preflight['started_unix'] + 8*3600:
            raise TimeoutError('Campaign did not complete')
        time.sleep(5)
    summarize(args.root)
    print(args.root / 'analysis/README.md', flush=True)


if __name__ == '__main__':
    main()
