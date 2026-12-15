"""Render verified campaign data (no GPU required)."""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .summarize import window_metrics


def smooth_windows(task, windows, mode):
    buckets = collections.defaultdict(list)
    for row in windows:
        buckets[((row['end_position']-1)//4096+1)*4096].append(row)
    return {position: window_metrics(task, rows, mode) for position, rows in sorted(buckets.items())}


def render(report, output):
    assert report['complete'], 'Final plots require complete, verified campaign coverage'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in report['cells']:
        for region, metrics in cell['metrics'].items():
            rows.append(dict(**{k:cell[k] for k in ('task','arch','seed','checkpoint','mode','checkpoint_step')},
                             region=region, **metrics))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    colors = {'transformer':'#2466b0', 'logkv':'#d4791f'}
    styles = {'gold':':', 'free':'-', 'corrupt':'--'}
    for checkpoint in ('best','final'):
        fig, axes = plt.subplots(1, 3, figsize=(16,4.5), layout='constrained')
        panels = [('pcfg','model_legal_fraction','PCFG: valid next-token fraction'),
                  ('pcfg','valid_sentence_rate','PCFG: valid completed sentences'),
                  ('dialogue','get_accuracy','SET / GET: exact answer accuracy')]
        for ax, (task, metric, title) in zip(axes, panels):
            for arch in ('transformer','logkv'):
                for mode in ('gold','free','corrupt'):
                    if metric == 'valid_sentence_rate' and mode == 'gold':
                        continue
                    cells = [c for c in report['cells'] if c['task']==task and c['arch']==arch
                             and c['mode']==mode and c['checkpoint']==checkpoint]
                    series = [smooth_windows(task,c['audit']['windows'],mode) for c in cells]
                    positions = sorted(set(p for series_i in series for p in series_i))
                    mean, low, high = [], [], []
                    for pos in positions:
                        values = [s[pos][metric] for s in series if pos in s and s[pos][metric] is not None]
                        mean.append(np.mean(values) if values else np.nan)
                        low.append(min(values) if values else np.nan)
                        high.append(max(values) if values else np.nan)
                    x = np.array(positions)/1024
                    ax.plot(x, mean, color=colors[arch], linestyle=styles[mode], label=f'{arch} / {mode}')
                    ax.fill_between(x,low,high,color=colors[arch],alpha=.07)
            ax.set_title(title)
            ax.set_xlabel('Token position (Ki tokens)')
            ax.set_ylim(-.03,1.03)
            ax.set_xticks([4,16,32,48,64])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(f'{checkpoint} checkpoints; mean and min-max across 3 training seeds (4 streams per seed)')
        fig.savefig(output/f'{checkpoint}-curves.png',dpi=160)
        fig.savefig(output/f'{checkpoint}-curves.svg')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(json.loads(args.input.read_text()),args.output)


if __name__ == '__main__':
    main()
