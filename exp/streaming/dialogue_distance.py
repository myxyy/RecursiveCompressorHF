"""Separate stream age from distance to the authoritative SET in saved traces."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from .train import save_json


def summarize_trace(path):
    groups = collections.defaultdict(collections.Counter)
    distances = collections.defaultdict(list)
    for line in path.open():
        row = json.loads(line)
        if row['operation'] != 'get':
            continue
        gap = row['tokens_since_set']
        assert gap is not None and gap >= 0
        bucket = next((limit for limit in (64, 256, 1024) if gap <= limit), 'larger')
        regions = ['all']
        if row['start'] < 2048:
            regions.append('early')
        if 32768 <= row['start'] < 65536:
            regions.append('late')
        for region in regions:
            distances[region].append(gap)
            for label in ('all', str(bucket)):
                counts = groups[(region, label)]
                counts['questions'] += 1
                counts['correct'] += row['prediction'] == row['target']
                counts['first_token_correct'] += row['prediction'][0] == row['target'][0]
    return dict(groups=[dict(region=region, distance_bucket=bucket, **counts)
                        for (region, bucket), counts in sorted(groups.items())],
                distance_distribution={region: dict(count=len(values), mean=float(np.mean(values)),
                    median=float(np.median(values)), p95=float(np.quantile(values, .95)),
                    maximum=max(values), within_1024=sum(v <= 1024 for v in values))
                    for region, values in distances.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    assert report['complete']
    rows = []
    for cell in report['cells']:
        if cell['task'] != 'dialogue':
            continue
        stats = summarize_trace(Path(cell['source']).with_suffix('.jsonl'))
        overall = next(g for g in stats['groups'] if g['region'] == 'all' and g['distance_bucket'] == 'all')
        assert overall['questions'] == cell['metrics']['all']['questions']
        assert overall['correct'] == cell['metrics']['all']['correct']
        rows.append(dict(**{k: cell[k] for k in ('arch', 'seed', 'checkpoint', 'mode')}, **stats))
    assert len(rows) == 36
    save_json(args.output, dict(complete=True, rows=rows,
              note='Distance is from the end of the latest user SET prompt to the start of the current GET prompt. It does not reset on correct assistant replies.'))


if __name__ == '__main__':
    main()
