"""Independent completion audit; preserve original experiment artifacts."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT = Path('/mnt/raid0/RecursiveCompressor/experiments/logkv-compression-singletons-20261122')
HERE = Path(__file__).resolve().parent
VARIANTS = {'next-attention-decay': ('next', 'attention', False),
            'last-mean-decay': ('last', 'mean', False),
            'last-attention-amplify': ('last', 'attention', True)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    state = read(ROOT / 'run.json')
    assert state['state'] == 'complete' and len(state['jobs']) == 6
    manifest = read(ROOT / 'manifest.json')
    for name, expected in manifest['files'].items():
        assert sha(ROOT / name) == expected, name
    compare = {(r['variant'], r['task'], r['checkpoint'], r['T']): r
               for r in read(ROOT / 'analysis/comparison.json')}
    cells, jobs = 0, []
    for variant, settings in VARIANTS.items():
        for task in ('copying', 'selective-copying'):
            directory = ROOT / 'exp' / task / variant
            logs = [json.loads(line) for line in (directory / 'train_log.jsonl').read_text().splitlines()]
            steps = [r for r in logs if 'loss' in r]
            assert [r['step'] for r in steps] == list(range(100, 50001, 100))
            best = read(directory / 'best.json')
            assert best['step'] == max(steps, key=lambda r: (r['string_acc'], r['token_acc'], -r['ema_loss']))['step']
            init = read(directory / 'initialization.json')
            assert init['task'] == task and init['shared_initial_sha256'] == sha(ROOT / 'initial_model/model.safetensors')
            config = read(directory / 'run_config.json')
            reference_config = read(ROOT / 'reference' / task / 'run_config.json')
            keys = ('compression_query', 'compression_key', 'level_amplify')
            assert tuple(config[k] for k in keys) == settings
            standard = dict(compression_query='last', compression_key='attention', level_amplify=False)
            assert sum(config[k] != standard[k] for k in keys) == 1
            ignored = {'run_name', *keys}
            assert {k: v for k, v in config.items() if k not in ignored} == {
                k: v for k, v in reference_config.items() if k not in ignored}
            result = dict(variant=variant, task=task, steps=50000, best_step=best['step'], checkpoints={})
            for checkpoint, folder in [('best', 'model_best'), ('final', 'model')]:
                saved = read(directory / folder / 'config.json')
                assert tuple(saved[k] for k in keys) == settings
                assert not saved['no_level_bias'] and not saved['learnable_decay']
                evaluation_path = directory / f'evaluation-{checkpoint}.json'
                evaluation = read(evaluation_path)
                assert evaluation['complete'] and len(evaluation['results']) == 41
                weights_hash = sha(directory / folder / 'model.safetensors')
                assert weights_hash == evaluation['checkpoint_sha256']
                reference = read(ROOT / 'reference' / task / f'{checkpoint}.json')
                for horizon, cell in evaluation['results'].items():
                    observations = cell['observations']
                    assert len(observations) == cell['n'] == 256
                    assert all(len(r['target']) == len(r['prediction']) == 10 for r in observations)
                    previous = reference['results'][horizon]
                    assert [r['target'] for r in observations] == [r['target'] for r in previous['observations']]
                    digits = sum(sum(a == b for a, b in zip(r['target'], r['prediction'])) for r in observations)
                    strings = sum(r['target'] == r['prediction'] for r in observations)
                    assert (digits, strings) == (cell['token_correct'], cell['string_correct'])
                    assert (digits/2560, strings/256) == (cell['token_acc'], cell['string_acc'])
                    row = compare[variant, task, checkpoint, int(horizon)]
                    assert (row['string_correct'], row['token_acc']) == (strings, digits/2560)
                    assert (row['reference_string_correct'], row['reference_token_acc']) == (previous['string_correct'], previous['token_acc'])
                    cells += 1
                result['checkpoints'][checkpoint] = dict(weights_sha256=weights_hash, evaluation_sha256=sha(evaluation_path))
            jobs.append(result)
    assert cells == len(compare) == 492
    fields = ('variant', 'task', 'checkpoint', 'T', 'n', 'token_acc', 'string_correct')
    expected = [{k: r[k] for k in fields} for r in compare.values()]
    expected += [{k: r[k] for k in fields} for r in read(ROOT / 'reference/drop-one-comparison.json')]
    for task in ('copying', 'selective-copying'):
        for checkpoint in ('best', 'final'):
            previous = read(ROOT / 'reference' / task / f'{checkpoint}.json')
            expected += [dict(variant='next-mean-amplify', task=task, checkpoint=checkpoint,
                              T=int(t), n=r['n'], token_acc=r['token_acc'], string_correct=r['string_correct'])
                         for t, r in previous['results'].items()]
    expected += [dict(variant='last-attention-decay-historical', **{k: r[k] for k in fields if k != 'variant'})
                 for r in read(ROOT / 'baseline-metrics.json')]
    key = lambda r: (r['variant'], r['task'], r['checkpoint'], r['T'])
    combined = read(ROOT / 'analysis/comparison-all.json')
    assert len(combined) == len({key(r) for r in combined}) == 1312
    assert sorted(combined, key=key) == sorted(expected, key=key)
    zone = timezone(timedelta(hours=9))
    report = dict(passed=True, cells=cells, combined_cells=1312, combined_sources_match=True,
                  source_files=len(manifest['files']), jobs=jobs,
                  source_hashes_match=True, predictions_recounted=True, reference_targets_match=True,
                  exactly_one_standard_condition_changed=True, best_selection_matches_training=True,
                  started_jst=datetime.fromtimestamp(state['started_unix'], zone).isoformat(),
                  finished_jst=datetime.fromtimestamp(state['started_unix']+state['elapsed_seconds'], zone).isoformat(),
                  elapsed_seconds=state['elapsed_seconds'])
    (HERE / 'completion-review.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'jobs'}, indent=2))
    for job in jobs:
        print(job['variant'], job['task'], 'best step', job['best_step'])


if __name__ == '__main__':
    main()
