"""Read-only recount of the completed experiment; writes only a new review file."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-20261121')
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run = read(ROOT / 'run.json')
    assert run['state'] == 'complete'
    manifest = read(ROOT / 'manifest.json')
    for name, expected in manifest['files'].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in read(ROOT / 'analysis_code/manifest.json').items():
        assert sha(ROOT / 'analysis_code' / name) == expected, name
    comparisons = {(r['task'], r['checkpoint'], r['T']): r
                   for r in read(ROOT / 'analysis/comparison.json')}
    baseline = {(r['task'], r['checkpoint'], r['T']): r
                for r in read(ROOT / 'baseline-metrics.json')}
    report = dict(passed=True, source_files=len(manifest['files']), cells=0,
                  source_and_analysis_code_hashes_match=True, tasks={},
                  started_unix=run['started_unix'], elapsed_seconds=run['elapsed_seconds'])
    for task in ('copying', 'selective-copying'):
        directory = ROOT / 'exp' / task / 'next-mean-amplify'
        logs = [json.loads(line) for line in (directory / 'train_log.jsonl').read_text().splitlines()]
        steps = [r for r in logs if 'loss' in r]
        assert [r['step'] for r in steps] == list(range(100, 50001, 100))
        initialization = read(directory / 'initialization.json')
        assert initialization['task'] == task
        assert initialization['shared_initial_sha256'] == sha(ROOT / 'initial_model/model.safetensors')
        task_report = dict(steps=50000, best=read(directory / 'best.json'), checkpoints={})
        for checkpoint, folder in [('best', 'model_best'), ('final', 'model')]:
            config = read(directory / folder / 'config.json')
            assert (config['compression_query'], config['compression_key'], config['level_amplify']) == ('next', 'mean', True)
            assert not config['learnable_decay'] and not config['no_level_bias']
            assert config['num_layers'] == 2 and config['conv_kernel_size'] == 4
            evaluation_path = directory / f'evaluation-{checkpoint}.json'
            evaluation = read(evaluation_path)
            assert evaluation['complete'] and len(evaluation['results']) == 41
            weights_hash = sha(directory / folder / 'model.safetensors')
            assert weights_hash == evaluation['checkpoint_sha256']
            for horizon, cell in evaluation['results'].items():
                observations = cell['observations']
                assert len(observations) == cell['n'] == 256
                assert all(len(r['target']) == len(r['prediction']) == 10 for r in observations)
                digits = sum(sum(a == b for a, b in zip(r['target'], r['prediction'])) for r in observations)
                strings = sum(r['target'] == r['prediction'] for r in observations)
                assert (digits, strings) == (cell['token_correct'], cell['string_correct'])
                assert (digits/2560, strings/256) == (cell['token_acc'], cell['string_acc'])
                comparison = comparisons[task, checkpoint, int(horizon)]
                control = baseline[task, checkpoint, int(horizon)]
                assert (comparison['string_correct'], comparison['token_acc']) == (strings, digits/2560)
                assert (comparison['baseline_string_correct'], comparison['baseline_token_acc']) == (control['string_correct'], control['token_acc'])
                report['cells'] += 1
            task_report['checkpoints'][checkpoint] = dict(weights_sha256=weights_hash,
                                                          evaluation_sha256=sha(evaluation_path))
        report['tasks'][task] = task_report
    assert report['cells'] == len(comparisons) == 164
    (HERE / 'completion-review.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
