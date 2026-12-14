"""Six independent GPU runs dropping one component or enabling one alone.

The preceding all-components run is a frozen reference, never retrained.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from exp.copying.compression_campaign import TASKS, save, sha, verify, prepare, training, evaluation

REFERENCE = Path('/mnt/raid0/RecursiveCompressor/experiments/logkv-next-mean-amplify-20261121')
DROP_REFERENCE = Path('/mnt/raid0/RecursiveCompressor/experiments/logkv-compression-ablation-20261122')
VARIANTS = {
    'last-mean-amplify': dict(compression_query='last', compression_key='mean', level_amplify=True),
    'next-attention-amplify': dict(compression_query='next', compression_key='attention', level_amplify=True),
    'next-mean-decay': dict(compression_query='next', compression_key='mean', level_amplify=False),
}
SUITES = {
    'drop-one': VARIANTS,
    'single-only': {
        'next-attention-decay': dict(compression_query='next', compression_key='attention', level_amplify=False),
        'last-mean-decay': dict(compression_query='last', compression_key='mean', level_amplify=False),
        'last-attention-amplify': dict(compression_query='last', compression_key='attention', level_amplify=True),
    },
}
SUITE = 'drop-one'
JOBS = [(variant, task) for variant in VARIANTS for task in TASKS]


def check_config(config, variant):
    for key, expected in VARIANTS[variant].items():
        assert config[key] == expected, (variant, key, config[key])
    for key, expected in dict(no_level_bias=False, learnable_decay=False, phase_emb=False,
                              kv_norm=False, v_norm_only=False, conv_kernel_size=4,
                              self_slot=True, gated_attention=True, num_layers=2,
                              d_model=512, d_ff=1024, num_heads=8, chunk_size=4).items():
        assert config[key] == expected, (variant, key, config[key])


def prepare_ablation(root):
    assert json.loads((REFERENCE / 'run.json').read_text())['state'] == 'complete'
    verify(REFERENCE)
    if SUITE == 'single-only':
        assert json.loads((DROP_REFERENCE / 'run.json').read_text())['state'] == 'complete'
        verify(DROP_REFERENCE)
    prepare(root)
    assert sha(root / 'initial_model/model.safetensors') == sha(REFERENCE / 'initial_model/model.safetensors')
    # Same model/task/trainer implementation as the all-components reference.
    previous = json.loads((REFERENCE / 'manifest.json').read_text())['files']
    for name, digest in previous.items():
        if name.startswith('source/models/') or name in (
                'source/exp/copying/train.py', 'source/exp/copying/evaluate.py',
                'source/exp/copying/task.py', 'source/exp/selective_copying/task.py'):
            assert sha(root / name) == digest, name
    for task in TASKS:
        target = root / 'reference' / task
        target.mkdir(parents=True)
        source = REFERENCE / 'exp' / task / 'next-mean-amplify'
        for checkpoint in ('best', 'final'):
            shutil.copy2(source / f'evaluation-{checkpoint}.json', target / f'{checkpoint}.json')
        shutil.copy2(source / 'run_config.json', target / 'run_config.json')
    if SUITE == 'single-only':
        shutil.copy2(DROP_REFERENCE / 'analysis/comparison.json', root / 'reference/drop-one-comparison.json')
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest.update(reference=str(REFERENCE), suite=SUITE, same_model_task_and_trainer_source=True,
                    variants=VARIANTS, gpu_jobs=[dict(gpu=i, variant=v, task=t) for i, (v, t) in enumerate(JOBS)])
    manifest['files'].update({str(p.relative_to(root)): sha(p) for p in (root / 'reference').rglob('*.json')})
    save(root / 'manifest.json', manifest)


def audit_run(root, variant, task, name, smoke=False):
    directory = root / 'exp' / task / name
    run_config = json.loads((directory / 'run_config.json').read_text())
    reference_config = json.loads((root / 'reference' / task / 'run_config.json').read_text())
    allowed = {'run_name', *VARIANTS[variant]}
    if smoke:
        allowed.add('steps')
    assert {k: v for k, v in run_config.items() if k not in allowed} == {
        k: v for k, v in reference_config.items() if k not in allowed}
    init = json.loads((directory / 'initialization.json').read_text())
    assert init['shared_initial_sha256'] == sha(root / 'initial_model/model.safetensors')
    assert init['task'] == task
    rows = []
    for checkpoint, folder in [('best', 'model_best'), ('final', 'model')]:
        check_config(json.loads((directory / folder / 'config.json').read_text()), variant)
        report = json.loads((directory / f'evaluation-{checkpoint}.json').read_text())
        assert report['complete'] and len(report['results']) == (3 if smoke else 41)
        assert report['checkpoint_sha256'] == sha(directory / folder / 'model.safetensors')
        previous = json.loads((root / 'reference' / task / f'{checkpoint}.json').read_text())
        for horizon, result in report['results'].items():
            obs = result['observations']
            samples = 8 if smoke else 256
            assert result['n'] == len(obs) == samples
            assert all(len(r['target']) == len(r['prediction']) == 10 for r in obs)
            correct = sum(sum(a == b for a, b in zip(r['target'], r['prediction'])) for r in obs)
            exact = sum(r['target'] == r['prediction'] for r in obs)
            assert (correct, exact) == (result['token_correct'], result['string_correct'])
            assert (correct/(samples*10), exact/samples) == (result['token_acc'], result['string_acc'])
            if not smoke:
                old = previous['results'][horizon]
                assert [r['target'] for r in obs] == [r['target'] for r in old['observations']]
                rows.append(dict(variant=variant, task=task, checkpoint=checkpoint, T=int(horizon),
                                 n=samples, token_acc=result['token_acc'], string_correct=exact,
                                 reference_token_acc=old['token_acc'], reference_string_correct=old['string_correct']))
    return rows


def summarize(root):
    rows = [row for variant, task in JOBS for row in audit_run(root, variant, task, variant)]
    assert len(rows) == 492
    out = root / 'analysis'
    out.mkdir(exist_ok=False)
    save(out / 'comparison.json', rows)
    if SUITE == 'single-only':
        # Retain the historical standard as a separately labelled reference.
        fields = ('variant', 'task', 'checkpoint', 'T', 'n', 'token_acc', 'string_correct')
        combined = [{k: r[k] for k in fields} for r in rows]
        combined += [{k: r[k] for k in fields} for r in json.loads(
            (root / 'reference/drop-one-comparison.json').read_text())]
        for task in TASKS:
            for checkpoint in ('best', 'final'):
                reference = json.loads((root / 'reference' / task / f'{checkpoint}.json').read_text())
                combined += [dict(variant='next-mean-amplify', task=task, checkpoint=checkpoint,
                                  T=int(t), n=r['n'], token_acc=r['token_acc'], string_correct=r['string_correct'])
                             for t, r in reference['results'].items()]
        combined += [dict(variant='last-attention-decay-historical', **{k: r[k] for k in fields if k != 'variant'})
                     for r in json.loads((root / 'baseline-metrics.json').read_text())]
        assert len(combined) == 1312
        save(out / 'comparison-all.json', combined)
    lines = ['# Compression ablations', '',
             'Reference: next / mean / amplify. Same initial weights, model, task and trainer source.', '',
             '| Variant | Task | Checkpoint | T | Exact / 256 | Reference / 256 | Token accuracy | Reference |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['T'] in (64, 256, 1024, 2048, 8192, 131072):
            lines.append(f"| {r['variant']} | {r['task']} | {r['checkpoint']} | {r['T']} | "
                         f"{r['string_correct']} | {r['reference_string_correct']} | "
                         f"{r['token_acc']:.2%} | {r['reference_token_acc']:.2%} |")
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for checkpoint in ('best', 'final'):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for i, task in enumerate(TASKS):
            for variant in VARIANTS:
                data = [r for r in rows if r['task'] == task and r['checkpoint'] == checkpoint and r['variant'] == variant]
                for j, metric, scale in [(0, 'string_correct', 256), (1, 'token_acc', 1)]:
                    axes[i, j].plot([r['T'] for r in data], [r[metric]/scale for r in data], label=variant)
            for j, metric, scale in [(0, 'string_correct', 256), (1, 'token_acc', 1)]:
                axes[i, j].plot([r['T'] for r in data], [r['reference_'+metric]/scale for r in data], '--', color='black', label='next-mean-amplify')
                axes[i, j].set(xscale='log', ylim=(-.02, 1.02), xlabel='T',
                               title=f'{task} {checkpoint}: ' + ('exact accuracy' if j == 0 else 'token accuracy'))
                axes[i, j].legend(fontsize=7)
                axes[i, j].grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(out / f'comparison-{checkpoint}.png', dpi=160)
        plt.close(fig)
    save(out / 'review.json', dict(passed=True, cells=492, initial_weights_match=True,
         model_task_trainer_source_match_reference=True, saved_settings_checked=True,
         source_hashes_match=True, predictions_recounted=True, reference_targets_match=True, seeds=1))


def workers(root, phase, timeout):
    children, logs = [], []
    try:
        for gpu, (variant, task) in enumerate(JOBS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), DATA_DIR=str(root),
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            log = (root / f'{phase}-{variant}-{task}.log').open('x')
            logs.append(log)
            child = subprocess.Popen([sys.executable, '-m', 'exp.copying.compression_ablation',
                '--root', str(root), '--phase', phase, '--suite', SUITE, '--variant', variant, '--task', task],
                cwd=root / 'source', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
        deadline = time.monotonic() + timeout
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None, 0) for p in children):
                raise RuntimeError('Worker failed; inspect logs. No automatic retry.')
            if time.monotonic() >= deadline:
                raise TimeoutError('Whole campaign time limit exceeded')
            time.sleep(5)
        assert all(p.returncode == 0 for p in children)
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for log in logs:
            log.close()


def main():
    global SUITE, VARIANTS, JOBS
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'preflight', 'run'], required=True)
    parser.add_argument('--suite', choices=SUITES, default='drop-one')
    parser.add_argument('--variant', choices=[v for variants in SUITES.values() for v in variants])
    parser.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    # Each CLI process selects one immutable suite before constructing workers.
    SUITE = args.suite
    VARIANTS = SUITES[SUITE]
    JOBS = [(variant, task) for variant in VARIANTS for task in TASKS]
    if args.variant and args.variant not in VARIANTS:
        parser.error('--variant does not belong to --suite')
    root = args.root.resolve()
    if args.phase == 'prepare':
        return prepare_ablation(root)
    verify(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest.get('suite', 'drop-one') == SUITE and manifest['variants'] == VARIANTS
    if args.task:
        assert args.variant
        smoke = args.phase == 'preflight'
        name = f'preflight-{args.variant}' if smoke else args.variant
        training(root, args.task, 300 if smoke else 50000, name, fullsize=smoke, **VARIANTS[args.variant])
        evaluation(root, args.task, name, smoke=smoke)
        audit_run(root, args.variant, args.task, name, smoke=smoke)
        return
    def interrupted(signum, frame):
        raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (root / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        destination = root / f'{args.phase}.json'
        if destination.exists():
            raise FileExistsError(destination)
        started = time.time()
        timeout = 1800
        if args.phase == 'run':
            preflight = json.loads((root / 'preflight.json').read_text())
            assert preflight['state'] == 'complete' and preflight['estimated_hours'] < 7.5
            timeout = preflight['started_unix'] + 7.5*3600 - started
            assert timeout > preflight['estimated_hours']*3600
        record = dict(state='running', suite=SUITE, started_unix=started, pid=os.getpid(),
                      jobs=[dict(gpu=i, variant=v, task=t) for i, (v, t) in enumerate(JOBS)], gpu_limit=6)
        save(destination, record)
        try:
            workers(root, args.phase, timeout)
            verify(root)
            if args.phase == 'preflight':
                timings = {f'{v}/{t}': json.loads((root/'exp'/t/f'preflight-{v}/timing.json').read_text()) for v, t in JOBS}
                record.update(timings=timings, estimated_hours=max(r['seconds'] for r in timings.values())*50000/300*1.15/3600+1)
            else:
                summarize(root)
                verify(root)
            record['state'] = 'complete'
        except BaseException as error:
            record.update(state='failed', error=str(error))
            raise
        finally:
            record['elapsed_seconds'] = time.time()-started
            save(destination, record)
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
