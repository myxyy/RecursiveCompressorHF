"""Verify campaign coverage and export reproducible numeric report artifacts."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import torch

from .audit import audit_result
from .eval_campaign import state_hash
from .models import build
from .train import save_json, state_hash as recorded_initial_hash


def canonical_initial_hash(config):
    model=build(config['arch'],config['seed'],config['width'],config['layers'])
    # Preserve and verify the original order-sensitive record, then compare
    # identical named tensors in canonical order across architectures.
    assert recorded_initial_hash(model)==config['initial_state_sha256']
    state=model.state_dict()
    return state_hash({key:state[key] for key in sorted(state)})


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def window_metrics(task, windows, mode):
    sums = collections.Counter()
    for window in windows:
        for key, value in window.items():
            if key != 'end_position':
                sums[key] += value
    if task == 'pcfg':
        return dict(
            model_legal_fraction=ratio(sums['model_legal_tokens'], sums['model_tokens']),
            illegal_probability=ratio(sums['invalid_probability_sum'], sums['parseable_prefixes']),
            conditional_illegal_sample_rate=ratio(sums['parseable_prefixes']-sums['model_legal_tokens'], sums['parseable_prefixes']),
            valid_sentence_rate=ratio(sums['valid_sentences'], sums['sentences']) if mode != 'gold' else None,
            repeated_sentence_rate=ratio(sums['immediate_repeated_sentences'], sums['sentences']) if mode != 'gold' else None,
            sentence_count=sums['sentences'], valid_sentence_count=sums['valid_sentences'],
            model_tokens=sums['model_tokens'],
            unfinished_sentence_max=max((w['unfinished_sentence_max'] for w in windows), default=0))
    return dict(get_accuracy=ratio(sums['correct'], sums['questions']),
                first_token_accuracy=ratio(sums['first_token_correct'], sums['questions']),
                get_nll=ratio(sums['get_nll_sum'], sums['questions']),
                response_format_accuracy=ratio(sums['format_correct'], sums['turns']),
                interrupted_rate=ratio(sums['interrupted'], sums['turns']),
                wrong_repeated_answer_rate=ratio(sums['wrong_repeated_answer'], sums['questions']),
                questions=sums['questions'], correct=sums['correct'], turns=sums['turns'])


def training_audit(root, plan, partial):
    runs = []
    for task in plan['tasks']:
        for seed in plan['seeds']:
            pair = []
            for arch in plan['architectures']:
                run = root/'runs'/f'{task}-{arch}-seed{seed}'
                if partial and not (run/'complete.json').exists():
                    continue
                complete = json.loads((run/'complete.json').read_text())
                config = json.loads((run/'config.json').read_text())
                log = [json.loads(line) for line in (run/'train.jsonl').read_text().splitlines()]
                assert complete['steps'] == config['steps'] == plan['steps']
                assert config['task'] == task and config['seed'] == seed and config['arch'] == arch
                for key in ('width', 'layers', 'batch_size', 'max_length'):
                    assert config[key] == plan[key]
                measurements = [row for row in log if 'validation' in row]
                logs = [row for row in log if 'data_sha256' in row]
                assert logs[-1]['step'] == plan['steps']
                for key in ('tokens', 'supervised_tokens', 'data_sha256'):
                    assert complete[key] == logs[-1][key]
                assert complete['final_validation'] == measurements[-1]['validation']
                assert complete['best_validation_nll'] == min(r['validation']['nll'] for r in measurements)
                checkpoints = {}
                for name in ('best', 'final'):
                    path = run/f'{name}.pt'
                    saved = torch.load(path, weights_only=False, map_location='cpu')
                    assert json.loads(json.dumps(saved['config'])) == config
                    assert all(torch.isfinite(v).all() for v in saved['model'].values())
                    matching = next(r for r in measurements if r['step'] == saved['step'])
                    assert saved['validation'] == matching['validation']
                    if name == 'best':
                        assert saved['validation']['nll'] == complete['best_validation_nll']
                    else:
                        assert saved['step'] == complete['steps'] and saved['tokens'] == complete['tokens']
                    checkpoints[name] = dict(step=saved['step'], validation=saved['validation'],
                                            model_sha256=state_hash(saved['model']),
                                            file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    del saved
                item = dict(task=task, arch=arch, seed=seed, **complete,
                            parameters=config['parameters'], initial_sha256=config['initial_state_sha256'],
                            initial_canonical_sha256=canonical_initial_hash(config),
                            checkpoints=checkpoints)
                runs.append(item)
                pair.append(item)
            if len(pair) == 2:
                for key in ('initial_canonical_sha256', 'parameters', 'tokens', 'supervised_tokens', 'data_sha256'):
                    assert pair[0][key] == pair[1][key], (task, seed, key)
    return runs


def collect(root, partial=False):
    plan = json.loads((root/'plan.json').read_text())
    for name in ('manifest.json', 'evaluation-manifest.json'):
        manifest = json.loads((root/name).read_text())
        for relative, expected in manifest['files'].items():
            assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == expected, relative
    if not partial:
        assert json.loads((root/'training-status.json').read_text())['complete']
        assert json.loads((root/'evaluation-status.json').read_text())['complete']
    training = training_audit(root, plan, partial)
    cells, missing = [], []
    for trained in training:
        task, arch, seed = [trained[k] for k in ('task','arch','seed')]
        run = root/'runs'/f'{task}-{arch}-seed{seed}'
        index_path = run/'evaluation-index.json'
        if partial and not index_path.exists():
            missing.append(run.name)
            continue
        index = json.loads(index_path.read_text())
        if not partial:
            assert index['complete']
        for checkpoint in plan['checkpoints']:
            assert index['checkpoints'][checkpoint] == {k: trained['checkpoints'][checkpoint][k]
                                                        for k in ('step','model_sha256','file_sha256')}
            for mode in plan['evaluation_modes']:
                item = index.get('results', {}).get(checkpoint, {}).get(mode)
                if partial and item is None:
                    missing.append(f'{run.name}/{checkpoint}/{mode}')
                    continue
                path = run/item['result']
                audited = audit_result(path)  # recount again, not just trusting audit.passed
                original = json.loads((run/item['audit']).read_text())
                assert json.loads(json.dumps(audited)) == original
                result = json.loads(path.read_text())
                assert result['requested_length'] == plan['evaluation_length']
                assert (result['replicas'] if task == 'pcfg' else len(result['replicas'])) == plan['evaluation_replicas']
                assert result['mode'] == mode and result['config']['seed'] == seed
                assert result['config']['task'] == task and result['config']['arch'] == arch
                assert result['seed']==50000
                source_checkpoint = item.get('reused_from', checkpoint)
                assert result['checkpoint_sha256'] == trained['checkpoints'][source_checkpoint]['file_sha256']
                if source_checkpoint != checkpoint:
                    assert index['exact_best_final_weights_equal']
                    assert trained['checkpoints'][source_checkpoint]['model_sha256'] == trained['checkpoints'][checkpoint]['model_sha256']
                metrics = dict(all=window_metrics(task, audited['windows'], mode),
                               early=window_metrics(task, [w for w in audited['windows'] if w['end_position'] <= 4096], mode),
                               late=window_metrics(task, [w for w in audited['windows'] if 32768 < w['end_position'] <= 65536], mode))
                cells.append(dict(task=task, arch=arch, seed=seed, checkpoint=checkpoint, mode=mode,
                                  source=str(path), checkpoint_step=trained['checkpoints'][checkpoint]['step'],
                                  metrics=metrics, audit=audited, reused_from=item.get('reused_from')))
    expected = len(plan['tasks'])*len(plan['architectures'])*len(plan['seeds'])*len(plan['checkpoints'])*len(plan['evaluation_modes'])
    complete = len(cells) == expected and len(training) == 12 and not missing
    gold_histories={c['audit']['history_sha256'] for c in cells if c['task']=='pcfg' and c['mode']=='gold'}
    assert len(gold_histories)<=1, 'Gold input histories differ across conditions'
    if not partial:
        assert complete, (len(cells), expected, missing)
    return dict(complete=complete, expected_cells=expected, actual_cells=len(cells), missing=missing,
                plan=plan, training=training, cells=cells,
                oracle=json.loads((root/'oracle-validation.json').read_text()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = collect(args.root, args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    print(json.dumps(dict(complete=report['complete'], training=len(report['training']),
                         actual_cells=report['actual_cells'], expected_cells=report['expected_cells'])))


if __name__ == '__main__':
    main()
