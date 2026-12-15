import hashlib
import json

import pytest
import torch

from .audit import audit_result
from .evaluate import dialogue, pcfg
from .summarize import window_metrics


class Cycle:
    def predict(self, tokens, hidden=None):
        position = hidden or 0
        logits = torch.full((len(tokens), 64), -100.)
        logits[:, [1, 9, 5, 41][position % 4]] = 100.
        return logits, position+1


class NeverEnding:
    def step(self, tokens, hidden=None):
        logits = torch.full((*tokens.shape, 64), -100.)
        logits[:, :, 63] = 100.
        return logits, (hidden or 0)+tokens.shape[1]


def finish(path, result, task, mode, length=4200):
    checkpoint = path.parent/'checkpoint'
    checkpoint.write_bytes(b'fixture')
    result.update(complete=True, no_state_resets=True, requested_length=length,
                  mode=mode, seed=50000, checkpoint=str(checkpoint),
                  checkpoint_sha256=hashlib.sha256(b'fixture').hexdigest(),
                  checkpoint_step=0, config=dict(task=task, arch='fixture', seed=0))
    path.write_text(json.dumps(result))


@pytest.mark.parametrize('mode', ['gold', 'free', 'corrupt'])
def test_pcfg_evaluation_independent_audit(tmp_path, mode):
    path = tmp_path/'pcfg.json'
    result = pcfg(Cycle(), 4200, 1, 50000, mode, path, 'cpu')
    finish(path, result, 'pcfg', mode)
    audited = audit_result(path)
    assert audited['passed']
    metrics = window_metrics('pcfg', audited['windows'], mode)
    if mode == 'free':
        assert metrics['valid_sentence_rate'] == 1.
        assert metrics['repeated_sentence_rate'] == 1049/1050
        assert result['first_error'] == [None]
        assert sum(w['stats']['valid_sentences'] for w in result['windows']) == 1050
        assert sum(w['stats']['immediate_repeated_sentences'] for w in result['windows']) == 1049
    if mode == 'corrupt':
        trace = torch.load(path.with_suffix('.pt'), weights_only=True)
        assert trace['history'][0, 4096] == 63
        assert trace['predictions'][0, 4095] == 41
    if mode == 'gold':
        assert metrics['valid_sentence_rate'] is None
    result['windows'][0]['stats']['model_legal_tokens'] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(AssertionError):
        audit_result(path)


@pytest.mark.parametrize('length', [4096, 4100, 4121])
def test_dialogue_injection_boundary_depends_on_actual_get(tmp_path, length):
    path = tmp_path/'boundary.json'
    result = dialogue(NeverEnding(), length, 1, 50000, 'corrupt', path, 'cpu')
    finish(path, result, 'dialogue', 'corrupt', length)
    assert audit_result(path)['passed']
    rows = [json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
    eligible = any(r['start'] >= 4096 and r['operation'] == 'get' for r in rows)
    assert sum(r['injected_error'] for r in rows) == int(eligible)


@pytest.mark.parametrize('mode', ['gold', 'free', 'corrupt'])
def test_dialogue_feedback_interruptions_and_audit(tmp_path, mode):
    path = tmp_path/'dialogue.json'
    result = dialogue(NeverEnding(), 4200, 1, 50000, mode, path, 'cpu')
    finish(path, result, 'dialogue', mode)
    audited = audit_result(path)
    assert audited['passed']
    metrics = window_metrics('dialogue', audited['windows'], mode)
    assert metrics['get_accuracy'] == 0.
    assert metrics['interrupted_rate'] == (0. if mode == 'gold' else 1.)
    rows = [json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
    assert result['replicas'][0]['correct'] == 0
    if mode == 'gold':
        assert all(r['fed'] == r['target'] and not r['externally_inserted_eot'] for r in rows)
    else:
        assert all(r['externally_inserted_eot'] and len(r['prediction']) == 16 for r in rows)
    if mode == 'corrupt':
        assert sum(r['injected_error'] for r in rows) == 1
    i = next(i for i,r in enumerate(rows) if r['operation'] == 'get')
    rows[i]['target'][0] = 63
    path.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(AssertionError):
        audit_result(path)
