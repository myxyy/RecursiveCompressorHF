"""Recount raw traces with independent grammar/state interpreters."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import torch

from .train import save_json


class Parser:
    """Independent recognizer: integers 1:4 open, 5:8 close, 9:40 word, 41 end."""
    def __init__(self):
        self.stack, self.closed, self.bad = [], False, False

    def allowed(self):
        if self.bad:
            return set()
        if self.closed:
            return {41}
        if not self.stack:
            return {1, 2, 3, 4}
        return set(range(9, 41)) | {self.stack[-1]+4} | (set(range(1, 5)) if len(self.stack) < 4 else set())

    def feed(self, token):
        valid = token in self.allowed()
        self.bad |= not valid
        if token == 41:
            self.stack, self.closed, self.bad = [], False, False
        elif valid and token <= 4:
            self.stack.append(token)
        elif valid and token <= 8:
            self.stack.pop()
            self.closed = not self.stack
        return valid


def audit_pcfg(path, result):
    tensors = torch.load(path.with_suffix('.pt'), weights_only=True, map_location='cpu')
    history, predictions = tensors['history'], tensors['predictions']
    replicas, length = result['replicas'], result['requested_length']
    assert history.shape == (replicas, length+1)
    assert predictions.shape == (replicas, length)
    assert (history[:, 0] == 0).all()
    assert ((history >= 0) & (history < 64)).all()
    assert ((predictions >= 0) & (predictions < 64)).all()
    assert result['generated_model_tokens'] == replicas*length
    assert result['total_history_tokens'] == replicas*(length+1)
    if result['mode'] != 'gold':
        expected = predictions.clone()
        if result['mode'] == 'corrupt' and length >= 4096:
            expected[:, 4095] = 63
        assert torch.equal(history[:, 1:], expected)
    actual_windows = [json.loads(line) for line in path.with_suffix('.jsonl').read_text().splitlines()]
    assert actual_windows == result['windows']
    readers = [Parser() for _ in range(replicas)]
    sentences, last, sentence_valid = [[] for _ in readers], [None]*replicas, [True]*replicas
    first = [None]*replicas
    windows, stats, unique = [], collections.Counter(), set()
    boundaries = {w['end_position']: w for w in actual_windows}
    assert max(boundaries) == length
    h, p = history.tolist(), predictions.tolist()
    for pos in range(1, length+1):
        for i, reader in enumerate(readers):
            allowed = reader.allowed()
            stats['parseable_prefixes'] += bool(allowed)
            legal = p[i][pos-1] in allowed
            stats['model_legal_tokens'] += legal
            stats['model_tokens'] += 1
            if not legal and first[i] is None:
                first[i] = pos
            token = h[i][pos]
            valid = reader.feed(token)
            if result['mode'] == 'gold':
                assert valid, (i, pos, token)
            stats['history_legal_tokens'] += valid
            sentence_valid[i] &= valid
            sentences[i].append(token)
            stats[f'token_{token}'] += 1
            if token == 41:
                item = tuple(sentences[i])
                stats['sentences'] += 1
                stats['valid_sentences'] += sentence_valid[i]
                stats['immediate_repeated_sentences'] += item == last[i]
                stats['sentence_tokens_sum'] += len(item)
                unique.add(item)
                last[i], sentences[i], sentence_valid[i] = item, [], True
        if pos in boundaries:
            recorded = boundaries[pos]
            assert first == recorded['first_error']
            assert [len(s) for s in sentences] == recorded['unfinished_sentence_lengths']
            for key in set(stats) | set(recorded['stats']):
                if key != 'invalid_probability_sum':
                    assert stats.get(key, 0) == recorded['stats'].get(key, 0), (pos, key)
            probability_sum = recorded['stats'].get('invalid_probability_sum', 0)
            assert math.isfinite(probability_sum)
            assert -.01 <= probability_sum <= stats['parseable_prefixes']+.01
            windows.append(dict(end_position=pos, **dict(stats),
                                invalid_probability_sum=probability_sum,
                                unique_sentences=len(unique),
                                unfinished_sentence_max=max(map(len, sentences))))
            stats.clear()
            unique.clear()
    assert first == result['first_error']
    return dict(windows=windows, first_error=first,
                history_sha256=hashlib.sha256(history.numpy().tobytes()).hexdigest())


def audit_dialogue(path, result):
    from .tasks import Dialogue  # RNG replay only; answer checking below is independent.
    states, positions, last_set, last_correct, last_set_turn, envs = {}, {}, {}, {}, {}, {}
    counts, windows, distance = {}, collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    injected, previous_answers = collections.Counter(), {}
    injection_eligible = set()
    source_hashes = collections.defaultdict(hashlib.sha256)
    for line in path.with_suffix('.jsonl').open():
        row = json.loads(line)
        r, prompt, response, fed = row['replica'], row['prompt'], row['prediction'], row['fed']
        if r not in states:
            states[r], positions[r], last_set[r], last_correct[r], last_set_turn[r] = {}, 1, {}, {}, {}
            counts[r] = dict(questions=0, correct=0, model_generated_tokens=0, interrupted=0, first_error=None)
            envs[r] = Dialogue(result['seed']+r)
        expected_prompt, _, metadata = envs[r].next_turn()
        assert prompt == expected_prompt
        assert row['turn'] == metadata['turn']
        assert row['start'] == positions[r]
        assert prompt[0] == 1 and prompt[-2:] == [5, 2]
        op, key = prompt[1:3]
        assert key == row['key'] and 8 <= key < 24
        assert row['operation'] == ('set' if op == 3 else 'get')
        assert row['tokens_since_set'] == (row['start']-last_set[r][key] if key in last_set[r] else None)
        assert row['tokens_since_correct_support'] == (row['start']-last_correct[r][key] if key in last_correct[r] else None)
        if op == 3:
            assert len(prompt) == 6 and 24 <= prompt[3] < 40
            states[r][key] = prompt[3]
            last_set[r][key] = last_correct[r][key] = row['start']+len(prompt)
            last_set_turn[r][key] = row['turn']
            target = [6, 5]
        else:
            assert op == 4 and len(prompt) == 5
            target = [states[r][key], 5]
        assert row['turns_since_set'] == row['turn']-last_set_turn[r][key]
        assert row['target'] == target
        assert 1 <= len(response) <= 16 and len(response) == len(fed)
        assert all(isinstance(v, int) and 0 <= v < 64 for v in response+fed)
        truncated = row['externally_inserted_eot']
        assert row['end'] == row['start'] + len(prompt)+len(fed)+int(truncated)
        if result['mode'] == 'gold':
            assert fed == target and not truncated and not row['injected_error']
        else:
            expected_fed = list(response)
            if result['mode'] == 'corrupt' and row['start'] >= 4096 and op == 4:
                injection_eligible.add(r)
            should_inject = result['mode'] == 'corrupt' and not injected[r] and row['start'] >= 4096 and op == 4
            assert row['injected_error'] == should_inject
            if should_inject:
                expected_fed[0] = 24+(target[0]-24+1) % 16
                injected[r] += 1
            assert fed == expected_fed
            assert (5 not in fed[:-1]) and (fed[-1] == 5 or len(fed) == 16)
            assert truncated == (fed[-1] != 5)
        positions[r] = row['end']
        exact = response == target
        assert row['correct'] == exact
        c = counts[r]
        c['model_generated_tokens'] += len(response)
        c['interrupted'] += truncated
        win = windows[(row['start']//1024+1)*1024]
        win['turns'] += 1
        win['interrupted'] += truncated
        win['format_correct'] += len(response) == 2 and response[-1] == 5 and (response[0] == 6 if op == 3 else 24 <= response[0] < 40)
        assert math.isfinite(row['first_token_nll']) and row['first_token_nll'] >= 0
        if op == 4:
            c['questions'] += 1
            c['correct'] += exact
            win['questions'] += 1
            win['correct'] += exact
            win['first_token_correct'] += response[0] == target[0]
            win['get_nll_sum'] += row['first_token_nll']
            win['wrong_repeated_answer'] += not exact and response == previous_answers.get(r)
            previous_answers[r] = response
            if not exact and c['first_error'] is None:
                c['first_error'] = row['start']
            if fed == target:
                last_correct[r][key] = row['end']
            gap = row['tokens_since_set']
            bucket = next((v for v in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 65536] if gap <= v), 'larger')
            distance[str(bucket)]['questions'] += 1
            distance[str(bucket)]['correct'] += exact
        source_hashes[r].update(json.dumps(prompt).encode())
    assert len(counts) == len(result['replicas'])
    for summary in result['replicas']:
        r = summary['replica']
        assert positions[r] == summary['history_tokens'] >= result['requested_length']
        assert positions[r] < result['requested_length']+24
        for key, value in counts[r].items():
            assert value == summary[key], (r, key)
        assert injected[r] == int(r in injection_eligible)
    return dict(windows=[dict(end_position=k, **v) for k,v in sorted(windows.items())],
                distance=dict(distance), replicas=counts, source_hashes={k:v.hexdigest() for k,v in source_hashes.items()})


def audit_result(path):
    path = Path(path)
    result = json.loads(path.read_text())
    assert result['complete'] and result['no_state_resets']
    assert result['checkpoint_sha256'] == hashlib.sha256(Path(result['checkpoint']).read_bytes()).hexdigest()
    fn = audit_pcfg if result['config']['task'] == 'pcfg' else audit_dialogue
    return dict(path=str(path), passed=True, task=result['config']['task'],
                arch=result['config']['arch'], seed=result['config']['seed'], mode=result['mode'],
                checkpoint_step=result['checkpoint_step'], **fn(path, result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audits = []
    for path in args.results:
        audit = audit_result(path)
        audits.append(audit)
        print(f'PASS {path}', flush=True)
    save_json(args.output, dict(passed=True, results=audits))


if __name__ == '__main__':
    main()
