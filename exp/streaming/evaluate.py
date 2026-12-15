"""Unmasked continuous generation; exact traces and window metrics on RAID.

Gold history and model feedback use identical user/oracle RNG streams. Dialogue
responses are greedy, capped at 16 tokens: an interrupted turn is counted as a
failure and its externally inserted EOT is recorded, never hidden. PCFG uses
temperature 1 without top-k or grammar constraints. No model state is reset.
"""
import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .models import build
from .tasks import BOS, END, EOT, GET, SET, VALUES, Dialogue, Grammar
from .train import save_json


def load_checkpoint(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg = saved['config']
    model = build(cfg['arch'], cfg['seed'], cfg['width'], cfg['layers'])
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device).eval(), saved


def pcfg(model, length, replicas, seed, mode, destination, device, window=1024):
    oracles = [Grammar() for _ in range(replicas)]
    parsers = [Grammar() for _ in range(replicas)]
    rngs = [random.Random(seed+i) for i in range(replicas)]
    sampler = torch.Generator(device=device).manual_seed(seed)
    history = torch.empty(replicas, length+1, dtype=torch.long)
    predictions = torch.empty(replicas, length, dtype=torch.long)
    history[:, 0] = BOS
    state, current = None, torch.full((replicas,), BOS, device=device)
    first_error, sentence, previous_sentence = [None]*replicas, [[] for _ in parsers], [None]*replicas
    stats, windows = collections.Counter(), []
    started = time.monotonic()
    with (destination.with_suffix('.jsonl')).open('x', buffering=1) as log:
        for position in range(1, length+1):
            logits, state = model.predict(current, state)
            probabilities = logits.float().softmax(-1)
            proposed = torch.multinomial(probabilities, 1, generator=sampler)[:, 0].cpu().tolist()
            cpu_probabilities = probabilities.cpu()
            fed = []
            for i, token in enumerate(proposed):
                distribution = parsers[i].distribution()
                if distribution:
                    stats['parseable_prefixes'] += 1
                    stats['invalid_probability_sum'] += 1-float(cpu_probabilities[i, list(distribution)].sum())
                legal = token in distribution
                stats['model_legal_tokens'] += legal
                stats['model_tokens'] += 1
                if not legal and first_error[i] is None:
                    first_error[i] = position
                token_in = oracles[i].sample(rngs[i]) if mode == 'gold' else token
                # Inject one grammar error into the actual input history, not the oracle.
                if mode == 'corrupt' and position == 4096:
                    token_in = 63
                valid = parsers[i].accept(token_in)
                stats['history_legal_tokens'] += valid
                sentence[i].append(token_in)
                if token_in == END:
                    item = tuple(sentence[i])
                    # Every invalid token before END has been counted. Sentence validity
                    # additionally checks with a fresh independent parser.
                    validator = Grammar()
                    valid_sentence = all([validator.accept(t) for t in item])
                    stats['sentences'] += 1
                    stats['valid_sentences'] += valid_sentence
                    stats['immediate_repeated_sentences'] += item == previous_sentence[i]
                    stats['sentence_tokens_sum'] += len(item)
                    previous_sentence[i], sentence[i] = item, []
                stats[f'token_{token_in}'] += 1
                fed.append(token_in)
            predictions[:, position-1] = torch.tensor(proposed)
            history[:, position] = torch.tensor(fed)
            current = torch.tensor(fed, device=device)
            if position % window == 0 or position == length:
                record = dict(end_position=position, stats=dict(stats), first_error=first_error.copy(),
                              unfinished_sentence_lengths=[len(s) for s in sentence],
                              seconds=time.monotonic()-started)
                windows.append(record)
                log.write(json.dumps(record)+'\n')
                print(json.dumps({k:v for k,v in record.items() if k != 'stats'}), flush=True)
                stats.clear()
    torch.save(dict(history=history, predictions=predictions), destination.with_suffix('.pt'))
    return dict(windows=windows, first_error=first_error, generated_model_tokens=length*replicas,
                total_history_tokens=(length+1)*replicas, replicas=replicas, temperature=1.,
                no_grammar_mask=True, no_state_resets=True)


def dialogue(model, length, replicas, seed, mode, destination, device, window=1024):
    summaries = []
    with destination.with_suffix('.jsonl').open('x', buffering=1) as log:
        for replica in range(replicas):
            env = Dialogue(seed+replica)
            state, history_length, generated, interrupted, injected = None, 0, 0, 0, False
            last_set, last_correct = {}, {}
            first_error, correct, questions = None, 0, 0
            next_log = window

            def consume(tokens):
                nonlocal state, history_length
                ids = torch.tensor([tokens], device=device)
                logits, state = model.step(ids, state)
                history_length += len(tokens)
                return logits[:, -1]

            consume([BOS])
            while history_length < length:
                prompt, target, metadata = env.next_turn()
                start = history_length
                logits = consume(prompt)
                key = metadata['key']
                gap_set = start - last_set[key] if key in last_set else None
                gap_correct = start - last_correct[key] if key in last_correct else None
                if prompt[1] == SET:
                    last_set[key] = last_correct[key] = history_length
                response, fed, first_nll, truncated, injection = [], [], None, False, False
                limit = len(target) if mode == 'gold' else 16
                for j in range(limit):
                    token = int(logits.argmax(-1).item())
                    if j == 0:
                        first_nll = -float(logits.float().log_softmax(-1)[0, target[0]])
                    response.append(token)
                    actual = target[j] if mode == 'gold' else token
                    if mode == 'corrupt' and not injected and start >= 4096 and prompt[1] == GET and j == 0:
                        actual = VALUES[(VALUES.index(target[0])+1) % len(VALUES)]
                        injected, injection = True, True
                    fed.append(actual)
                    logits = consume([actual])
                    generated += 1
                    if mode != 'gold' and actual == EOT:
                        break
                if mode != 'gold' and fed[-1] != EOT:
                    truncated = True
                    interrupted += 1
                    consume([EOT])  # user interrupts runaway output after 16 tokens
                exact = response == target
                if prompt[1] == GET:
                    questions += 1
                    correct += exact
                    if not exact and first_error is None:
                        first_error = start
                    if fed == target:
                        last_correct[key] = history_length
                record = dict(replica=replica, start=start, end=history_length, prompt=prompt,
                              target=target, prediction=response, fed=fed, correct=exact,
                              first_token_nll=first_nll, externally_inserted_eot=truncated,
                              injected_error=injection, tokens_since_set=gap_set,
                              tokens_since_correct_support=gap_correct, **metadata)
                log.write(json.dumps(record)+'\n')
                if history_length >= next_log:
                    print(json.dumps(dict(replica=replica, position=history_length,
                                          questions=questions, correct=correct, interrupted=interrupted)), flush=True)
                    next_log += window
            summaries.append(dict(replica=replica, history_tokens=history_length,
                                  model_generated_tokens=generated, questions=questions,
                                  correct=correct, first_error=first_error, interrupted=interrupted))
    return dict(replicas=summaries, temperature=0., max_response_tokens=16,
                no_state_resets=True, oracle_updates='user SET only')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['gold', 'free', 'corrupt'], required=True)
    parser.add_argument('--length', type=int, default=65536)
    parser.add_argument('--replicas', type=int, default=4)
    parser.add_argument('--seed', type=int, default=50000)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.jsonl').exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    model, saved = load_checkpoint(args.checkpoint, args.device)
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
        fn = pcfg if saved['config']['task'] == 'pcfg' else dialogue
        result = fn(model, args.length, args.replicas, args.seed, args.mode, args.output, args.device)
    result.update(config=saved['config'], checkpoint=str(args.checkpoint), checkpoint_step=saved['step'],
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  mode=args.mode, requested_length=args.length, seed=args.seed,
                  seconds=time.monotonic()-started, complete=True)
    save_json(args.output, result)


if __name__ == '__main__':
    main()
