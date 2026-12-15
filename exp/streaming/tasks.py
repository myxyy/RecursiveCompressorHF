"""Executable oracles; token IDs have no external tokenizer dependency."""
import random

import torch

VOCAB = 64
BOS = 0
# PCFG: S -> open_i B_1 close_i END; B_d -> word B_d | S_child B_d | eps.
# At depth 4, child production is disabled (word=.8, eps=.2).
OPEN = tuple(range(1, 5))
CLOSE = tuple(range(5, 9))
WORDS = tuple(range(9, 41))
END = 41
# Dialogue uses a separate vocabulary, also of size 64.
USER, ASSISTANT, SET, GET, EOT, OK = 1, 2, 3, 4, 5, 6
KEYS = tuple(range(8, 24))
VALUES = tuple(range(24, 40))


class Grammar:
    def __init__(self):
        self.stack = []
        self.end_pending = False
        self.broken = False

    def distribution(self):
        if self.broken:
            return {}
        if self.end_pending:
            return {END: 1.0}
        if not self.stack:
            return dict.fromkeys(OPEN, .25)
        p_word = .8 if len(self.stack) == 4 else .45
        result = dict.fromkeys(WORDS, p_word / len(WORDS))
        result[CLOSE[self.stack[-1]]] = .2
        if len(self.stack) < 4:
            result.update(dict.fromkeys(OPEN, .35 / len(OPEN)))
        return result

    def accept(self, token):
        """Validate without correcting model output; END resynchronizes parser only."""
        valid = token in self.distribution()
        if not valid:
            self.broken = True
        if token == END:
            self.stack.clear()
            self.end_pending = self.broken = False
        elif valid:
            if token in OPEN:
                self.stack.append(token - OPEN[0])
            elif token in CLOSE:
                self.stack.pop()
                self.end_pending = not self.stack
        return valid

    def sample(self, rng):
        distribution = self.distribution()
        draw = rng.random()
        for token, probability in distribution.items():
            draw -= probability
            if draw <= 0:
                self.accept(token)
                return token
        token = next(reversed(distribution))  # roundoff only
        self.accept(token)
        return token


class Dialogue:
    """Authoritative state changes only on user SET, never on assistant answers."""
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.state = {}
        self.turn = 0
        self.last_set = {}

    def next_turn(self):
        # Initialize all keys explicitly, then alternate random SET/GET operations.
        key = KEYS[self.turn] if self.turn < len(KEYS) else self.rng.choice(KEYS)
        is_set = self.turn < len(KEYS) or self.rng.random() < .5
        if is_set:
            value = self.rng.choice(VALUES)
            self.state[key] = value
            self.last_set[key] = self.turn
            prompt, answer = [USER, SET, key, value, EOT, ASSISTANT], [OK, EOT]
        else:
            prompt, answer = [USER, GET, key, EOT, ASSISTANT], [self.state[key], EOT]
        metadata = dict(turn=self.turn, key=key, operation='set' if is_set else 'get',
                        turns_since_set=self.turn - self.last_set[key])
        self.turn += 1
        return prompt, answer, metadata


def batch(task, length, size, rng):
    """Explicit next-token shift, with assistant-only loss for dialogue."""
    inputs, targets = [], []
    for _ in range(size):
        tokens, supervised = [BOS], [False]
        if task == 'pcfg':
            grammar = Grammar()
            while len(tokens) <= length:
                tokens.append(grammar.sample(rng))
                supervised.append(True)
        elif task == 'dialogue':
            env = Dialogue(rng.randrange(2**63))
            while len(tokens) <= length:
                prompt, answer, _ = env.next_turn()
                tokens.extend(prompt + answer)
                supervised.extend([False] * len(prompt) + [True] * len(answer))
        else:
            raise ValueError(task)
        inputs.append(tokens[:length])
        targets.append([t if s else -100 for t, s in zip(tokens[1:length+1], supervised[1:length+1])])
    return torch.tensor(inputs), torch.tensor(targets)
