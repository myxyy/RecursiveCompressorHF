"""Exact overlap between sampled MiniPile training windows and validation text."""

import torch

from . import train as training
from .bytes_data import PAD, TRAIN_WIDTH


def find(train, valid, seed):
    """Count distinct validation targets covered by exact training windows.

    Search at every byte offset. The first byte of a match supplies context
    and the remaining 256 are shifted prediction targets. Overlapping matches
    within a document count their common targets only once.
    """
    windows = set()
    for x, y in training.byte_batches(train, seed):
        batch = torch.cat((x[:, :1], y), dim=1).byte().numpy()
        windows.update(row.tobytes() for row in batch)

    rows = []
    matched_targets = 0
    for index, row in enumerate(valid):
        text = row[row != PAD].byte().numpy().tobytes()
        covered_end = 0
        for start in range(len(text) - TRAIN_WIDTH + 1):
            end = start + TRAIN_WIDTH
            if text[start:end] in windows:
                matched_targets += end - max(start + 1, covered_end)
                covered_end = end
        if covered_end:
            rows.append(index)
    return dict(rows=rows, matched_targets=matched_targets)
