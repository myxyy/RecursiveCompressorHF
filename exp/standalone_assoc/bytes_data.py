"""Fixed, offline MiniPile byte sequences for causal next-byte prediction."""

from collections.abc import Iterator
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch


DEFAULT_PATH = Path(
    "/mnt/raid0/RecursiveCompressor/hf_cache/JeanKaddour___minipile/default/"
    "0.0.0/18ad1b0c701eaa0de03d3cecfdd769cbc70ffbd0"
)
TRAIN_SHARD = "minipile-train-00000-of-00012.arrow"
VALID_SHARD = "minipile-validation.arrow"
TRAIN_DOCS = 4096
TRAIN_WINDOWS = 32768
TRAIN_WIDTH = 257
VALID_WIDTH = 2049
PAD = -100


def _documents(path: Path) -> Iterator[bytes]:
    with pa.memory_map(str(path), "r") as source:
        for batch in pa.ipc.open_stream(source):
            for text in batch.column("text"):
                yield text.as_py().encode("utf-8")


def load(path: Path = DEFAULT_PATH) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return CPU int64 rows, including one extra byte for shifted targets.

    Each training document contributes its first window before any document
    contributes its second, and so on. Validation contains one prefix per
    document. Replace negative input IDs before embedding and mask padded targets.
    """
    valid_hashes = set()
    prefixes = []
    valid_docs = valid_bytes = 0
    for doc in _documents(path / VALID_SHARD):
        valid_docs += 1
        valid_bytes += len(doc)
        valid_hashes.add(sha256(doc).digest())
        if len(doc) >= 2:
            prefixes.append(doc[:VALID_WIDTH])
    if not prefixes:
        raise ValueError("No validation documents with at least two bytes")
    valid = np.full((len(prefixes), VALID_WIDTH), PAD, dtype=np.int64)
    for row, prefix in zip(valid, prefixes):
        row[:len(prefix)] = np.frombuffer(prefix, dtype=np.uint8)
    used_valid_bytes = sum(map(len, prefixes))

    chunks = []
    train_docs = train_bytes = duplicates = 0
    for doc in islice(_documents(path / TRAIN_SHARD), TRAIN_DOCS):
        train_docs += 1
        train_bytes += len(doc)
        if sha256(doc).digest() in valid_hashes:
            duplicates += 1
            continue
        count = len(doc) // TRAIN_WIDTH
        if count:
            full = np.frombuffer(doc, dtype=np.uint8, count=count * TRAIN_WIDTH)
            chunks.append(full.reshape(count, TRAIN_WIDTH))
    if not chunks:
        raise ValueError("No complete training windows after removing validation documents")

    # Stable sorting preserves source order at each window index. The cap
    # applies after splitting, so the first long document cannot fill the pool.
    positions = np.concatenate([np.arange(len(rows)) for rows in chunks])
    selected = np.argsort(positions, kind="stable")[:TRAIN_WINDOWS]
    train = np.concatenate(chunks)[selected].astype(np.int64)
    metadata = {
        "source": "JeanKaddour/minipile",
        "cache_path": str(path),
        "encoding": "utf-8",
        "sha256_format": "int64 C-order tensor bytes including padding",
        "train": {
            "split": "train",
            "shard": TRAIN_SHARD,
            "documents_scanned": train_docs,
            "documents_used": min(len(chunks), len(train)),
            "validation_matches_removed": duplicates,
            "source_bytes": train_bytes,
            "available_windows": len(positions),
            "windows": len(train),
            "width": TRAIN_WIDTH,
            "stride": TRAIN_WIDTH,
            "sampling": "round-robin across documents in shard order",
            "bytes_used": train.size,
            "targets": len(train) * (TRAIN_WIDTH - 1),
            "sha256": sha256(train).hexdigest(),
        },
        "validation": {
            "split": "validation",
            "shard": VALID_SHARD,
            "documents_scanned": valid_docs,
            "documents_used": len(valid),
            "source_bytes": valid_bytes,
            "width": VALID_WIDTH,
            "padding": PAD,
            "full_prefixes": sum(len(p) == VALID_WIDTH for p in prefixes),
            "bytes_used": used_valid_bytes,
            "targets": used_valid_bytes - len(valid),
            "sha256": sha256(valid).hexdigest(),
        },
    }
    return torch.from_numpy(train), torch.from_numpy(valid), metadata
