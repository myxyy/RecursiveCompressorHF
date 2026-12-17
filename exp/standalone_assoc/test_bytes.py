"""Exercise the MiniPile loader with small in-memory Arrow streams."""

from hashlib import sha256
import json
from pathlib import Path

import pyarrow as pa
import pytest
import torch

from exp.standalone_assoc import bytes_data as data


def _arrow(texts):
    batch = pa.record_batch({"text": texts})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue()


def test_round_robin_and_masked_prefixes(monkeypatch):
    duplicate = "x" * 2049 + "a"
    other = "x" * 2049 + "b"  # Same validation prefix, different whole document.
    files = {
        data.TRAIN_SHARD: _arrow([
            duplicate, "a" * 257 + "b" * 257 + "c" * 256, "d", other, "e" * 257,
        ]),
        data.VALID_SHARD: _arrow(["", "z", "あ", duplicate]),
    }
    monkeypatch.setattr(pa, "memory_map", lambda path, mode: pa.BufferReader(files[Path(path).name]))
    monkeypatch.setattr(data, "TRAIN_DOCS", 4)
    monkeypatch.setattr(data, "TRAIN_WINDOWS", 3)
    train, valid, metadata = data.load()
    assert train.dtype == valid.dtype == torch.long
    assert train.device.type == valid.device.type == "cpu"
    assert train.shape == (3, 257)
    assert torch.equal(train, torch.tensor([[ord(c)] * 257 for c in "axb"]))
    assert valid.shape == (2, 2049)
    assert valid[0, :3].tolist() == list("あ".encode("utf-8"))
    assert (valid[0, 3:] == -100).all()
    assert (valid[1] == ord("x")).all()
    assert metadata["train"]["documents_scanned"] == 4
    assert metadata["train"]["documents_used"] == 2
    assert metadata["train"]["validation_matches_removed"] == 1
    assert metadata["train"]["available_windows"] == 9
    assert metadata["train"]["targets"] == 3 * 256
    assert metadata["validation"]["targets"] == 2050
    assert metadata["validation"]["full_prefixes"] == 1
    assert metadata["train"]["sha256"] == sha256(train.numpy().tobytes()).hexdigest()
    assert metadata["validation"]["sha256"] == sha256(valid.numpy().tobytes()).hexdigest()
    assert duplicate not in json.dumps(metadata)
    assert data.load()[2] == metadata


@pytest.mark.parametrize(
    "train,valid,reason",
    [
        ([b"a" * 257], [b"a"], "No validation documents"),
        ([b"a" * 257], [b"a" * 257], "No complete training windows"),
        ([b"a" * 256, b"b"], [b"ab"], "No complete training windows"),
    ],
)
def test_no_usable_rows(monkeypatch, train, valid, reason):
    files = {data.TRAIN_SHARD: train, data.VALID_SHARD: valid}
    monkeypatch.setattr(data, "_documents", lambda path: iter(files[path.name]))
    with pytest.raises(ValueError, match=reason):
        data.load()
