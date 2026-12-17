"""The exact same copying examples can be trained with fewer state resets."""

import json
from hashlib import sha256
from itertools import islice

import pytest
import torch

from exp.sync_logkv.train import batches as original_batches

from . import reuse


@pytest.mark.parametrize(
    "seed,expected_hash,max_width,after32",
    [
        (0, "9187153f06346af6c8bbf25b53244622cf4bfee572901f68ec5bb764e7bda40a", 1664, 58976),
        (1, "04fcb23762f394757a8e2385afbb11c754c07e721f2edda1bbdb1779d1bb1c49", 1688, 62240),
    ],
)
def test_reuse_preserves_examples_and_changes_only_boundaries(
    tmp_path, monkeypatch, seed, expected_hash, max_width, after32
):
    original = islice(original_batches(seed, 32, paused=True), 200)
    joined = reuse.batches(seed)
    digest, history = sha256(), []
    tokens = count = 0
    for step, ((x, y), (xx, yy)) in enumerate(zip(original, joined, strict=True), 1):
        expected = x.shape if step <= 60 else (8, 4 * x.size(1))
        assert xx.shape == yy.shape == expected
        for before, after in ((x, xx), (y, yy)):
            assert torch.equal(before, after.reshape_as(before))
            digest.update(before.numpy().tobytes())
        # Even after joining rows, each digit is supervised, once and in order,
        # on a later marker. Zeros include the pauses between some answers.
        written = (xx >= 1) & (xx <= 8)
        requested = yy > 0
        assert (xx[requested] == 9).all()
        assert torch.equal(written.sum(1), requested.sum(1))
        assert torch.equal(xx[written], yy[requested])
        assert (requested.cumsum(1) <= written.cumsum(1)).all()
        tokens += x.numel()
        count += int((y > 0).sum())
        if step == 1 or step % 20 == 0:
            history.append(
                {"step": step, "count": count, "tokens": tokens, "data_sha256": digest.hexdigest()}
            )
            count = 0
    assert digest.hexdigest() == expected_hash

    monkeypatch.setattr(reuse.stacked, "ROOT", tmp_path)
    folder = tmp_path / f"selective-d4-{seed}" / "sync"
    folder.mkdir(parents=True)
    ref = folder / "train.jsonl"
    ref.write_text("".join(json.dumps(row) + "\n" for row in history))
    record = reuse.audit(seed)
    assert record["sync"]["log"] == record["reuse"]["log"] == history
    assert record["sync"]["shapes_sha256"] != record["reuse"]["shapes_sha256"]
    assert record["reuse"]["max_length"] == max_width
    assert record["reuse"]["beyond"]["32"]["digits"] == after32
    assert record["reuse"]["beyond"]["128"]["digits"] == record["sync"]["beyond"]["32"]["digits"]
    assert json.loads(json.dumps(record)) == record


def test_replay_detects_a_corrupted_prefix(tmp_path, monkeypatch):
    reference = reuse._summarize(original_batches(0, 32, paused=True), joined=False)
    reference["log"][1]["data_sha256"] = "wrong"
    monkeypatch.setattr(reuse.stacked, "path", lambda *args: tmp_path / "weights.pt")
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reference["log"]))
    with pytest.raises(ValueError, match="update 20"):
        reuse.audit(0)
