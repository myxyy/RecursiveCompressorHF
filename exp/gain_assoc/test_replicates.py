"""Paired byte stream, checkpoint restart and independent intervention replay."""

from hashlib import sha256

import pytest
import torch

from . import replicates as rep


def test_stream_log_matches_bytes_and_target_hashes(monkeypatch):
    pool = torch.arange(32 * 257).reshape(32, 257) % 256
    monkeypatch.setattr(rep, "BYTE_STEPS", 2)

    def ordered(pool, seed):
        for block in pool.split(16):
            yield block[:, :-1], block[:, 1:]

    monkeypatch.setattr(rep, "byte_batches", ordered)
    data, labels = sha256(), sha256()
    for step, x, y, record in rep._stream(pool, 3):
        assert torch.equal(x[:, 1:], y[:, :-1])
        data.update(x.contiguous().numpy())
        data.update(y.contiguous().numpy())
        labels.update(y.contiguous().numpy())
        assert record["data_sha256"] == data.hexdigest()
        assert record["labels_sha256"] == labels.hexdigest()
        assert record["tokens"] == 4096 * step


def _tiny(pool, seed):
    rng = torch.Generator().manual_seed(seed)
    for step in (1, 100):
        block = torch.randint(256, (2, 11), generator=rng)
        yield (
            step,
            block[:, :-1],
            block[:, 1:],
            {
                "step": step,
                "tokens": step * 20,
                "count": 20,
                "data_sha256": sha256(block.numpy()).hexdigest(),
                "labels_sha256": sha256(block[:, 1:].contiguous().numpy()).hexdigest(),
                "split_steps": 0,
            },
        )


@pytest.mark.parametrize("mode", ["both", "hybrid"])
def test_optimizer_restart_is_identical(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(rep, "_stream", _tiny)
    monkeypatch.setattr(rep, "BYTE_STEPS", 100)
    full = tmp_path / "full"
    full.mkdir()
    rep._fit(full, mode, 3, None, {}, device="cpu")
    short = tmp_path / "short"
    short.mkdir()

    def interrupt(pool, seed):
        yield next(_tiny(pool, seed))
        raise InterruptedError()

    monkeypatch.setattr(rep, "_stream", interrupt)
    with pytest.raises(InterruptedError):
        rep._fit(short, mode, 3, None, {}, device="cpu")
    assert (short / "progress.pt").exists() and not (short / "final.pt").exists()
    monkeypatch.setattr(rep, "_stream", _tiny)
    rep._fit(short, mode, 3, None, {}, device="cpu")
    assert not (short / "progress.pt").exists()
    a, ref, log = rep.checkpoint(full)
    b, got, actual = rep.checkpoint(short)
    assert a == b
    assert all(torch.equal(v, got[k]) for k, v in ref.items())
    for expected, resumed in zip(log, actual, strict=True):
        assert all(expected[k] == resumed[k] for k in expected if k != "seconds")


def _fake_completed(folder, mode, seed, pool, info):
    model, meta = rep._make(mode, seed, info)
    if mode == "both":
        with torch.no_grad():
            model.blocks[0].memory.strength_gain[:, 0] = torch.arange(4) / 4
    rows = [
        dict(
            record,
            gains=rep.factory.gains(model) if mode in rep.factory.MODES else None,
            loss=0.3,
            ce=0.4,
            grad=0.2,
            correct=3,
            peak=100,
        )
        for *_, record in rep._stream(pool, seed)
    ]
    rep.store(folder / "config.json", meta)
    (folder / "train.jsonl").write_text("".join(rep.json.dumps(r) + "\n" for r in rows))
    rep._save(folder / "final.pt", {"meta": meta, "model": model.state_dict(), "last": rows[-1]})


def test_cached_scores_and_interventions(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "_stream", _tiny)
    monkeypatch.setattr(rep, "BYTE_STEPS", 100)
    monkeypatch.setattr(rep, "_fit", _fake_completed)
    monkeypatch.setattr(rep.bytes_data, "load", lambda: (None, None, {"dataset": "test"}))
    monkeypatch.setattr(rep, "verify_bytes", lambda row, info: None)
    monkeypatch.setattr(
        rep.bytes_eval, "evaluate", lambda *args: {"carry": {"0-2048": {"bpb": 1.0}}}
    )
    rows = rep._collect(tmp_path, 2, compute=True)
    assert len(rows) == 7 and len({r["shared_init"] for r in rows.values()}) == 1
    assert len({r["data_sha256"] for r in rows.values()}) == 1
    assert rows["control"]["gains"] is None and "interventions" not in rows["control"]
    for mode in ("strength", "focus", "shared"):
        assert list(rows[mode]["interventions"]) == ["fixed"]
    edits = rows["both"]["interventions"]
    assert edits["fixed"]["after"]["strength"][0] == [1.0] * 4
    assert edits["mean"]["after"]["strength"][0] == [0.375] * 4
    assert edits["roll"]["after"]["strength"][0] == [0.75, 0.0, 0.25, 0.5]
    assert all(v["before"] == rows["both"]["gains"] for v in edits.values())
    monkeypatch.setattr(rep.bytes_eval, "evaluate", lambda *args: pytest.fail("unexpected rerun"))
    assert rep._collect(tmp_path, 2, compute=True) == rows == rep.verify(tmp_path, 2)
    outdated = tmp_path / "replicates" / "bytes-both-2" / "phase" / "mean.json"
    rep.store(outdated, dict(edits["mean"], weights_sha256="stale"))
    with pytest.raises(AssertionError):
        rep.verify(tmp_path, 2)
