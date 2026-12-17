"""CPU tests for the two archived tasks, chunk boundaries and saved diagnostics."""
import json

import pytest
import torch

from exp.copying.evaluate import build_t_grid
from exp.soft_logkv import selective
from . import copy_eval as e


@pytest.mark.parametrize("task", ["copying", "selective"])
def test_archives(task):
    sets = e.archived(task, full=True)
    assert list(sets) == build_t_grid(17)
    if task == "selective":
        for t, (y, p) in selective.archived().items():
            assert torch.equal(sets[t][0], y) and torch.equal(sets[t][1], p)
    else:
        assert all(torch.equal(p, torch.arange(e.M).expand_as(p)) for _, p in sets.values())
    y, p = sets[e.PROBE]
    x = e.inputs(e.PROBE, y[:3], p[:3])
    assert torch.equal(x.gather(1, p[:3]), y[:3])
    assert (x[:, -11:] == 9).all() and (x[:, :-11] != 0).sum() == 3 * e.M


class PositionalSlots:
    """Write and read each digit in its own slot, optionally skipping position zero."""
    def __init__(self, skip):
        self.skip = skip

    def step(self, x, state, diag):
        start = state or 0
        pos = torch.arange(x.size(1)) + start
        slot = torch.nn.functional.one_hot(pos % e.M, 32).float()
        read = slot.expand(len(x), -1, -1)
        write = read * ((pos >= self.skip) & (pos < e.M))[None, :, None]
        if diag is not None:
            diag.append((write, read))
        return read[:, :, :e.M], start + x.size(1)


@pytest.mark.parametrize("skip", [0, 1])
def test_answers_and_probe_cross_chunks(monkeypatch, skip):
    monkeypatch.setattr(e, "CHUNK", 7)
    monkeypatch.setattr(e, "PROBE", 10)
    y, p = e.archived("copying")[1]
    x = e.inputs(e.PROBE, y[:2], p[:2])
    assert x.size(1) == 30  # answers at positions 20 through 29
    model = PositionalSlots(skip)
    logits, observations = e.stream(model, x, p[:2], True, "cpu")
    torch.testing.assert_close(logits, torch.eye(e.M).expand(2, -1, -1))
    plain, no_diag = e.stream(model, x, p[:2], False, "cpu")
    assert no_diag is None and torch.equal(logits, plain)
    result = e.diagnostics(observations, y[:2])
    assert result["mean_distinct_writes"] == 10 - skip and result["mean_distinct_reads"] == 10
    assert result["zero_digit_writes"] == 2 * skip
    assert result["gate_zero"] == 0 and result["gate_digits"] == (10 - skip) / 10
    assert result["gate_digits_bypos"] == [1 - skip] + [1] * 9
    assert result["diag_mass"] == (10 - skip) / 10 and result["diag_fraction"] == 1


@pytest.mark.parametrize("task,full", [("copying", True), ("selective", False)])
def test_audit(tmp_path, task, full):
    data = e.archived(task, full)
    rows = []
    for t, (y, p) in data.items():
        z = torch.nn.functional.one_hot(y, 10).float()
        z[0, 2, 0] = 2  # exactly one wrong digit per horizon
        rows.append(dict(T=t, targets=y, positions=p, logits=z))
    marker = torch.zeros(e.N, 11, 32)
    observations = dict(writes=marker[:, :e.M], reads=torch.full((e.N, e.M, 32), 1/32),
                        first_survival=torch.ones(e.N, e.M, 32), marker_writes=marker,
                        nonzero=torch.zeros(e.N, dtype=torch.long), blank_gate=torch.zeros(e.N))
    raw = dict(task=task, full=full, archive_sha256=e.sha(e.ARCHIVES[task]),
               rows=rows, observations=observations)
    meta = dict(task=task, variant="mild")
    folder = e.destination(tmp_path, full)
    folder.mkdir()
    torch.save(dict(meta=meta), tmp_path / "final.pt")
    torch.save(raw, folder / "predictions.pt")
    record = dict(train=meta, checkpoint_sha256=e.sha(tmp_path / "final.pt"),
                  raw_sha256=e.sha(folder / "predictions.pt"), result=e.recount(raw, task, full))
    (folder / "summary.json").write_text(json.dumps(record))
    result = e.audit(tmp_path, full)
    assert len(result["rows"]) == (41 if full else 6)
    assert all((r["digits"], r["exact"], r["bypos"][2]) == (2559, 255, 255)
               for r in result["rows"])
    assert result["address"]["mean_distinct_writes"] == 0
    assert result["address"]["diag_fraction"] is None
    record["result"]["rows"][0]["exact"] = 256
    (folder / "summary.json").write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        e.audit(tmp_path, full)
    rows[-1]["positions"][0, 0] += 1
    with pytest.raises(AssertionError):
        e.recount(raw, task, full)
