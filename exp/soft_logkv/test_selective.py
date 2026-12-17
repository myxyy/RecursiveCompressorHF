"""CPU checks of the Selective Copying address and accuracy measurements."""
import json

import pytest
import torch

from . import selective as s


def test_value_paths_match_explicit_updates():
    # Write one basis vector per digit and zero on blanks and markers.
    b, t, slots = 2, 18, 4
    y = torch.tensor([[1, 3, 4, 4, 4, 1, 6, 8, 3, 7], [2] * s.M])
    p = torch.tensor([[1, 3, 6, 9, 11, 13, 16, 18, 19, 26], list(range(s.M))])
    x = s.inputs(t, y, p)
    length = x.shape[1]
    gen = torch.Generator().manual_seed(12)
    u = torch.rand(b, length, slots, generator=gen).softmax(-1) * .1
    u[:, 5] = 0
    u[0, 12] = torch.tensor([0., 1., 0., 0.])  # full overwrite
    r = torch.rand(b, length, slots, generator=gen).softmax(-1)
    logs = list(zip(u.split(7, 1), r.split(7, 1)))
    samples = s.trace_summary(x, p, logs)
    info = s.address_metrics(samples, y, length)
    state = torch.zeros(b, slots, s.M, dtype=torch.double)
    reads = []
    for i in range(length):
        if i >= length - s.M:
            reads.append((r[:, i, :, None] * state).sum(1))
        alpha = u[:, i, :, None].double()
        state = (1 - alpha) * state + alpha * (p == i)[:, None, :]
    expected = torch.stack(reads, 1).mean(0)
    torch.testing.assert_close(torch.tensor(info["matrix"], dtype=torch.double), expected)
    assert info["diag_fraction"] == pytest.approx((expected.trace() / expected.sum()).item())
    assert info["mean_write_slots"] == pytest.approx(float((u != 0).sum()) / (length * b))
    assert info["gate_zero"] == pytest.approx(u[x == 0].sum(-1).mean().item())


def test_replay_and_corruption(tmp_path):
    data = s.archived()
    y, p = data[s.PROBE]
    length = s.task.seq_len_for(s.PROBE)
    slots = 2
    observations = dict(
        writes=torch.full((s.N, s.M, slots), .1), first_survival=torch.ones(s.N, s.M, slots),
        marker_writes=torch.full((s.N, s.task.MARKER_LEN, slots), .1),
        reads=torch.full((s.N, s.M, slots), .5),
        nonzero=torch.full((s.N,), length * slots), blank_gate=torch.zeros(s.N))
    rows = [dict(T=t, positions=p, targets=y, logits=torch.nn.functional.one_hot(y, 10).float())
            for t, (y, p) in data.items()]
    raw = dict(rows=rows, observations=observations, archive_sha256=s.sha(s.ARCHIVE))
    out = tmp_path / "selective"
    out.mkdir()
    torch.save(raw, out / "predictions.pt")
    torch.save(dict(meta={}), tmp_path / "final.pt")
    record = dict(checkpoint_sha256=s.sha(tmp_path / "final.pt"), train={},
                  raw_sha256=s.sha(out / "predictions.pt"), result=s.recount(raw))
    (out / "summary.json").write_text(json.dumps(record))
    result = s.audit(tmp_path)
    assert all(row["exact"] == s.N and row["digits"] == s.N * s.M for row in result["rows"])
    assert result["address"]["same_pairs"] == 1447
    record["result"]["rows"][0]["digits"] = 0
    (out / "summary.json").write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        s.audit(tmp_path)
