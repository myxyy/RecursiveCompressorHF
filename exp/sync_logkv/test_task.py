"""CPU checks for continuous copying and per-request scoring."""
import pytest
import torch

from exp.sync_logkv.task import make_series, score_series
from exp.variable_memory.task import make_batch


def test_previous_two_request_diagnostic():
    seed = 2026121609
    x, y = make_series([10, 10], [128, 128], 256, torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed)
    for i in range(2):
        old_x, old_y = make_batch("selective-copying", 10, 128, 0, 256, g)
        part = slice(i * 148, (i + 1) * 148)
        assert torch.equal(x[:, part], old_x)
        assert torch.equal(y[:, part], old_y)
    assert y[0, -10:].tolist() == [3, 6, 5, 2, 2, 3, 6, 6, 2, 5]


@pytest.mark.parametrize("task", ["copying", "selective-copying"])
def test_mixed_requests(task):
    lengths, horizons = [4, 1, 11, 8], [7, 1, 15, 1]
    x, y = make_series(lengths, horizons, 16, torch.Generator().manual_seed(42), task)
    assert x.dtype == y.dtype == torch.long
    assert x.device.type == y.device.type == "cpu"
    start = 0
    for m, t in zip(lengths, horizons, strict=True):
        end = start + t + 2 * m
        data = x[:, start:end - m - 1]
        assert ((data >= 0) & (data <= 8)).all()
        assert ((data != 0).sum(1) == m).all()
        assert torch.equal(data[data != 0].view(16, m), y[:, end - m:end])
        assert (x[:, end - m - 1:end] == 9).all()
        assert (y[:, start:end - m] == 0).all()
        start = end
    assert x.shape == y.shape == (16, start)
    score = score_series(y, y, lengths, horizons)
    assert score["exact"].all()
    assert torch.equal(score["correct"], torch.tensor(lengths).expand(16, -1))


def test_shift_and_exact_are_local_to_each_request():
    lengths, horizons = [3, 1, 2], [1, 1, 1]
    y = torch.zeros(2, 15, dtype=torch.long)
    y[:, 4:7], y[:, 9], y[:, 13:] = torch.tensor([1, 2, 3]), 4, torch.tensor([5, 6])
    pred = y.clone()
    pred[y == 0] = 9  # Includes the first marker, ignored by scoring.
    pred[1, 4:7] = torch.tensor([2, 3, 4])
    pred[1, 9] = 5
    pred[1, 14] = 8
    result = score_series(pred, y, lengths, horizons)
    assert result["exact"].dtype == torch.bool
    assert result["correct"].dtype == result["shift"].dtype == torch.long
    assert result["exact"].tolist() == [[True, True, True], [False, False, False]]
    assert result["correct"].tolist() == [[3, 1, 2], [0, 0, 1]]
    assert result["shift"].tolist() == [[0, 0, 0], [2, 0, 0]]


@pytest.mark.parametrize("lengths,horizons", [
    ([], []), ([2, 3], [4]), ([2], [0]), ([-1], [4]), ([1.5], [2]),
])
def test_invalid_schedule(lengths, horizons):
    with pytest.raises(ValueError):
        make_series(lengths, horizons, 1, torch.Generator())
    with pytest.raises(ValueError):
        score_series(torch.zeros(1, 4), torch.zeros(1, 4), lengths, horizons)


def test_invalid_batch():
    with pytest.raises(ValueError):
        make_series([1], [1], 0, torch.Generator())
    with pytest.raises(ValueError):
        make_series([1], [1], 1, None)
    with pytest.raises(ValueError):
        make_series([1], [1], 1, torch.Generator(), "unknown")
    for shape in [(1, 4), (0, 3), (1, 3, 1)]:
        with pytest.raises(ValueError):
            score_series(torch.zeros(shape), torch.zeros(shape), [1], [1])
    with pytest.raises(ValueError):
        score_series(torch.zeros(1, 3), torch.zeros(2, 3), [1], [1])
