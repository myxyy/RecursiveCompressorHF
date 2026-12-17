import torch

from .copy_eval import _answer_logits, _examples, CHUNK_LEN, TOKEN_BUDGET
from .train import COPY


def test_answer_crossing_chunk_boundary():
    class Positions:
        def step(self, x, offset):
            start = offset or 0
            end = start + x.size(1)
            return torch.arange(start, end)[None, :, None], end

    n = CHUNK_LEN + 4
    got = _answer_logits(Positions(), torch.ones(1, n), torch.device("cpu"))
    torch.testing.assert_close(got.flatten(), torch.arange(n-10, n).float())


def test_regrouping_preserves_rng_and_positions():
    task = COPY["selective-copying"]
    g1, g2 = (torch.Generator().manual_seed(12345) for _ in range(2))
    for horizon in (3, 4096, 6150):
        inputs, targets, positions = zip(*_examples(task, horizon, g1, False))
        batch = min(256, TOKEN_BUDGET // task.seq_len_for(horizon))
        expected = [task.make_batch(horizon, min(256-i, batch), generator=g2)
                    for i in range(0, 256, batch)]
        assert torch.equal(torch.cat(inputs), torch.cat([x for x, _ in expected]))
        assert torch.equal(torch.cat(inputs).gather(1, torch.cat(positions)), torch.cat(targets))
        assert torch.equal(g1.get_state(), g2.get_state())
