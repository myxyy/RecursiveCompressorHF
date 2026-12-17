import json
from types import SimpleNamespace

import pytest
import torch

from exp.trace_logkv import pcfg_eval
from exp.trace_logkv import pcfg_gold
from models.trace_logkv import TraceConfig, TraceLogKV


class Cycle(torch.nn.Module):
    def __init__(self, symbols):
        super().__init__()
        self.symbols = symbols
        self.weight = torch.nn.Parameter(torch.zeros(64))

    def forward(self, ids):
        return SimpleNamespace(logits=self.weight.expand(*ids.shape, -1))

    def predict(self, ids, state):
        index = state or 0
        logits = torch.full((len(ids), 64), -100.)
        logits[:, self.symbols[index % len(self.symbols)]] = 100.
        return logits, index + 1


@pytest.mark.parametrize("symbols", [(1, 9, 5, 41), (63,)])
def test_free_pcfg_boundaries_and_recount(tmp_path, monkeypatch, symbols):
    monkeypatch.setattr(pcfg_eval, "BOUNDS", (0, 2048, 4096))
    result = pcfg_eval.evaluate_pcfg(Cycle(symbols), tmp_path)
    free = pcfg_eval.recount_pcfg(tmp_path, json.loads(json.dumps(result)))
    assert free["overall"]["model_tokens"] == 4 * 4096
    late = free["windows"]["2048-4096"]
    if len(symbols) == 4:
        assert late["valid_sentence_rate"] == late["model_legal_fraction"] == 1.
        assert late["sentence_count"] == late["valid_sentence_count"] == 2048
        assert late["immediate_repeated_sentences"] == 2048
        assert free["overall"]["immediate_repeated_sentences"] == 4092
    else:
        assert late["sentence_count"] == late["model_legal_tokens"] == 0
        assert late["valid_sentence_rate"] is None
        assert late["unfinished_sentence_lengths"] == [4096] * 4
    result["free"]["overall"]["sentence_count"] += 1
    with pytest.raises(AssertionError):
        pcfg_eval.recount_pcfg(tmp_path, result)


def test_gold_streams_have_legal_targets_and_preserve_state_across_windows():
    data = pcfg_gold.examples(67, replicas=2)
    x, y, legal = data
    assert legal.gather(-1, y.unsqueeze(-1)).all()
    assert torch.equal(x[:, 1:], y[:, :-1])
    model = TraceLogKV(TraceConfig(vocab_size=64, d_model=32, window=0)).double().eval()
    results = pcfg_gold.measure(model, data, bounds=(0, 17, 67), chunk=7)
    full = model(x).logits.float()
    for span, j in (("0-17", slice(0, 17)), ("17-67", slice(17, 67))):
        expected = torch.nn.functional.cross_entropy(full[:, j].transpose(1, 2), y[:, j])
        mass = (full[:, j].softmax(-1) * ~legal[:, j]).sum(-1).mean()
        assert results[span]["nll"] == pytest.approx(expected.item())
        assert results[span]["illegal_probability"] == pytest.approx(mass.item())
        assert results[span]["tokens"] == y[:, j].numel()
