"""CPU controls for gate accounting, scan roundoff, and long-gap read alignment."""

import pytest
import torch

from models.overwrite_assoc import MODES, OverwriteAssoc
from models.phase_logkv import configuration

from .stability import Monitor, observe, probe, synthetic


def test_monitor_tracks_slot_local_writes_across_chunk_edges():
    m = Monitor()
    for a, b, result in (
        ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
        ([1.0, 1.0, 0.5], [0.0, 2.0**-26, 0.0], [0.0, 2.0**-26, 0.5]),
    ):
        m(
            torch.tensor(a).reshape(1, 1, 1, 3),
            torch.tensor(b).reshape(1, 1, 1, 3),
            torch.ones(1, 1, 1, 1),
            torch.tensor(result).reshape(1, 1, 1, 3, 1),
        )
    row = m.summary()
    assert row["idle"] == 3 and row["updates"] == 6 and row["erase_only"] == 1
    assert row["untouched"] == 1 and row["slots"] == 3
    assert row["max_sum_excess"] == row["max_accumulated_unit_keep_write"] == 2.0**-26
    assert row["unit_keep_positive_write"] == 1
    assert row["max_abs_slot"] == 1 and row["max_final_abs"] == 0.5
    assert row["max_scan_residual"] == row["max_envelope_excess"] == 0


def test_monitor_catches_idle_corruption_without_envelope_masking_by_other_coordinates():
    m = Monitor(torch.tensor([0.0, 9.0]).reshape(1, 1, 1, 1, 2))
    m(
        torch.ones(1, 1, 1, 1),
        torch.zeros(1, 1, 1, 1),
        torch.zeros(1, 1, 1, 2),
        torch.tensor([0.1, 9.0]).reshape(1, 1, 1, 1, 2),
    )
    row = m.summary()
    for key in ("max_envelope_excess", "max_scan_residual", "max_idle_residual", "max_untouched_drift"):
        assert row[key] == pytest.approx(0.1)
    m(
        torch.ones(1, 1, 1, 1),
        torch.zeros(1, 1, 1, 1),
        torch.ones(1, 1, 1, 2),
        torch.full((1, 1, 1, 1, 2), torch.inf),
    )
    with pytest.raises(FloatingPointError):
        m.summary()


def test_synthetic_exact_fixed_point_can_drift_when_fp32_keep_rounds_to_one():
    row = synthetic(steps=4096, chunk=257)
    i = row["write"].index(2.0**-25)
    assert row["torch.float32"]["keep"][i] == 1
    assert row["torch.float32"]["final"][i] > 1.0001
    assert row["guarded_fp32"]["final"][i] == 1
    assert row["torch.float64"]["final"][i] == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_stream_monitor_has_no_side_effects(mode):
    torch.manual_seed(433)
    model = OverwriteAssoc(configuration("margin", 10), depth=2, mode=mode, sync=True).eval()
    x = torch.randint(10, (2, 27))
    _, initial = model.step(x[:, :4])
    row, seen = observe(model, x[:, 4:], initial, chunk=7)
    expected = initial
    for part in x[:, 4:].split(7, 1):
        _, expected = model.step(part, expected)
    torch.testing.assert_close(seen, expected, rtol=0, atol=0)
    assert all(b.memory.monitor is None for b in model.blocks)
    assert row["finite"] and row["max_envelope_excess"] < 1e-6
    assert row["max_scan_residual"] < 1e-6 and row["max_sum_excess"] < 1e-6
    assert row["updates"] == 2 * 23 * 2 * 4 * 32
    assert row["cache_bytes"] == 2 * 2 * 4288


@torch.inference_mode()
def test_delayed_prediction_matches_complete_sequence():
    torch.manual_seed(217)
    model = (
        OverwriteAssoc(configuration("margin", 10), depth=1, mode="sparse", sync=True).double().eval()
    )
    row = probe(model, gap=33, dense=19, chunk=8)
    assert row["blank"]["tokens"] == 33 and row["constant"]["tokens"] == row["dense"]["tokens"] == 19
    for delay, key in ((0, "immediate"), (33, "delayed")):
        x = torch.tensor([row["target"] + [0] * delay + [9] * 11])
        result = model(x).logits.argmax(-1)[0, -10:].tolist()
        assert row[key]["answer"] == result
        assert row[key]["correct"] == sum(a == b for a, b in zip(row["target"], result, strict=True))
