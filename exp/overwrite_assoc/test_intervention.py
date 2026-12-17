import pytest
import torch

from . import ablate, factory, run


def test_complete_jobs_have_unique_outputs(tmp_path):
    keys = list(run.tasks())
    assert len({run.output(tmp_path, *key) for key in keys}) == len(keys)
    # 60 fresh task/seed fits, old reference re-evaluations and 26 sync/reuse stages.
    assert sum(k[0] == "train" for k in keys) == 86
    assert sum(k[0] == "generate" for k in keys) == 28
    assert sum(k[0] == "stability" for k in keys) == 28


@pytest.mark.parametrize("mode", factory.PAIRED)
@torch.inference_mode()
def test_remove_additional_erasure_or_strength(mode):
    m = factory.make("selective", mode, 1)[0]
    ids = torch.randint(10, (4, 64))
    logits = m(ids).logits
    diag, changed = [], []
    m.step(ids, diag=diag)
    observed = ablate.usage(m, ids)["layers"]
    with ablate.disable(m):
        output, _ = m.step(ids, diag=changed)
        assert not any(sum(r["erase"]) for r in ablate.usage(m, ids)["layers"])
        if mode in ("erase", "sparse"):
            assert any(sum(r["erase"]) for r in observed)
            torch.testing.assert_close(diag[0], changed[0], rtol=0, atol=0)
        if mode == "control":
            assert torch.equal(logits, output)
        else:
            assert not torch.equal(logits, output)
    assert torch.equal(logits, m(ids).logits)
