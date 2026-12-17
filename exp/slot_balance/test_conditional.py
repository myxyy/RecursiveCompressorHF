import torch

from .conditional import strata


def test_accuracy_strata_use_the_requested_key_and_restrict_late():
    slots = torch.tensor([[0, 2, 0], [0, 2, 0], [1, 1, 1], [1, 2, 0]])
    result = strata(slots, torch.tensor([0, 1, 2, 0]),
                    torch.tensor([True, False, False, True]), torch.tensor([False, True, True, True]))
    assert result["overall"]["shared"] == {"n": 2, "correct": 1}
    assert result["late"]["shared"] == {"n": 1, "correct": 0}
    assert result["overall"]["unique"] == result["late"]["unique"] == {"n": 2, "correct": 1}
