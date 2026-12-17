"""CPU checks for per-GET collisions and splitting held-slot overwrite sources."""
import json

import torch

from exp.streaming.tasks import KEYS, SET, GET, USER, ASSISTANT, EOT, VALUES
from .diagnose import collisions, free_metrics, held_metrics, initial_writes, split_survival


def test_collision_rates_compare_all_keys_and_distinguish_query():
    # GET 1 asks about an unshared key even though two others collide.
    slots = torch.tensor([[0, 0, 2], [0, 1, 2], [2, 2, 2]])
    stats = collisions(slots, torch.tensor([2, 0, 1]))
    assert stats["mean_distinct"] == stats["median_distinct"] == 2
    assert stats["per_key_collisions"] == [2, 2, 1]
    assert stats["collision_rate"] == 2/3
    assert stats["pair_collision_rate"] == 4/9
    assert stats["key_collision_rate"] == 5/9
    assert stats["queried_collision_rate"] == 1/3


def test_free_counts_latest_and_ignores_padding():
    writes = torch.zeros(1, 10, 3)
    writes[:, 1, 0] = .5
    writes[:, 2, 1] = .25
    writes[:, 3, 2] = .75
    writes[:, 5, :2] = .25  # tie, assigned to 0
    writes[:, 0, 2] = .125
    writes[:, 6, 1] = .5
    writes[:, 8:] = .25  # padding
    reads = torch.zeros_like(writes)
    reads[:, 4, 1] = reads[:, 7, 1] = 1
    events = [[(0, True, 1), (1, True, 2), (2, True, 3), (1, False, 4),
               (1, True, 5), (1, False, 7)]]
    mid, leakage = free_metrics(writes, reads, [range(8)], events, keys=(8, 9, 10))
    assert mid["mean_distinct"] == 2.5 and mid["collisions"] == 1
    assert mid["sets"] == 4 and mid["mean_active_slots"] == 1.25
    assert mid["ties"] == 1 and mid["zero_writes"] == 0
    assert mid["same"] == 1 and mid["read_match_rate"] == .5
    assert leakage["value"] == dict(tokens=4, total=2., nonzero=4, mean=.5)
    assert leakage["non_value"] == dict(tokens=4, total=.625, nonzero=2, mean=.625/4)


def test_separate_decay_factors():
    other = torch.tensor([0., .25, .5, .5, 0.])
    value = torch.tensor([True, False, False, True, True])
    s = split_survival(other, value)
    assert s["value_writes"] == 1 and s["non_value_writes"] == 2
    assert s["value_survival"] == .5 and s["non_value_survival"] == .375
    assert s["value_survival"]*s["non_value_survival"] == float((1-other).prod())
    assert split_survival(other, ~torch.ones_like(value))["value_survival"] == 1


def test_held_slot_alignment_and_leakage(tmp_path, monkeypatch):
    # Run prior GPU-targeted readers on CPU by redirecting only tensor creation.
    tensor = torch.tensor
    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)

    class Toy:
        config = type("Config", (), {"slots": 16})

        def step(self, ids, state=None, diag=None):
            assert ids.device.type == "cpu"
            writes = torch.zeros(*ids.shape, 16)
            reads = torch.zeros_like(writes)
            # Every SET payload writes its own slot with strength .5. A
            # later SET and an ordinary non-payload token also write slot 0.
            if state is None:
                for i in range(16):
                    writes[:, 4+8*i, i] = .5
                writes[:, 4+8*15, 0] = .25
                writes[:, 5, 0] = .125
            else:
                for i in range(8):
                    reads[:, 3+7*i, 7-i] = 1.
            diag.append((writes, reads))
            return None, True

    path = tmp_path/"stress.jsonl"
    with path.open("w") as f:
        for r in range(16):
            p = 1
            for i in range(16+8):
                is_set = i < 16
                k = KEYS[i if is_set else 23-i]  # reverse the probe order
                prompt = ([USER, SET, k, VALUES[0], EOT, ASSISTANT] if is_set else
                          [USER, GET, k, EOT, ASSISTANT])
                row = dict(replica=r, key=k, prompt=prompt, start=p, fed=[VALUES[0], EOT],
                           operation="set" if is_set else "get", externally_inserted_eot=False,
                           correct=True, turn=i if is_set else i+5500)
                if i == 15:
                    row["fed"] += [EOT]*(4097-129)
                print(json.dumps(row), file=f)
                p += len(prompt)+len(row["fed"])
    model = Toy()
    initial = initial_writes(model, path)
    obs = held_metrics(model, path, initial)
    assert len(obs) == 128
    assert all(item["same"] for item in obs)
    assert obs[-1]["replica"] == 15 and obs[-1]["key"] == KEYS[0]
    assert obs[-1]["slot"] == 0 and obs[-1]["value_survival"] == .75
    assert obs[-1]["non_value_survival"] == .875 and obs[-1]["later_writes"] == 2
    assert obs[-2]["slot"] == 1 and obs[-2]["survival"] == 1.
