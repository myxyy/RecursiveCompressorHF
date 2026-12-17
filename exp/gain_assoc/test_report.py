"""Paired seed comparisons and the sign of each reported change."""

import numpy as np
import pytest

from . import report


def test_paired_intervals_are_seed_level():
    x = np.arange(8) * 1000.0
    delta = np.array([1, 1, -1, -1, -1, -1, -1, -1])
    row = report.paired(x + delta, x)
    assert row["seed_deltas"] == delta.tolist()
    assert (row["mean"], row["median"], row["additional_mean"]) == (-0.5, -1.0, -1.0)
    assert row["better"] == 6
    assert row == report.paired(delta, np.zeros(8))
    assert report.paired(x, x)["paired_seed_interval_95"] == [0.0, 0.0]
    with pytest.raises(AssertionError):
        report.paired(x[:7], x)


def test_intervention_pairs_do_not_pool_unmatched_seeds():
    doc = {"runs": {"phase": {}}, "training": {}}
    for mode in report.factory.MODES:
        rows = []
        fits = []
        doc["runs"]["phase"][mode] = rows
        doc["training"][mode] = fits
        for seed in range(8):
            row = {"seed": seed, "bytes": {k: {"0-2048": {"bpb": seed}} for k in ("carry", "reset")}}
            change = {}
            if seed < 2 or mode == "both":
                change = {key: row.copy() for key in report.intervene.settings(mode)}
            row["interventions"] = change
            rows.append(row)
            fits.append({"phase": {"gains": {k: [[1.0] * 4] * 4 for k in ("strength", "focus")}}})
    report.summarize("bytes", doc)
    for mode, changes in doc["interventions"].items():
        n = 8 if mode == "both" else 2
        for change in changes.values():
            assert change["seeds"] == list(range(n))
            assert change["before"] == change["after"]
            assert change["before"]["carry"]["0-2048"] == (n - 1) / 2
