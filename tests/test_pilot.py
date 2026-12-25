import json

import numpy as np
import pytest

from data import pilot_stats
from tools import config

ROWS, RUNS = pilot_stats.read("pilot_v1")


def test_pilot_data_has_no_problems():
    assert len(ROWS) == config.contract()["splits"]["pilot_v1"]["count"]
    assert pilot_stats.data_problems(ROWS, RUNS) == []


def test_problems_are_caught():
    broken = {k: RUNS[0][k].copy() for k in RUNS[0].files}
    broken["force_true_n"][3] = np.nan
    broken["tear_step"] = np.array(7)
    found = " ".join(pilot_stats.data_problems(ROWS[:1], [broken]))
    assert "missing values" in found and "tear step" in found
    assert "same result" in " ".join(pilot_stats.data_problems([ROWS[0], ROWS[0]], [RUNS[0], RUNS[0]]))


def test_known_wilson_interval():
    assert pilot_stats.interval(33, 100) == pytest.approx([0.2456, 0.4269], abs=1e-3)


def test_saved_statistics_match_the_data():
    saved = json.loads((pilot_stats.OUT / "pilot_stats.json").read_text())
    assert saved["data_problems"] == [] and config.meets("tear_share", saved["tear_share"])
    assert {k: saved[k] for k in ("runs", "torn", "by_law")} == {
        k: pilot_stats.statistics(ROWS)[k] for k in ("runs", "torn", "by_law")}
