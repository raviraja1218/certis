import json

import numpy as np
import pytest

from certify import calibrate, coverage, ood
from tools import config

SAVED = json.loads(ood.FILE.read_text())


@pytest.fixture(scope="module")
def tables():
    with np.load(ood.RUNS) as data:
        return {n: {k.split("__")[1]: data[k] for k in data.files if k.startswith(n + "__")} for n in ood.SETS}


def test_results_follow_from_the_saved_runs(tables):
    for name, table in tables.items():
        assert len(table["missed"]) == 100
        assert ood.judge(table, calibrate.Margin(), SAVED["stop_limit"]) == SAVED["sets"][name]


def test_frozen_margin_is_the_one_of_the_test_runs():
    test = json.loads(coverage.FILE.read_text())
    assert SAVED["sets"]["test"]["frozen"] == test["coverage"] and SAVED["sets"]["test"]["plain"] == test["coverage_plain_margin"]


def test_verdicts_use_the_contract():
    for name in ood.SETS:
        assert SAVED["target_met"][name] == config.meets("ood_coverage", SAVED["sets"][name]["online"]["share"])


def test_online_margin_is_never_smaller(tables):
    margin = calibrate.Margin()
    for name, table in tables.items():
        assert (ood.online(table, margin) >= margin(table)).all()
        r = SAVED["sets"][name]
        assert r["frozen"]["runs"] <= r["online"]["runs"] <= r["online_and_stop"]["runs"]


def test_memory_looks_back_eight_steps_and_never_ahead():
    mismatch = np.zeros((1, 20))
    mismatch[0, 5] = 3.0
    assert ood.recent_worst(mismatch)[0].tolist() == [0.0] * 5 + [3.0] * 8 + [0.0] * 7


def test_stop_limit_comes_from_the_calibration_runs():
    with np.load(calibrate.RUNS) as data:
        worst = np.sort(data["cal_force_mismatch"].max(1))
    assert SAVED["stop_limit"] == ood.stop_limit() == worst[190]


def test_a_stop_before_the_bound_fails_counts_as_safe():
    size = calibrate.Margin()
    flat = lambda *v: np.array([v] * 2, float)
    base = {k: flat(0, 0, 0) for k in calibrate.PARTS[1:]}
    table = {**base, "missed": flat(0, 0, 9), "highest_predicted": flat(0, 0, 0), "highest_true": flat(0, 0, 9), "tear_strain": np.array([1.0, 1.0]),
             "force_mismatch": np.array([[1, 5, 5], [1, 1, 1]], float)}
    result = ood.judge(table, size, 2.0)
    assert result["online"]["runs"] == 0 and result["online_and_stop"]["runs"] == 1
    assert result["warnings"]["online_and_stop"] == {"in_time": 1, "torn_runs": 2, "false_alarms": 0, "safe_runs": 0}


def test_runs_cannot_be_opened_twice():
    with pytest.raises(SystemExit):
        ood.main(1)
