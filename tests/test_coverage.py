import json

import numpy as np
import pytest

from certify import calibrate, coverage
from tools import config

SAVED = json.loads(coverage.FILE.read_text())


@pytest.fixture(scope="module")
def table():
    with np.load(coverage.RUNS) as data:
        return {k: data[k] for k in data.files}


def small(missed, predicted, true, limit):
    return {"missed": np.array(missed), "highest_predicted": np.array(predicted), "highest_true": np.array(true), "tear_strain": np.array(limit)}


def test_result_follows_from_the_saved_runs(table):
    again = coverage.judge(table, calibrate.Margin())
    assert again["coverage"]["of"] == 200 and again == {k: v for k, v in SAVED.items() if k != "opened_at_commit"}


def test_verdict_uses_the_contract():
    assert SAVED["passed"] == config.meets("coverage", SAVED["coverage"]["share"])
    assert SAVED["coverage"]["share"] == SAVED["coverage"]["runs"] / 200


def test_covered_is_the_same_as_a_score_below_q(table):
    margin = calibrate.Margin()
    score = calibrate.scores(table, calibrate.size_of(table, margin.weights))
    assert (coverage.covered(table, margin(table)) == (score <= margin.q)).all()


def test_wider_bound_covers_at_least_as_many(table):
    assert SAVED["coverage_95_bound"]["runs"] >= SAVED["coverage"]["runs"]


def test_one_bad_step_makes_a_run_uncovered():
    table = small([[0.001, 0.02], [0.001, 0.002]], np.zeros((2, 2)), np.zeros((2, 2)), [1, 1])
    assert coverage.covered(table, np.full((2, 2), 0.01)).tolist() == [False, True]


def test_alarm_counts():
    table = small(np.zeros((3, 3)), [[0.1, 0.2, 0.3], [0.1, 0.1, 0.1], [0.1, 0.19, 0.19]], [[0.1, 0.2, 0.3], [0.1, 0.1, 0.4], [0.1, 0.1, 0.1]], [0.25, 0.3, 0.2])
    assert coverage.tears(table, 0.0) == {"torn_runs": 2, "alarm_in_time": 1, "safe_runs": 1, "false_alarms": 0}
    assert coverage.tears(table, 0.02) == {"torn_runs": 2, "alarm_in_time": 1, "safe_runs": 1, "false_alarms": 1}


def test_test_runs_cannot_be_opened_twice():
    with pytest.raises(SystemExit):
        coverage.main(1)
