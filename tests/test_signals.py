import json

import numpy as np
import pytest

from certify import live, signals
from certify.residual import OUT, PLAN
from model import base, fast
from tools import config

SAVED = json.loads((OUT / "signals.json").read_text())
CASE = base.cases_of("val")[12]
KNOWN = {k: CASE[k] for k in live.KNOWN}


@pytest.fixture(scope="module")
def data():
    return live.sensors(CASE)


@pytest.fixture(scope="module")
def rows(data):
    return live.watch(KNOWN, *data, [4, 8, 12])


def test_saved_verdict_follows_from_the_saved_runs():
    law = np.array([r["law"] for r in SAVED["runs"]])
    score = signals.table(SAVED["runs"], "force_mismatch").max(1)
    value = signals.auroc(score[law != "neo_hookean"], score[law == "neo_hookean"])
    assert value == pytest.approx(SAVED["auroc"]) and SAVED["passed"] == config.meets("wrong_material_auroc", value)


def test_only_validation_and_pilot_runs_are_used():
    assert {r["split"] for r in SAVED["runs"]} == {"val", "pilot_v1"} and len(SAVED["runs"]) == 200
    for closed in ("cal", "test", "ood_model"):
        with pytest.raises(ValueError):
            signals.cases_of(closed)


def test_the_robot_is_not_told_the_tissue():
    assert set(live.KNOWN) == {"thickness_mm", "band_width_mm", "grip_y_mm"}


def test_later_sensor_data_changes_nothing(data, rows):
    felt, seen, target = (a.copy() for a in data)
    felt[9:], seen[9:], target[9:] = 99.0, 99.0, 99.0
    again = live.watch(KNOWN, felt, seen, target, [4, 8])
    for a, b in zip(again, rows):
        assert np.array_equal(a["strain"], b["strain"]) and all(a[k] == b[k] for k in live.SIGNALS)


def test_live_model_equals_the_frozen_model():
    model, frozen = live.LiveModel(KNOWN), fast.FastModel(CASE)
    model.set_poisson(CASE["poisson"])
    goal = np.array([10.0, 5.0, 25.0])
    assert np.abs(model.shape(*model.solve(goal), goal) - frozen.predict(goal)).max() < 1e-5


def test_average_of_the_single_networks_is_the_model():
    model = live.LiveModel(KNOWN)
    z, h = model.solve(np.array([10.0, 5.0, 25.0]))
    assert np.abs(np.mean(model.each_extra(z), 0) - h).max() < 1e-10


def test_predicted_force_is_close_to_the_true_force():
    model = live.LiveModel(KNOWN)
    model.set_poisson(CASE["poisson"])
    true, target = base.load(CASE, "force_true_n", "gripper_target_mm")
    goal = target[40].astype(float)
    found = CASE["shear_kpa"] * model.grip_force(*model.solve(goal), goal)
    assert np.linalg.norm(found - true[40]) < 0.1 * np.linalg.norm(true[40])


def test_mismatch_is_small_for_the_right_force_and_grows():
    unit = np.tile([0.02, 0.0, 0.1], (4, 1))
    assert live.mismatch(5.0 * unit, unit, 5.0) == pytest.approx(0.0, abs=1e-12)
    assert live.mismatch(7.0 * unit, unit, 5.0) > live.mismatch(6.0 * unit, unit, 5.0) > 1


def test_auroc():
    assert signals.auroc([3, 4], [1, 2]) == 1 and signals.auroc([1, 2], [3, 4]) == 0 and signals.auroc([1], [1]) == 0.5


def test_signals_are_finite_and_positive(rows):
    assert [r["step"] for r in rows] == [4, 8, 12]
    assert all(np.isfinite(r[k]) and r[k] >= 0 for r in rows for k in live.SIGNALS)
    assert set(PLAN["step_6_2"]["signals"]) == set(live.SIGNALS)
