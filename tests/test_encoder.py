import json

import numpy as np
import pytest

from model import base, encoder
from tools import config

SAVED = json.loads((base.OUT / "encoder.json").read_text())


@pytest.fixture(scope="module")
def sensors():
    """Saved sensor data of four validation runs."""
    first = base.cases_of("val")[:4]
    old, base.cases_of = base.cases_of, lambda split: first
    data = encoder.read("val")
    base.cases_of = old
    return data


def ask(data, t, **changed):
    data = {**data, **changed}
    return encoder.estimate(data["felt"], data["seen"], data["move"], data["known"], t)


def test_five_networks_with_the_seeds_of_the_contract():
    nets, _ = encoder.networks()
    assert len(nets) == 5 and SAVED["seeds"] == config.contract()["training_seeds"]["encoder"]
    assert all(encoder.file_of(i).exists() for i in range(1, 6))


def test_windows_average_only_the_past():
    for t in (1, 5, 8, 23, 40):
        w = encoder.windows()[t].numpy()
        assert np.allclose(w.sum(1), 1) and w[:, 0].max() == 0 and w[:, t + 1:].sum() == 0


def test_later_sensor_values_change_nothing(sensors):
    felt, seen = sensors["felt"].copy(), sensors["seen"].copy()
    felt[:, 21:], seen[:, 21:] = 99.0, 99.0
    assert np.array_equal(ask(sensors, 20)["shear_kpa"], ask(sensors, 20, felt=felt, seen=seen)["shear_kpa"])


def test_twice_the_force_means_twice_the_stiffness(sensors):
    ratio = ask(sensors, 40, felt=2 * sensors["felt"])["shear_kpa"] / ask(sensors, 40)["shear_kpa"]
    assert np.allclose(ratio, 2, rtol=0.05)


def test_estimates_get_surer_during_the_lift(sensors):
    early, late = ask(sensors, 4), ask(sensors, 40)
    assert late["shear_uncertainty"].mean() < early["shear_uncertainty"].mean()


def test_saved_result_follows_the_plan(sensors):
    errors = [e for r in SAVED["by_step"] for e in r["all_shear_errors"]]
    assert len(errors) == 1000 and SAVED["stiffness_error"] == pytest.approx(np.median(errors))
    assert SAVED["passed"] == config.meets("stiffness_error", SAVED["stiffness_error"])
    fresh = np.abs(ask(sensors, 40)["shear_kpa"] / sensors["shear"] - 1)
    assert fresh == pytest.approx(SAVED["by_step"][-1]["all_shear_errors"][:4], abs=1e-3)
