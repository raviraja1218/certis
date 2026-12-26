import json

import numpy as np
import pytest

from certify import residual
from model import base, fast
from model.risk_test import measure
from sim import materials, mesh
from sim.body import Body
from sim.solver import Solver
from sim.strain import Average
from tools import config

SAVED = json.loads((residual.OUT / "residual_tests.json").read_text())
CASE = base.cases_of("val")[7]


@pytest.fixture(scope="module")
def parts():
    model = fast.FastModel(CASE)
    return model, residual.PhysicsCheck(model.body, model.grip, CASE["band_width_mm"]), model.predict([10.0, -8.0, 30.0])


def test_saved_result_meets_the_target():
    assert SAVED["passed"] and len(SAVED["differences"]) == 4 and len(SAVED["runs"]) == 100
    assert all(config.meets("residual_match", v) for v in SAVED["differences"].values())


def test_difference_is_relative_unless_the_shape_is_almost_finished():
    assert residual.gap(0.11, 0.10) == pytest.approx(0.1)
    assert residual.gap(2e-12, 1e-12) == pytest.approx(1e-12)


def test_rest_shape_has_no_leftover_force(parts):
    model, check, _ = parts
    assert check(model.points)["residual"] < 1e-12 and check(model.points)["near_band"] < 1e-12


def test_force_matches_the_solver_at_every_point(parts):
    model, check, x = parts
    right = model.body.force(x)
    assert np.abs(check.forces(x)[0] - right).max() < 1e-10 * np.abs(right).max()


def test_free_points_are_the_ones_of_the_solver(parts):
    model, check, _ = parts
    assert (np.repeat(check.free, 3) == ~Solver(model.body, model.grip).fixed.ravel()).all()


def test_signal_near_the_band_equals_the_one_of_step_3_4(parts):
    model, check, x = parts
    band = mesh.band(model.points, model.body.tets, CASE["band_width_mm"])
    run = {"case": CASE, "strain": np.zeros((1, 4320)), "moves": np.zeros((1, 1200, 3))}
    assert check(x)["near_band"] == pytest.approx(measure(model, run, x, 0, Average(model.body), band)["signal"], rel=1e-9)


def test_a_pushed_point_raises_the_signal(parts):
    model, check, x = parts
    pushed = x.copy()
    pushed[np.flatnonzero(check.near)[0]] += [0.0, 0.0, 0.5]
    assert check(pushed)["near_band"] > 2 * check(x)["near_band"]


def test_turned_over_tissue_and_other_laws_are_refused(parts):
    model, check, _ = parts
    flipped = model.points * [1.0, 1.0, -1.0]
    assert check(flipped)["residual"] == np.inf
    other = Body(model.points, model.body.tets, materials.make("yeoh", 5.0, 0.45))
    with pytest.raises(ValueError):
        residual.PhysicsCheck(other, model.grip, 10.0)


def test_only_validation_data_is_used():
    assert residual.PLAN["data"]["step_6_1"] == "val"
    assert {r["seed"] for r in SAVED["runs"]} == {c["seed"] for c in base.cases_of("val")}
