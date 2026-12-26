import json

import numpy as np
import pytest

from data import manifest
from model import base, fast
from model.correction import Mean, load_model
from model.reduced import ReducedModel
from sim import materials, mesh
from sim.strain import Average
from tools import config

SAVED = json.loads((base.OUT / "speed.json").read_text())
CASE = manifest.cases()["val", 30003]
TARGET = np.array([12.0, 5.0, 30.0])


@pytest.fixture(scope="module")
def model():
    model = fast.FastModel(CASE)
    model.predict(TARGET)
    return model


def test_chosen_tetrahedra():
    elements, weights = fast.chosen()
    assert len(set(elements)) == len(elements) == 300 and (weights > 0).all()


def test_networks_equal_the_ones_of_step_5_2(model):
    slow = ReducedModel(*(lambda s, n: (s, Mean(n)))(*load_model()), CASE)
    z = model.last * 0.9
    u = model.shapes.main @ z + model.shapes.extra @ model.extra(z)[0]
    assert np.abs(u - slow.move(z)).max() < 1e-9


def test_force_is_the_derivative_of_the_energy(model):
    z, goal = model.last * 0.9, np.tile(TARGET, len(model.grip))
    energy = lambda z: model.energy(z, model.extra(z)[0], goal)
    h, turn = model.extra(z)
    off = model.grip_main @ z + model.grip_extra @ h - goal
    force = model.forces(z, h, turn)[0].sum(0) + model.spring * (model.grip_main + model.grip_extra @ turn).T @ off
    step = 1e-4 * np.eye(len(z))
    numeric = np.array([(energy(z + s) - energy(z - s)) / 2e-4 for s in step])
    assert np.abs(force - numeric).max() < 1e-5 * np.abs(numeric).max()


def test_stiffness_equals_the_locked_material_law(model):
    z = model.last * 0.9
    h, turn = model.extra(z)
    _, D, H, log = model.forces(z, h, turn)
    F = (model.F_main @ z + model.F_extra @ h).reshape(-1, 3, 3) + np.eye(3)
    slope = D.reshape(-1, 3, 3, model.r)
    right = np.einsum("n,nija,nijkl,nklb->ab", model.weight, slope, materials.tangent(model.body.material, F), slope, optimize=True)
    assert np.abs(model.stiffness(D, H, log) - right).max() < 1e-9 * np.abs(right).max()


def test_search_arrives_in_few_rounds():
    model = fast.FastModel(CASE)
    for t in range(1, 11):
        model.predict(TARGET * t / 10)
        assert model.searches <= 12
    assert SAVED["searches_per_step"] < 8


def test_gripper_and_clamp_are_exact(model):
    x = model.predict(TARGET)
    assert np.allclose(x[model.grip], model.points[model.grip] + TARGET)
    assert np.abs((x - model.points)[mesh.clamped(model.points)]).max() < 1e-6


def test_band_strain_equals_the_locked_strain(model):
    x, band = model.predict(TARGET), mesh.band(model.points, model.body.tets, CASE["band_width_mm"])
    assert np.allclose(fast.BandStrain(model.body, band)(x), Average(model.body)(x)[band], atol=1e-12)


def test_saved_result_meets_all_rules():
    assert SAVED["passed"] and config.meets("speedup", SAVED["speedup"]) and SAVED["steps_timed"] == 400
    assert SAVED["drift_mm"] < fast.DRIFT_MM and {r["seed"] for r in SAVED["runs"]} == set(range(30000, 30100))
    before = json.loads((base.OUT / "correction.json").read_text())["models"]["average"]["strain_error"]
    assert SAVED["accuracy"]["strain_error"] <= fast.MOST_LOSS * before


def test_one_run_gives_the_saved_numbers_again():
    old = next(r for r in SAVED["runs"] if r["seed"] == 30003)
    assert fast.test_run(CASE)["strain"] == pytest.approx(old["strain"], rel=1e-3)
