import json

import numpy as np
import pytest

from model import risk_test
from model.reduced import ReducedModel, Shapes, train_correction
from sim import mesh
from sim.strain import Average
from tools import config

RUNS = [r for r in risk_test.load_pilot()[:12] if r["case"]["law"] == "neo_hookean"]
MOVES = np.array([r["moves"].reshape(len(r["moves"]), -1) for r in RUNS], float)
SHAPES = Shapes(MOVES, np.array([risk_test.tissue_of(r) for r in RUNS]), 8, 16)


def test_true_shape_has_no_signal_and_no_error():
    run = RUNS[0]
    model = ReducedModel(SHAPES, None, run["case"])
    band = mesh.band(model.points, model.body.tets, run["case"]["band_width_mm"])
    exact = model.points + run["moves"][20].astype(float)
    found = risk_test.measure(model, run, exact, 20, Average(model.body), band)
    assert found["signal"] < 1e-3 and found["true_error"] < 1e-5 and found["shape_error_mm"] < 1e-9


@pytest.mark.parametrize("neural", [False, True])
def test_model_finds_a_low_energy_shape_and_keeps_the_grip(neural):
    net = train_correction(SHAPES, [16], 0, steps=200) if neural else None
    run = RUNS[0]
    model = ReducedModel(SHAPES, net, run["case"])
    x = model.solve(run["target"][20])
    assert np.allclose(x[model.grip] - model.points[model.grip], run["target"][20], atol=1e-6)
    assert np.abs(x[mesh.clamped(model.points)] - model.points[mesh.clamped(model.points)]).max() < 1e-6
    best, rng = model.z.copy(), np.random.default_rng(0)
    goal = np.tile(run["target"][20], len(model.grip))

    def energy(z):
        u = model.move(z)
        return model.body.energy(model.points + u.reshape(-1, 3)) + model.spring / 2 * ((u[model.dof] - goal) ** 2).sum()
    assert all(energy(best + rng.normal(0, 0.3, len(best))) > energy(best) for _ in range(10))


def test_slope_of_the_neural_model_matches_numbers():
    model = ReducedModel(SHAPES, train_correction(SHAPES, [16], 0, steps=50), RUNS[0]["case"])
    z, way = SHAPES.z[30].copy(), np.random.default_rng(1).normal(size=8)
    number = (model.move(z + 1e-4 * way) - model.move(z - 1e-4 * way)) / 2e-4
    assert np.allclose(model.slope(z) @ way, number, atol=1e-6)


def test_verdict_follows_the_contract():
    def rows(errors, signals):
        return [{"law": "neo_hookean", "signal": s, "plain_residual": s, "true_error": e, "highest_strain_error": e}
                for e, s in zip(errors, signals)]
    e = np.linspace(1, 2, 30)
    good = risk_test.judge(rows(e, e), rows(0.8 * e, e))
    assert good["correlation_target"] == "met" and good["neural_gain_target"] == "met"
    bad = risk_test.judge(rows(e, e), rows(0.95 * e, -e))
    assert "main signal" in bad["correlation_target"] and "missed" in bad["neural_gain_target"]


def test_saved_verdict_belongs_to_the_saved_runs():
    saved = json.loads((risk_test.OUT / "risk_test.json").read_text())
    pilot = config.contract()["pilot_risk_test"]
    first = config.contract()["splits"]["pilot_v1"]["seed_start"]
    seeds = list(range(first + pilot["train"], first + pilot["train"] + pilot["test"]))
    assert [r["seed"] for r in saved["neural_runs"]] == [r["seed"] for r in saved["linear_runs"]] == seeds
    assert saved["correlation"] == pytest.approx(risk_test.follow(saved["neural_runs"]))
