import json

import numpy as np
import pytest

from sim import materials, mesh, verify
from sim.body import Body
from sim.strain import Average, principal
from tools import config

POINTS, TETS = mesh.flap()
BODY = Body(POINTS, TETS, materials.make("neo_hookean", 6.0, 0.45))


def test_strain_of_a_known_stretch():
    assert principal(np.diag([1.3, 0.9, 0.9])[None])[0] == pytest.approx((1.3**2 - 1) / 2)
    angle = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert principal(angle[None])[0] == pytest.approx(0, abs=1e-15)


def test_average_keeps_an_even_strain():
    assert np.allclose(Average(BODY, 6.0)(POINTS * [1.2, 0.95, 0.95]), (1.2**2 - 1) / 2)


def test_average_matches_a_direct_calculation():
    x = POINTS + np.random.default_rng(0).normal(0, 0.1, POINTS.shape)
    raw, centres = principal(BODY.F(x)), POINTS[TETS].mean(1)
    averaged = Average(BODY, 6.0)(x)
    for i in (0, 1234, 4319):
        near = np.linalg.norm(centres - centres[i], axis=1) <= 6.0
        assert averaged[i] == pytest.approx(np.average(raw[near], weights=BODY.volume[near]))


@pytest.mark.parametrize("law", materials.LAWS)
def test_stretch_matches_theory(law):
    result = verify.stretch_test(law)
    assert result["converged"] and config.meets("stretch_error", result["worst_error"])


def test_saved_verification_is_complete():
    saved = json.loads((verify.OUT / "verification.json").read_text())
    assert saved["stretch_passed"] and len(saved["movements"]) == verify.MOVEMENTS
    for radius in verify.RADII:
        median = float(np.median(verify.change(saved["movements"], radius)))
        assert saved["strain_change"][radius]["median"] == pytest.approx(median)
        assert saved["strain_target_met"][radius] == config.meets("mesh_strain_change", median)


def test_solver_uses_a_radius_that_met_the_target():
    saved = json.loads((verify.OUT / "verification.json").read_text())
    radius = f"{config.load(config.SOLVER)['strain_radius_mm']:g}"
    assert saved["strain_target_met"][radius] or not any(saved["strain_target_met"].values())
