import json

import numpy as np
import pytest

from sim import check_materials, materials


@pytest.mark.parametrize("law", materials.LAWS)
def test_law_passes_every_check(law):
    assert check_materials.passed(check_materials.check(law))


def test_neutral_settings_give_neo_hookean():
    F = check_materials.sample_deformations(np.random.default_rng(1))
    base = materials.stress(materials.make("neo_hookean", 6.0, 0.45), F)
    assert np.allclose(materials.stress(materials.make("yeoh", 6.0, 0.45, c2=0.0), F), base, atol=1e-14)
    assert np.allclose(materials.stress(materials.make("ogden", 6.0, 0.45, alpha=2.0), F), base, atol=1e-14)


def test_known_pull_stress():
    side, stress = materials.pull(materials.make("neo_hookean", 6.0, 0.45), 1.3)
    assert side == pytest.approx(0.8874686, abs=1e-6) and stress == pytest.approx(0.004164921, abs=1e-8)


@pytest.mark.parametrize("law", materials.LAWS)
def test_turned_over_element_has_infinite_energy(law):
    F = np.diag([1.0, 1.0, -1.0])[None]
    assert np.isinf(materials.energy(materials.make(law, 6.0, 0.45), F)).all()


def test_bad_inputs_are_refused():
    for arguments in (("rubber", 6.0, 0.45), ("yeoh", -1.0, 0.45), ("ogden", 6.0, 0.5)):
        with pytest.raises(ValueError):
            materials.make(*arguments)


def test_saved_results_passed():
    saved = json.loads((check_materials.OUT / "material_tests.json").read_text())
    assert set(saved) == set(materials.LAWS)
    assert all(check_materials.passed(r) for r in saved.values())
