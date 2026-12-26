import json

import numpy as np
import pytest

from data.cases import draw
from model import seed_check
from sim import mesh
from tools import config

RANGES, SPLITS = config.load(config.RANGES), config.contract()["splits"]


def empty_fields(data, start=""):
    for key, value in data.items():
        if isinstance(value, dict):
            yield from empty_fields(value, f"{start}{key}.")
        elif value is None:
            yield start + key


def test_ranges_are_frozen_and_complete():
    assert RANGES["status"] == "frozen" and list(empty_fields(RANGES)) == []


@pytest.mark.parametrize("split", ["train", "val", "cal", "test", "ood_material", "ood_model", "ood_shape", "ood_noise"])
def test_every_planned_run_can_be_drawn(split):
    plan = SPLITS[split]
    cases = [draw(split, s) for s in range(plan["seed_start"], plan["seed_start"] + plan["count"] + plan["reserve"])]
    laws = {c["law"] for c in cases}
    assert laws == ({"yeoh", "ogden"} if split == "ood_model" else {"neo_hookean"})
    values = np.array([[v for v in c.values() if isinstance(v, float)] for c in cases])
    assert np.isfinite(values).all() and len(np.unique(values, axis=0)) == len(cases)


def test_out_of_range_sets_leave_the_normal_range():
    normal = RANGES["normal"]
    for seed in range(80000, 80100):
        case = draw("ood_shape", seed)
        assert case["thickness_mm"] > normal["thickness_mm"][1] and case["band_width_mm"] < normal["band_width_mm"][0]
    points, tets = mesh.flap(10.0)
    assert len(mesh.band(points, tets, 5.0)) >= 100
    for seed in range(60000, 60100):
        case = draw("ood_material", seed)
        assert case["tear_strain"] < normal["tear_strain"][0]
        assert not normal["shear_modulus_kpa"][0] < case["shear_kpa"] < normal["shear_modulus_kpa"][1]


def test_seed_check_is_complete():
    saved = json.loads((seed_check.OUT / "seed_check.json").read_text())
    assert len(saved["runs"]) == 30 and len(saved["each_training"]) == len(seed_check.SEEDS)
    fresh = seed_check.compare(saved["runs"])
    assert fresh["average_of_5_models"]["neural_gain"] == pytest.approx(saved["average_of_5_models"]["neural_gain"])


def test_decision_is_written():
    text = (seed_check.OUT / "decision.md").read_text()
    assert "Decision: go" in text and "null" not in text
