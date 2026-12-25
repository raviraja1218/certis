import json

import numpy as np
import pytest

from data import first_look
from data.cases import draw, path_of, pick
from tools import config

RANGES = config.load(config.RANGES)
PILOT = range(10000, 10100)


def test_pick_covers_one_or_several_ranges():
    assert pick([2.0, 4.0], 0.0) == 2.0 and pick([2.0, 4.0], 0.5) == 3.0 and pick([2.0, 4.0], 1.0) == 4.0
    two = [[1.0, 2.0], [15.0, 30.0]]
    values = [pick(two, s) for s in np.linspace(0, 1, 101)]
    assert min(values) == 1.0 and max(values) == 30.0 and all(v <= 2 or v >= 15 for v in values)


def test_same_seed_gives_same_case():
    assert draw("pilot_v1", 10003) == draw("pilot_v1", 10003)
    assert draw("pilot_v1", 10003) != draw("pilot_v1", 10004)


def test_seed_must_belong_to_the_split():
    with pytest.raises(ValueError):
        draw("train", 50000)


def test_pilot_cases_stay_inside_the_ranges():
    names = {"shear_kpa": "shear_modulus_kpa", "poisson": "poisson_ratio"}
    cases = [draw("pilot_v1", seed) for seed in PILOT]
    for name in ("shear_kpa", "poisson", "thickness_mm", "band_width_mm", "tear_strain",
                 "grip_y_mm", "pull_mm", "side_mm", "lift_mm", "bend_mm"):
        low, high = RANGES["normal"][names.get(name, name)]
        values = np.array([c[name] for c in cases])
        assert low <= values.min() and values.max() <= high
        assert values.max() - values.min() > 0.9 * (high - low)
    assert {c["law"] for c in cases} == {"neo_hookean", "yeoh", "ogden"}


def test_out_of_range_sets_change_only_their_own_settings():
    normal = config.load(config.RANGES)["normal"]
    case = draw("ood_material", 60000)
    assert case["shear_kpa"] <= 2 or case["shear_kpa"] >= 15
    assert 0.12 <= case["tear_strain"] <= 0.20 and case["law"] == "neo_hookean"
    assert normal["thickness_mm"][0] <= case["thickness_mm"] <= normal["thickness_mm"][1]
    noise = draw("ood_noise", 90000)
    assert noise["camera_noise_mm"] == 2.0 and noise["force_noise_n"] == 0.1


def test_path_starts_at_zero_and_ends_at_the_goal():
    case = draw("pilot_v1", 10000)
    path = path_of(case)
    assert path.shape == (41, 3) and not path[0].any()
    assert np.allclose(path[-1], [case["pull_mm"], case["side_mm"], case["lift_mm"]])


def test_first_look_passed():
    rows = json.loads((first_look.OUT / "checks.json").read_text())
    assert len(rows) == 5 and all(first_look.passed(r) for r in rows)
    assert {r["law"] for r in rows} == {"neo_hookean", "yeoh", "ogden"}
