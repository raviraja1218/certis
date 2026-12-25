import copy

import pytest

from tools import config

C = config.load(config.CONTRACT)


def paths(data, start=()):
    for key, value in data.items():
        yield (*start, key)
        if isinstance(value, dict):
            yield from paths(value, (*start, key))


def test_contract_is_valid():
    config.contract()


@pytest.mark.parametrize("path", list(paths(C)), ids=".".join)
def test_missing_field_is_caught(path):
    broken = copy.deepcopy(C)
    group = broken
    for key in path[:-1]:
        group = group[key]
    del group[path[-1]]
    with pytest.raises(ValueError):
        config.validate_contract(broken)


@pytest.mark.parametrize("path, value", [
    (("splits", "test", "seed_start"), 40100),
    (("splits", "train", "count"), 999),
    (("mesh", "points"), 1201),
    (("calibration", "rank_for_200_runs"), 180),
    (("targets", "coverage", "value"), [0.96, 0.83]),
    (("targets", "speedup", "value"), "10x"),
])
def test_wrong_value_is_caught(path, value):
    broken = copy.deepcopy(C)
    group = broken
    for key in path[:-1]:
        group = group[key]
    group[path[-1]] = value
    with pytest.raises(ValueError):
        config.validate_contract(broken)


def test_targets_give_correct_answers():
    assert config.meets("coverage", 0.90) and not config.meets("coverage", 0.97)
    assert config.meets("speedup", 10) and not config.meets("speedup", 9.9)
    assert config.meets("onnx_match", 9e-5) and not config.meets("onnx_match", 1e-4)


def test_tunable_files_load():
    solver, ranges = config.load(config.SOLVER), config.load(config.RANGES)
    assert solver["status"] in ("draft", "frozen") and ranges["status"] in ("draft", "frozen")
    assert solver["gripper_steps"] in (40, 30)
    assert isinstance(solver["newton_relative_tolerance"], float)
    assert sum(ranges["pilot_law_share"].values()) == pytest.approx(1)
