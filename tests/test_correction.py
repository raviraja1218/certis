import json

import numpy as np
import pytest

from data import manifest
from model import base, correction
import torch
from model.reduced import ReducedModel
from tools import config

SAVED = json.loads((base.OUT / "correction.json").read_text())
BASE = json.loads((base.OUT / "base.json").read_text())
SHAPES, NETS = correction.load_model()


def test_three_networks_with_the_seeds_of_the_contract():
    saved = torch.load(correction.FILE, weights_only=True)
    assert len(NETS) == 3 and saved["seeds"] == config.contract()["training_seeds"]["correction"]
    assert SHAPES.main.shape == (3600, BASE["chosen"]) and SHAPES.extra.shape == (3600, 72)
    assert not torch.equal(NETS[0][0].weight, NETS[1][0].weight)


def test_average_is_the_mean_of_the_networks():
    x = torch.randn(27, dtype=torch.float64)
    assert torch.allclose(correction.Mean(NETS)(x), sum(net(x) for net in NETS) / 3)


def test_tissue_at_rest_stays_at_rest():
    model = ReducedModel(SHAPES, correction.Mean(NETS), manifest.cases()["val", 30001])
    assert np.abs(model.move(np.zeros(BASE["chosen"]))).max() < 1e-12


def test_error_on_new_runs_falls_and_does_not_rise_again():
    for curve in SAVED["curves"]:
        unseen = [row[2] for row in curve]
        assert unseen[-1] < 0.5 * unseen[0] and unseen[-1] < 1.1 * min(unseen)


def test_saved_result_follows_the_plan():
    for which, result in SAVED["models"].items():
        rows = [r for r in SAVED["runs"] if r["model"] == which]
        assert {r["seed"] for r in rows} == set(range(30000, 30100)) and correction.summary(rows) == pytest.approx(result)
    linear = BASE["counts"][str(BASE["chosen"])]["predicted"]["strain_error"]
    assert SAVED["neural_gain"] == pytest.approx(1 - SAVED["models"]["average"]["strain_error"] / linear)
    assert SAVED["passed"] == config.meets("neural_gain", SAVED["neural_gain"])


def test_one_run_gives_the_saved_numbers_again():
    old = next(r for r in SAVED["runs"] if r["seed"] == 30000 and r["model"] == "average")
    assert correction.test_run((manifest.cases()["val", 30000], "average"))["strain"] == pytest.approx(old["strain"], rel=1e-2)
