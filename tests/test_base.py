import json

import numpy as np
import pytest

from data import manifest
from model import base
from tools import config

SAVED = json.loads((base.OUT / "base.json").read_text())


def test_learning_finds_known_shapes():
    random = np.random.default_rng(0)
    true = np.linalg.qr(random.normal(size=(60, 3)))[0]
    runs = [random.normal(size=(20, 3)) * [9, 3, 1] @ true.T for _ in range(5)]
    shapes, share = base.learn(runs, 4)
    assert np.allclose(shapes[:, :3] @ (shapes[:, :3].T @ true), true) and share[3] < 1e-12
    assert np.allclose(shapes.T @ shapes, np.eye(4)) and (np.diff(share) <= 0).all()


def test_only_training_runs_were_used():
    with np.load(base.MODEL / "basis.npz") as data:
        assert list(data["train_seeds"]) == list(range(20000, 21000))
        shapes = data["shapes"].astype(float)
    assert shapes.shape == (3600, 150) and np.abs(shapes.T @ shapes - np.eye(150)).max() < 1e-5


@pytest.mark.parametrize("split", ["test", "cal", "ood_model", "ood_noise"])
def test_other_sets_are_closed(split):
    with pytest.raises(ValueError, match="closed"):
        base.cases_of(split)


def test_shapes_do_not_move_the_clamp():
    clamped = [3 * p + k for p in range(48) for k in range(3)]
    assert np.abs(base.saved_shapes(48).main[clamped]).max() < 1e-6


def test_saved_result_follows_the_plan():
    assert len(SAVED["runs"]) == 100 * len(base.PLAN["shape_counts"]) and SAVED["chosen"] == base.choose(SAVED["counts"])
    for count in base.PLAN["shape_counts"]:
        rows = [r for r in SAVED["runs"] if r["shapes"] == count]
        assert {r["seed"] for r in rows} == set(range(30000, 30100))
        assert base.summary(rows)["predicted"] == pytest.approx(SAVED["counts"][str(count)]["predicted"])
        assert SAVED["counts"][str(count)]["best"]["shape_error"] <= SAVED["counts"][str(count)]["predicted"]["shape_error"]
    assert SAVED["passed"] == config.meets("shape_error", SAVED["shape_error"])


def test_one_run_gives_the_saved_numbers_again():
    old = next(r for r in SAVED["runs"] if r["seed"] == 30000 and r["shapes"] == 8)
    new = base.test_run((manifest.cases()["val", 30000], 8))
    assert new["predicted"]["shape_share"] == pytest.approx(old["predicted"]["shape_share"], rel=1e-3)
    assert new["best"]["strain"] == pytest.approx(old["best"]["strain"], rel=1e-3)
