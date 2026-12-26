import json

import numpy as np
import pytest

from data import check_v1, generate, manifest
from tools import config

SOLVER = generate.fingerprint()
FOLDER = generate.folder_of("val")
CASE = manifest.cases()["val", 30000]


@pytest.fixture
def loaded():
    """One real validation run. Every test spoils its own copy."""
    with np.load(FOLDER / "run_30000.npz") as data:
        arrays = {name: data[name].copy() for name in data.files}
    return arrays, json.loads((FOLDER / "run_30000.json").read_text())


def test_a_good_run_has_no_problems(loaded):
    found, noise = check_v1.problems(CASE, *loaded[:1], SOLVER, loaded[1])
    assert found == set() and noise["camera"] ** 0.5 == pytest.approx(0.5, rel=0.05)


def flip(a):
    a["displacement_mm"][30, 700] += [0, 0, -30]


def grams(a):
    a["force_true_n"] *= 1000


def shifted(a):
    a["displacement_mm"][:] += 0.01


@pytest.mark.parametrize("spoil, kind", [
    (lambda a: a["camera_measured_mm"].__setitem__((5, 3, 1), np.nan), "missing values"),
    (lambda a: a.update(strain_averaged=a["strain_averaged"][:, :-1]), "wrong array shapes"),
    (lambda a: a["converged"].__setitem__(40, False), "step without a solution"),
    (flip, "inverted tissue"),
    (shifted, "clamp or gripper in the wrong place"),
    (lambda a: a["strain_averaged"].__setitem__(20, a["strain_averaged"][19]), "strain does not fit the shape"),
    (grams, "force does not fit the shape"),
    (lambda a: a.update(tear_step=np.array(3)), "tear step does not fit the strain"),
    (lambda a: a.update(solver=np.array("other")), "made with another solver"),
    (lambda a: a.update(case=np.array(json.dumps({**CASE, "shear_kpa": 5.0}))), "settings differ from the list"),
])
def test_every_kind_of_damage_is_found(loaded, spoil, kind):
    arrays, note = loaded
    spoil(arrays)
    assert kind in check_v1.problems(CASE, arrays, SOLVER, note)[0]


def test_a_changed_note_and_a_lost_file_are_found(loaded, tmp_path):
    arrays, note = loaded
    note["summary"]["tear_step"] = 7
    assert "note differs from the data" in check_v1.problems(CASE, arrays, SOLVER, note)[0]
    assert check_v1.check_one((CASE, tmp_path, SOLVER))["problems"] == ["file missing"]


def test_copies_are_found():
    runs = [{"split": s, "mark": m} for s, m in (("train", "a"), ("train", "a"), ("test", "a"), ("val", "p"), ("cal", "c"))]
    assert check_v1.copies(runs, ["p"]) == (1, 2)


def test_closed_sets_give_no_tear_result():
    saved = json.loads((check_v1.OUT / "data_check.json").read_text())
    assert saved["passed"] and saved["runs_checked"] == 1900 and not any(saved["problems"].values())
    for row in saved["sets"]:
        assert (row["torn"] == "") == (row["split"] not in ("train", "val", "cal"))
    assert config.meets("missing_values", saved["problems"]["missing values"])
