import hashlib
import json

import numpy as np

from data.generate import folder_of
from export import early_runs
from sim import mesh

DATA = json.loads((early_runs.OUT / "runs.json").read_text())


def test_six_different_runs_with_the_right_outcomes():
    runs = {r["title"]: r for r in DATA["runs"]}
    assert len(runs) == 6 and len({r["seed"] for r in DATA["runs"]}) == 6
    assert runs["Safe lift"]["tear_step"] == runs["Close call"]["tear_step"] == -1
    assert 0 < runs["Early tear"]["tear_step"] < runs["Late tear"]["tear_step"]
    assert runs["Yeoh tissue"]["law"] == "Yeoh" and runs["Ogden tissue"]["law"] == "Ogden"


def test_files_match_the_locked_runs():
    for run in DATA["runs"]:
        locked = np.load(folder_of("pilot_v1") / f"run_{run['seed']}.npz")
        case = json.loads(str(locked["case"]))
        points, tets = mesh.flap(case["thickness_mm"])
        used = np.unique(mesh.surface(tets))
        place, strain = early_runs.unpack(run["file"], run)
        assert np.abs(place - (points + locked["displacement_mm"])[:, used]).max() < early_runs.LARGEST_ERROR_MM
        assert np.allclose(run["band_strain"], locked["band_strain"], atol=1e-4)
        assert np.allclose(run["force_n"], np.linalg.norm(locked["force_true_n"], axis=1), atol=1e-4)
        assert run["tear_step"] == int(locked["tear_step"]) and 0 <= strain.min() and strain.max() < 5
        assert hashlib.sha256((early_runs.OUT / run["file"]).read_bytes()).hexdigest() == run["sha256"]


def test_tear_step_fits_the_chart_values():
    for run in DATA["runs"]:
        above = [t for t, s in enumerate(run["band_strain"]) if s > run["tear_limit"]]
        assert (above[0] if above else -1) == run["tear_step"]


def test_surface_is_complete_and_the_gripper_holds_it():
    faces = np.array(DATA["faces"]).reshape(-1, 3)
    for run in DATA["runs"]:
        place, _ = early_runs.unpack(run["file"], run)
        assert faces.max() == run["points"] - 1 and len(faces) == 1752 and len(run["clamped"]) == 48
        assert np.abs(place[:, run["clamped"]] - place[0, run["clamped"]]).max() == 0
        held = place[:, run["gripped"]] - place[0, run["gripped"]]
        moved = np.array(run["gripper_mm"]) - run["gripper_mm"][0]
        assert np.abs(held - moved[:, None]).max() < 0.02


def test_folder_is_small():
    assert sum(f.stat().st_size for f in early_runs.OUT.iterdir()) < early_runs.LARGEST_FOLDER_MB * 1e6
