import json

import numpy as np
import pytest

from data import generate
from data.cases import draw
from sim.record import record
from tools import config


@pytest.fixture
def small(monkeypatch, tmp_path):
    """The real code with only 4 gripper steps, writing into a temporary folder."""
    real = generate.path_of
    monkeypatch.setattr(generate, "path_of", lambda case: real(case)[:5])
    monkeypatch.setattr(generate, "check_shapes", lambda result: [])
    return ("first_look", 2000, tmp_path, "solver-a")


def test_saved_run_holds_the_exact_arrays(small):
    row = generate.one_run(small)
    saved = np.load(small[2] / "run_2000.npz")
    case = draw("first_look", 2000)
    again = record(case, generate.path_of(case))
    assert row["finished"] and json.loads(str(saved["case"])) == case and str(saved["solver"]) == "solver-a"
    for name in ("displacement_mm", "strain_averaged", "force_measured_n", "camera_measured_mm"):
        assert np.array_equal(saved[name], again[name])


def test_finished_run_is_not_made_again(small, monkeypatch):
    first = generate.one_run(small)
    monkeypatch.setattr(generate, "record", lambda *a: pytest.fail("run was made again"))
    assert generate.one_run(small) == first


def test_lost_file_is_made_again(small):
    generate.one_run(small)
    (small[2] / "run_2000.npz").unlink()
    generate.one_run(small)
    assert (small[2] / "run_2000.npz").exists() and not list(small[2].glob("*.part"))


def test_other_solver_is_refused(small):
    generate.one_run(small)
    with pytest.raises(RuntimeError, match="other settings"):
        generate.one_run((*small[:3], "solver-b"))


def test_failed_run_is_logged_without_a_data_file(small, monkeypatch):
    def broken(case, path):
        result = record(case, path)
        result["converged"][3:] = False
        return result
    monkeypatch.setattr(generate, "record", broken)
    row = generate.one_run(small)
    assert not row["finished"] and row["converged_steps"] == 2
    assert (small[2] / "run_2000.json").exists() and not (small[2] / "run_2000.npz").exists()


def test_risk_plan_fits_the_contract():
    plan, pilot = config.load(config.ROOT / "results" / "phase3" / "risk_plan.yaml"), config.contract()["pilot_risk_test"]
    assert str(pilot["train"]) in plan["runs"]["train"] and str(pilot["test"]) in plan["runs"]["test"]
    assert max(plan["runs"]["steps"]) == config.load(config.SOLVER)["gripper_steps"]
