import json

import numpy as np
import pytest

from sim import check_sensors, materials, mesh
from sim.body import Body
from sim.record import camera_points, record, tear
from sim.solver import Solver, curved_path
from tools import config

CASE, _ = check_sensors.full_case(1000)
SHORT = curved_path((5.0, 0.0, 10.0), steps=3)


def test_same_seed_gives_same_arrays():
    assert check_sensors.same(record(CASE, SHORT), record(CASE, SHORT))


def test_noise_never_changes_the_tissue():
    a, b = record(CASE, SHORT), record({**CASE, "seed": 1, "camera_noise_mm": 2.0, "force_noise_n": 0.1}, SHORT)
    for name in ("displacement_mm", "strain_averaged", "force_true_n", "band_strain"):
        assert np.array_equal(a[name], b[name])
    assert not np.array_equal(a["camera_measured_mm"], b["camera_measured_mm"])


def test_tear_rule():
    strain = np.array([[0.0, 0.0, 0.9], [0.2, 0.1, 0.9], [0.3, 0.1, 0.9], [0.1, 0.1, 0.9]])
    worst, step = tear(strain, np.array([0, 1]), 0.2)
    assert worst.tolist() == [0.0, 0.2, 0.3, 0.1] and step == 2
    assert tear(strain, np.array([0, 1]), 0.3)[1] == -1


@pytest.mark.parametrize("thickness", [4.0, 6.0, 12.0])
def test_camera_points_follow_the_top_surface(thickness):
    points, tets = mesh.flap(thickness)
    camera = camera_points(points, tets)
    assert camera.shape == (64, 1200) and np.allclose(camera.sum(1), 1)
    assert np.allclose((camera @ points)[:, 2], thickness)
    assert np.allclose(camera @ (points + [1.0, 2.0, 3.0]), camera @ points + [1.0, 2.0, 3.0])
    assert np.allclose((camera @ points)[0, :2], [5.0, 3.125]) and np.allclose((camera @ points)[-1, :2], [75.0, 46.875])


def test_failed_steps_are_nan_not_zero():
    result = record(CASE, curved_path((-90.0, 0.0, 20.0), steps=1))
    assert result["converged"].tolist() == [True, False]
    assert np.isnan(result["displacement_mm"][1]).all() and np.isnan(result["force_measured_n"][1]).all()
    assert np.isnan(result["band_strain"][1]) and result["tear_step"] == -1


def test_single_steps_match_a_full_run():
    points, tets = mesh.flap()
    solver = Solver(Body(points, tets, materials.make("neo_hookean", 6.0, 0.45)), mesh.grip(points, (80.0, 25.0)))
    run, x = solver.run(SHORT), points
    for t in range(1, len(SHORT)):
        x, ok, *_ = solver.step(x, SHORT[t] - SHORT[t - 1])
        assert ok and np.abs(x - run.x[t]).max() < 1e-9


def test_saved_results_passed_and_settings_are_frozen():
    checks = json.loads((check_sensors.OUT / "sensor_tests.json").read_text())
    timing = json.loads((check_sensors.OUT / "timing.json").read_text())
    settings = config.load(config.SOLVER)
    assert check_sensors.passed(checks) and config.meets("step_seconds", timing["median_step_s"])
    assert settings["status"] == "frozen" and settings["gripper_steps"] == timing["gripper_steps"]
