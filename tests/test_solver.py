import json

import numpy as np
import pytest

from sim import check_solver, materials, mesh
from sim.body import Body
from sim.solver import Solver, curved_path
from tools import config

POINTS, TETS = mesh.flap()


def make_solver(law="neo_hookean", **changes):
    body = Body(POINTS, TETS, materials.make(law, 6.0, 0.45))
    settings = {**config.load(config.SOLVER), **changes}
    return Solver(body, mesh.grip(POINTS, (80.0, 50.0)), settings)


@pytest.mark.parametrize("law", materials.LAWS)
def test_run_is_physical(law):
    solver = make_solver(law)
    run = solver.run(curved_path((5.0, 2.0, 15.0), 3.0, steps=10))
    assert run.converged.all() and check_solver.problems(solver, run) == []
    work = ((run.force[1:] + run.force[:-1]) / 2 * np.diff(run.target, axis=0)).sum()
    assert work == pytest.approx(solver.body.energy(run.x[-1]), rel=0.02)


def test_settled_shape_has_the_lowest_energy():
    solver = make_solver()
    x = solver.run(curved_path((0.0, 0.0, 10.0), steps=4)).x[-1]
    lowest, rng = solver.body.energy(x), np.random.default_rng(0)
    for _ in range(20):
        nudge = np.zeros(x.size)
        nudge[solver.free] = rng.normal(0, 0.01, len(solver.free))
        assert solver.body.energy(x + nudge.reshape(x.shape)) > lowest


def test_same_input_gives_same_output():
    path = curved_path((3.0, 0.0, 8.0), steps=3)
    a, b = make_solver().run(path), make_solver().run(path)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.force, b.force)


def test_failure_is_reported_not_hidden():
    run = make_solver(newton_max_iterations=0).run(curved_path((5.0, 0.0, 20.0), steps=2))
    assert run.converged.tolist() == [True, False, False] and run.residual[1] > 1e-8


def test_halving_saves_a_step_that_is_too_large():
    path = curved_path((10.0, 0.0, 40.0), steps=1)
    solver = make_solver(newton_max_iterations=5)
    assert not solver.run(path, allow_halving=False).converged[1]
    run = solver.run(path)
    assert run.converged[1] and run.halvings[1] > 0


def test_path_must_start_at_zero():
    with pytest.raises(ValueError):
        make_solver().run([[1.0, 0.0, 0.0]])


def test_saved_log_reached_the_target():
    saved = json.loads((check_solver.OUT / "solver_summary.json").read_text())
    assert saved["movements"] == 50 and saved["with_problems"] == 0
    assert config.meets("converged_share", saved["converged_share"])
