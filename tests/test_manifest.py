import copy
import json

import pytest

from data import generate, manifest
from tools import config

ROWS = manifest.read()


def test_saved_list_equals_a_fresh_one():
    assert ROWS == manifest.make()


def test_list_has_no_problems():
    assert not any(manifest.check(ROWS).values())
    assert sum(r["use"] == "planned" for r in ROWS) == 1900 and len(ROWS) == 2280


@pytest.mark.parametrize("change, problem", [
    (lambda rows: rows.pop(0), "missing or extra planned runs"),
    (lambda rows: rows[1500].update(seed=rows[3]["seed"]), "seeds used twice"),
    (lambda rows: rows[0].update(seed=10000), "seeds shared with pilot, check or control runs"),
    (lambda rows: rows[1500].update({k: rows[3][k] for k in manifest.SETTINGS}), "runs with the same settings"),
    (lambda rows: rows[5].update(shear_kpa=16.0), "settings outside their range"),
    (lambda rows: rows[5].update(law="yeoh"), "wrong material law"),
    (lambda rows: rows[5].update(force_noise_n=0.1), "wrong sensor noise"),
    (lambda rows: next(r for r in rows if r["split"] == "ood_shape").update(thickness_mm=6.0), "out-of-range runs that look normal"),
])
def test_every_kind_of_mistake_is_found(change, problem):
    rows = copy.deepcopy(ROWS)
    change(rows)
    assert manifest.check(rows)[problem] > 0


def test_plan_belongs_to_the_locked_files():
    plan = json.loads(manifest.PLAN.read_text())
    assert plan["manifest_sha256"] == manifest.sha(manifest.FILE)
    assert plan["contract_sha256"] == manifest.sha(config.CONTRACT) and plan["ranges_sha256"] == manifest.sha(config.RANGES)
    assert plan["solver_lock_sha256"] == generate.fingerprint()


def test_generator_refuses_a_run_that_is_not_on_the_list(monkeypatch, tmp_path):
    real = generate.draw
    monkeypatch.setattr(generate, "draw", lambda split, seed: {**real(split, seed), "lift_mm": 20.0})
    monkeypatch.setattr(generate, "record", lambda *a: pytest.fail("the run was started"))
    with pytest.raises(RuntimeError, match="does not match"):
        generate.one_run(("train", 20000, tmp_path, "solver-a"))
