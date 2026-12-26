import json

import pytest

from data import generate, make_v1, manifest


class Here:
    """Runs the work directly, in place of the worker processes."""

    def map(self, function, jobs):
        return map(function, jobs)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The real program flow with an instant stand-in for the solver. Seeds in `broken` fail."""
    made, broken = [], set()

    def one_run(job):
        split, seed, folder, _ = job
        note = folder / f"run_{seed}.json"
        if make_v1.exists(folder, seed):
            return json.loads(note.read_text())["summary"]
        made.append(seed)
        row = {"seed": seed, "finished": seed not in broken, "converged_steps": 12 if seed in broken else 40, "halvings": 0}
        note.write_text(json.dumps({"summary": row}))
        if row["finished"]:
            (folder / f"run_{seed}.npz").write_bytes(b"x")
        return row

    monkeypatch.setattr(generate, "one_run", one_run)
    monkeypatch.setattr(generate, "folder_of", lambda split: tmp_path / split)
    return made, broken


def clock():
    return {"runs": 0, "seconds": 0.0, "left": 100}


def test_all_planned_runs_are_made_once(fake):
    made, _ = fake
    totals = make_v1.make_split("val", Here(), clock())
    assert made == list(range(30000, 30100)) and totals["finished_share"] == 1 and totals["reserve_used"] == 0
    make_v1.make_split("val", Here(), clock())
    assert len(made) == 100


def test_failed_runs_are_logged_and_replaced_in_order(fake):
    made, broken = fake
    broken.update({30007, 30055, 30100})
    totals = make_v1.make_split("val", Here(), clock())
    assert made[100:] == [30100, 30101, 30102]
    assert totals["finished_of_planned"] == 98 and totals["usable_runs"] == 100 and totals["reserve_used"] == 3
    assert [f["seed"] for f in totals["failures"]] == [30007, 30055, 30100]


def test_lost_data_file_is_made_again(fake, tmp_path):
    made, _ = fake
    make_v1.make_split("val", Here(), clock())
    (tmp_path / "val" / "run_30010.npz").unlink()
    make_v1.make_split("val", Here(), clock())
    assert made[100:] == [30010]


def test_progress_never_shows_results(fake, capsys):
    make_v1.make_split("test", Here(), clock())
    text = capsys.readouterr().out
    assert "strain" not in text and "tear" not in text and "group 4 of 4" in text


def test_every_split_of_the_list_belongs_to_one_step():
    named = [s for splits, _ in make_v1.STEPS.values() for s in splits]
    assert sorted(named) == sorted(manifest.splits())
