import json

import pytest

from tools import config

SITE = config.ROOT / "web" / "early"
RUNS = json.loads((SITE / "public" / "data" / "runs.json").read_text())["runs"]


@pytest.mark.parametrize("name", ["chrome", "safari"])
def test_every_shown_value_matches_the_run_list(name):
    result = json.loads((SITE / f"check_charts_{name}.json").read_text())
    assert result["wrong"] == 0, result["first_wrong"]
    assert result["compared"] == sum(r["steps"] for r in RUNS) * 8 + 4


def test_all_curves_fit_the_fixed_scales():
    for run in RUNS:
        assert max(run["band_strain"] + [run["tear_limit"]]) < 0.5
        assert max(run["force_n"] + run["sensor_n"]) < 1.8
