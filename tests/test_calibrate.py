import json

import numpy as np
import pytest

from certify import calibrate
from tools import config

SAVED = json.loads(calibrate.FILE.read_text())


@pytest.fixture(scope="module")
def tables():
    with np.load(calibrate.RUNS) as data:
        return {name: {k[4:]: data[k] for k in data.files if k.startswith(name)} for name in ("val", "cal")}


def test_margin_is_the_181st_smallest_of_200_scores():
    values = np.sort(SAVED["scores"])
    assert SAVED["passed"] and len(values) == 200 and SAVED["rank"] == 181
    assert SAVED["q"] == values[180] and SAVED["q95"] == values[190]


def test_weights_come_from_the_validation_runs_alone(tables):
    assert np.allclose(calibrate.fit_weights(tables["val"]), list(SAVED["weights"].values()), rtol=1e-6)
    assert min(SAVED["weights"].values()) >= 0


def test_scores_follow_from_the_saved_runs(tables):
    assert tables["val"]["missed"].shape == (100, 40) and tables["cal"]["missed"].shape == (200, 40)
    weights = np.array(list(SAVED["weights"].values()))
    assert np.allclose(calibrate.scores(tables["cal"], calibrate.size_of(tables["cal"], weights)), SAVED["scores"])


def test_bound_holds_for_exactly_181_calibration_runs(tables):
    margin = calibrate.Margin()(tables["cal"])
    assert (tables["cal"]["missed"] <= margin * (1 + 1e-12)).all(1).sum() == 181


def test_highest_strain_stays_below_the_bound_when_every_place_does(tables):
    cal, margin = tables["cal"], calibrate.Margin()(tables["cal"])
    inside = (cal["missed"] <= margin).all(1)
    assert (cal["highest_true"][inside] <= (cal["highest_predicted"] + margin)[inside] + 1e-9).all()


def test_one_run_again(tables):
    again = calibrate.follow_run(calibrate.cases_of("cal")[3])
    assert np.allclose(again["missed"], tables["cal"]["missed"][3], rtol=1e-4, atol=1e-6)


def test_closed_data_stays_closed():
    for split in ("test", "ood_material", "ood_model", "ood_shape", "ood_noise"):
        with pytest.raises(ValueError):
            calibrate.cases_of(split)


def test_quantile_fit_covers_the_wanted_share():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 3, 2000)
    X, y = np.stack([np.ones(2000), x], 1), x * rng.uniform(0, 1, 2000)
    weights = calibrate.quantile_fit(X, y, 0.9)
    assert (y <= X @ weights).mean() == pytest.approx(0.9, abs=0.01) and weights[1] == pytest.approx(0.9, abs=0.06)


def test_larger_signals_never_give_a_smaller_margin(tables):
    margin, one = calibrate.Margin(), {k: v[:1, -1:] for k, v in tables["cal"].items()}
    for name in calibrate.PARTS[1:]:
        assert (margin({**one, name: 2 * one[name]}) >= margin(one)).all()
    assert (margin(one, strict=True) >= margin(one)).all()


def test_conformal_rule_gives_the_promised_coverage():
    rng, hits = np.random.default_rng(1), []
    for _ in range(3000):
        values = rng.exponential(size=201)
        hits.append(values[200] <= calibrate.margin_factor(values[:200], 0.1))
    assert np.mean(hits) == pytest.approx(0.9, abs=0.02)
    assert calibrate.margin_factor(np.arange(5.0), 0.1) == np.inf and config.conformal_rank(200, 0.1) == 181
