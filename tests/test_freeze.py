import json

import numpy as np
import pytest

from model import base, fast, freeze
from tools import config

SAVED = json.loads((base.OUT / "freeze.json").read_text())


def test_every_output_matches():
    assert SAVED["passed"] and len(SAVED["differences"]) == 6
    assert all(config.meets(freeze.LIMITS[k], v) for k, v in SAVED["differences"].items())


def test_browser_files_give_the_same_answer_now():
    case = base.cases_of("val")[50]
    sessions = {name: freeze.session(name) for name in ("correction", "start")}
    ours, theirs = fast.FastModel(case), freeze.BrowserModel(case, sessions)
    target = np.array([8.0, -6.0, 25.0])
    assert freeze.difference(theirs.predict(target), ours.predict(target)) < 1e-3


def test_browser_files_need_no_other_file():
    import onnx
    for file in freeze.FILES.values():
        model = onnx.load(str(file), load_external_data=False)
        assert not any(t.data_location for t in model.graph.initializer) and file.stat().st_size < 3e6


def test_code_of_the_frozen_model_is_unchanged():
    assert SAVED["code_sha256"] == freeze.code_marks()


def test_model_card_shows_the_saved_results():
    card = (base.MODEL / "model_card.md").read_text()
    speed = json.loads((base.OUT / "speed.json").read_text())
    assert f"{speed['speedup']:.1f} times faster" in card and "Not for clinical use" in card
    assert "always assumes a Neo-Hookean material" in card


def test_all_files_of_the_model_exist():
    names = {f.name for f in base.MODEL.iterdir() if f.name != ".DS_Store"}
    assert names == {"basis.npz", "correction.pt", "elements.npz", "stepper.pt", "model_card.md", "correction.onnx", "start.onnx",
                     "encoder.onnx", *(f"encoder_{i}.pt" for i in range(1, 6))}
