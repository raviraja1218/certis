import json

import pytest

from tools import config

OUT = config.ROOT / "results" / "phase1" / "tiny_chain"


@pytest.mark.parametrize("name", ["chrome", "safari"])
def test_browser_matches_python(name):
    result = json.loads((OUT / f"browser_{name}.json").read_text())
    assert result["moving"] and "wasm" in result["errors"]
    assert all(config.meets("browser_match", error) for error in result["errors"].values())


def test_python_part():
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["solver_residual"] < 1e-10
    assert config.meets("browser_match", summary["pytorch_vs_onnx"])
