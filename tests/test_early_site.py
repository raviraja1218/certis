import json

import pytest

from tools import config

SITE = config.ROOT / "web" / "early"
LIMITS = SITE / "known_limits.json"


@pytest.mark.parametrize("name", ["chrome", "safari"])
def test_speed_and_data_in_the_browser(name):
    result = json.loads((SITE / f"check_{name}.json").read_text())
    speed = result["frames_per_second"]
    known = json.loads(LIMITS.read_text()) if LIMITS.exists() else {}
    # A slower browser is allowed only if exactly this number is written down as a known limit.
    assert config.meets("frames_per_second", speed) or known.get(f"{name}_frames_per_second") == speed
    assert config.meets("first_view_seconds", result["first_view_s"])
    assert result["grip_error_mm"] < 0.02 and result["clamp_movement_mm"] == 0


def test_required_words_are_on_the_page():
    page = (SITE / "index.html").read_text()
    assert "Precomputed" in page
    assert "Simulation only. Not a medical device. Not for clinical use." in page
    assert "Live" not in page
