import json
import re

from export import check_page, early_results

PAGE = (early_results.SITE / "index.html").read_text()
SAVED = json.loads(early_results.OUT.read_text())
README = (early_results.config.ROOT / "README.md").read_text()


def test_saved_numbers_match_the_locked_results():
    assert SAVED == early_results.collect()


def test_every_number_on_the_page_has_a_source():
    used = set(re.findall(r"{{(.+?)}}", PAGE))
    assert used and used <= set(SAVED["text"])
    assert not check_page.NUMBER.findall(re.sub(r"{{.+?}}", "", check_page.words(PAGE)))


def test_the_built_page_was_checked():
    report = json.loads((early_results.SITE / "number_check.json").read_text())
    assert report["wrong"] == 0 and report["numbers_on_page"] > 90


def test_the_page_says_what_is_not_built():
    text = check_page.words(PAGE)
    assert text.count("Not built yet") == 1 and "The main claim is not tested yet." in text


def test_words_about_results_are_still_true():
    text, words = SAVED["text"], check_page.words(PAGE)
    missed = {name for name in early_results.SETS if text.get(f"{name}_verdict") == "Missed"}
    assert missed == {"ood_model"} and "missed its target" in words
    assert text["plain_warned"] == text["warned_frozen_test"] and "a plain margin did as well" in words


def test_readme_shows_the_same_numbers():
    text = SAVED["text"]
    assert f"{text['coverage']} of {text['test']} unseen lifts" in README and f"{text['speedup']} times faster" in README
    assert f"only {text['ood_model']}" in README
