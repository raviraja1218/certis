"""Step E4: read the built page and compare every number in it with the locked results.
Usage: python -m export.check_page (after npm run build)"""
import json
import re
from html.parser import HTMLParser

from export import early_results

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


class Words(HTMLParser):
    """All text inside the sections that are marked with data-checked."""

    def __init__(self):
        super().__init__()
        self.depth, self.text = 0, []

    def handle_starttag(self, tag, attrs):
        if tag == "section" and (self.depth or "data-checked" in dict(attrs)):
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "section" and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.text.append(data)


def words(html):
    reader = Words()
    reader.feed(html)
    return " ".join(reader.text)


def main():
    data = early_results.collect()
    if json.loads(early_results.OUT.read_text()) != data:
        raise SystemExit("FAILED: results.json is not up to date. Run python -m export.early_results")
    source = (early_results.SITE / "index.html").read_text()
    built = (early_results.SITE / "dist" / "index.html").read_text()
    typed = NUMBER.findall(re.sub(r"\{\{\w+\}\}", "", words(source)))
    expected = re.sub(r"\{\{(\w+)\}\}", lambda m: data["text"][m[1]], words(source))
    shown, right = NUMBER.findall(words(built)), NUMBER.findall(expected)
    wrong = [f"shown {a}, should be {b}" for a, b in zip(shown, right) if a != b]
    wrong += [f"typed by hand: {n}" for n in typed] + (["different count of numbers"] if len(shown) != len(right) else [])
    report = {"numbers_on_page": len(shown), "wrong": len(wrong), "first_wrong": wrong[:5]}
    (early_results.SITE / "number_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("STEP E4 PASSED" if shown and not wrong else "STEP E4 FAILED")


if __name__ == "__main__":
    main()
