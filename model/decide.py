"""Step 3.5: write the one-page decision from the saved pilot results.
Usage: python -m model.decide"""
import json

from model.risk_test import OUT
from tools import config


def main():
    load = lambda name: json.loads((OUT / name).read_text())
    totals = json.loads((config.ROOT / "data" / "pilot_v1" / "totals.json").read_text())
    stats, risk, check = load("pilot_stats.json"), load("risk_test.json"), load("seed_check.json")
    each, five = check["each_training"], check["average_of_5_models"]
    gains, follows = [e["neural_gain"] for e in each], [e["correlation"] for e in each]
    word = lambda name, value: "met" if config.meets(name, value) else "missed"
    go = config.meets("pilot_finished", totals["finished_share"]) and config.meets("tear_share", stats["tear_share"]) \
        and stats["data_problems"] == []
    model = "neural" if config.meets("pilot_neural_gain", risk["neural_gain"]) else "linear"
    lines = [
        "# Decision after the pilot (step 3.5)", "",
        f"**Decision: {'go' if go else 'change'}.** Phase 4 uses the ranges in `ranges.yaml`. Phase 5 builds the {model} model.", "",
        "## Results against the targets", "", "| Question | Target | Result | |", "|---|---|---|---|",
        f"| Runs that finish | at least 98% | {totals['finished_share']:.0%} | {word('pilot_finished', totals['finished_share'])} |",
        f"| Runs that tear | 10% to 40% | {stats['tear_share']:.0%} | {word('tear_share', stats['tear_share'])} |",
        f"| Neural error below linear error | at least 10% | {risk['neural_gain']:.0%} | {word('pilot_neural_gain', risk['neural_gain'])} |",
        f"| Residual follows the true error | at least 0.5 | {risk['correlation']:.2f} | {word('residual_correlation', risk['correlation'])} |", "",
        "## Why the residual result counts as borderline", "",
        "The same code and data gave a correlation of 0.49 on a second computer, where only the network training",
        "differed. Before this result was known, we agreed to use the fallback in either case. Five trainings show",
        f"the same: the correlation runs from {min(follows):.2f} to {max(follows):.2f}, and the neural gain from "
        f"{min(gains):.0%} to {max(gains):.0%}.", "",
        "## What an average of 5 networks gives", "", "| Quantity | Value |", "|---|---|",
        f"| Neural error below linear error | {five['neural_gain']:.0%} |",
        f"| Correlation, residual alone | {five['correlation_residual']:.2f} |",
        f"| Correlation, residual and ensemble spread | {five['correlation_residual_and_spread']:.2f} |",
        f"| Highest strain only, residual alone | {five['highest_strain_residual']:.2f} |",
        f"| Highest strain only, residual and ensemble spread | {five['highest_strain_residual_and_spread']:.2f} |", "",
        "This check was made after the main test and used the same 30 test runs. It guides the design, but it is not",
        "independent evidence. Phases 5 and 6 test it again on new data.", "",
        "## What later phases must do", "",
        "1. Phase 5 trains the correction with the 3 seeds of the contract and uses the average of the networks.",
        "2. Phase 6 uses the residual and the ensemble spread together as its signal.",
        "3. Phase 5 measures speed with all networks included, because several networks cost more time.",
        "4. Phase 6 checks early whether the force mismatch finds a wrong material law. The pilot has only 16 such runs.", ""]
    (OUT / "decision.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("DECISION WRITTEN: " + ("GO" if go else "CHANGE"))


if __name__ == "__main__":
    main()
