"""Tests for typo detection, using a fake model (no API key needed)."""

import json

import pandas as pd

from wrangle_agent.semantic_review import Matching, Review, Rule
from wrangle_agent.typos import (
    _bag,
    _dice,
    _jaccard,
    find_candidates,
    fix_typos,
    resolve_chains,
)


def test_similarity_functions_match_the_worked_examples():
    assert _jaccard("peter", "pete") == 0.75
    assert round(_dice("peter", "pete"), 3) == 0.857
    assert _bag("peter", "peter") == 1.0


def test_candidate_points_from_rare_to_common():
    s = pd.Series(["Braddon"] * 86 + ["Bradon"] * 2 + ["Acton"] * 40, name="suburb")
    candidates = find_candidates(s)
    assert len(candidates) == 1
    assert (candidates[0]["value"], candidates[0]["closest"]) == ("Bradon", "Braddon")


def test_exact_only_finds_nothing_for_codes():
    s = pd.Series(["AB123"] * 50 + ["AB124"] * 2, name="code")
    assert find_candidates(s, Matching(column="code", comparison="exact_only")) == []
    assert find_candidates(s, Matching(column="code", comparison="edit_distance"))   # would merge!


def test_allowed_values_set_the_direction():
    s = pd.Series(["Kinston"] * 30 + ["Kingston"] * 5, name="suburb")   # the typo is more common
    candidates = find_candidates(s, allowed=["Kingston"])
    assert (candidates[0]["value"], candidates[0]["closest"]) == ("Kinston", "Kingston")


def test_chains_are_followed_and_cycles_refused():
    final, cycles = resolve_chains({"Braddonn": "Bradon", "Bradon": "Braddon"})
    assert final == {"Braddonn": "Braddon", "Bradon": "Braddon"}
    final, cycles = resolve_chains({"A": "B", "B": "A"})
    assert final == {} and sorted(cycles) == ["A", "B"]


def _reply(*decisions):
    return lambda system, user: json.dumps({"decisions": list(decisions)})


def test_model_decides_merge_or_keep():
    df = pd.DataFrame({"suburb": ["Kingston"] * 40 + ["Kingstown"] * 30 + ["Bradon"] * 2 + ["Braddon"] * 50})
    review = Review(rules=[Rule(column="suburb", rule="allowed_values",
                                values=["Kingston", "Braddon"], reason="known")])
    ask = _reply(
        {"column": "suburb", "value": "Bradon", "merge_into": "Braddon", "reason": "typo"},
        {"column": "suburb", "value": "Kingstown", "merge_into": None, "reason": "a real place"},
    )
    out, log = fix_typos(df, ["suburb"], review, "Canberra housing", ask)
    assert (out["suburb"] == "Braddon").sum() == 52
    assert (out["suburb"] == "Kingstown").sum() == 30
    assert {e["action"] for e in log} == {"merge_typo", "kept"}


def test_model_cannot_merge_into_a_value_it_was_not_offered():
    df = pd.DataFrame({"suburb": ["Braddon"] * 50 + ["Bradon"] * 2})
    ask = _reply({"column": "suburb", "value": "Bradon", "merge_into": "Narrabundah", "reason": "?"})
    out, _ = fix_typos(df, ["suburb"], None, "", ask)
    assert (out["suburb"] == "Bradon").sum() == 2


def test_without_ai_candidates_are_only_reported():
    df = pd.DataFrame({"suburb": ["Braddon"] * 50 + ["Bradon"] * 2})
    out, log = fix_typos(df, ["suburb"])
    assert out.equals(df)
    assert log[0]["action"] == "needs_review" and log[0]["value"] == "Bradon"