"""Tests for parsing and standardisation, using a fake model (no API key needed)."""

import json

import pandas as pd

from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.semantic_review import Rule
from wrangle_agent.standardise import (
    parse_datetime_text,
    parse_numeric_text,
    standardise_dataframe,
    standardise_labels,
)


def test_parse_numeric_text_counts_failures():
    parsed, n_failed = parse_numeric_text(pd.Series(["$797,089", "45%", "call agent"]))
    assert parsed.iloc[0] == 797089
    assert pd.isna(parsed.iloc[2])
    assert n_failed == 1


def test_parse_datetime_text_reads_day_first():
    parsed, n_failed = parse_datetime_text(pd.Series(["01/02/2025", "soon"]))
    assert parsed.iloc[0] == pd.Timestamp("2025-02-01")
    assert n_failed == 1


def test_labels_exact_and_fuzzy_merge():
    s = pd.Series(["Braddon"] * 40 + ["BRADDON"] * 10 + ["Bradon"] * 2 + ["Acton"] * 30)
    out, log, grey = standardise_labels(s)
    assert set(out.unique()) == {"Braddon", "Acton"}
    methods = {entry["from"]: entry["method"] for entry in log}
    assert methods == {"BRADDON": "exact", "Bradon": "fuzzy"}
    assert grey == []


def test_similar_but_different_values_are_not_merged():
    s = pd.Series(["Acton"] * 30 + ["Ashton"] * 2)
    out, log, grey = standardise_labels(s, allowed=["Acton"])
    assert (out == "Ashton").sum() == 2       # similarity 0.84: below the grey zone
    assert log == [] and grey == []


def test_common_lookalike_goes_to_agentaus():
    df = pd.DataFrame({"suburb": ["Kingston"] * 40 + ["Kingstown"] * 30})
    rules = [Rule(column="suburb", rule="allowed_values", values=["Kingston"], reason="known suburbs")]

    def keep(system, user):
        return json.dumps({"decisions": [{"value": "Kingstown", "merge_into": None,
                                          "reason": "a different place"}]})

    def merge(system, user):
        return json.dumps({"decisions": [{"value": "Kingstown", "merge_into": "Kingston",
                                          "reason": "typo"}]})

    def invent(system, user):   # tries to merge into a value that was not offered
        return json.dumps({"decisions": [{"value": "Kingstown", "merge_into": "Narrabundah",
                                          "reason": "?"}]})

    profile = profile_dataframe(df)
    kept, _ = standardise_dataframe(df, profile, rules, ask=keep)
    merged, log = standardise_dataframe(df, profile, rules, ask=merge)
    invented, _ = standardise_dataframe(df, profile, rules, ask=invent)
    unresolved, log_no_ai = standardise_dataframe(df, profile, rules)

    assert (kept["suburb"] == "Kingstown").sum() == 30
    assert (merged["suburb"] == "Kingston").sum() == 70
    assert any(entry.get("method") == "agentaus" for entry in log)
    assert (invented["suburb"] == "Kingstown").sum() == 30
    assert any(entry["action"] == "needs_review" for entry in log_no_ai)