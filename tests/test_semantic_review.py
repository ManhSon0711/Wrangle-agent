"""Tests for the Agentaus review and rule checks, using a fake model (no API key needed)."""

import json

import pandas as pd
import pytest

from wrangle_agent.agentaus_client import AgentausError
from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.quality_assessment import assess_quality
from wrangle_agent.rules import check_rules
from wrangle_agent.semantic_review import parse_review, review_with_agentaus

FAKE_REPLY = """Here is my review:
````json
{
  "id_columns": [{"column": "listing_id", "is_id": true, "reason": "sequential keys"}],
  "rules": [
    {"column": "land_size_m2", "rule": "between", "min": 10, "max": 50000, "reason": "plausible lot size"},
    {"column": "price", "rule": "between", "min": 50000, "max": 10000000, "reason": "plausible price"},
    {"column": "type", "rule": "allowed_values", "values": ["House", "Unit"], "reason": "known types"},
    {"column": "bathrooms", "rule": "not_null", "reason": "column does not exist"}
  ]
}
```"""


@pytest.fixture
def df():
    return pd.DataFrame({
        "listing_id": range(1000, 1030),
        "land_size_m2": [400.0] * 28 + [99999.0, None],
        "price": ["$750,000"] * 29 + ["$1"],
        "type": ["House", "Unit"] * 14 + ["Castle", "Unit"],
    })


def test_review_with_fake_model(df):
    profile = profile_dataframe(df)
    review = review_with_agentaus(profile, assess_quality(df, profile), "housing", "predict price",
                                  ask=lambda system, user: FAKE_REPLY)
    assert review.id_columns[0].column == "listing_id"
    assert "bathrooms" not in [r.column for r in review.rules]   # unknown column dropped


def test_check_rules_counts_violations(df):
    review = parse_review(FAKE_REPLY, set(df.columns))
    results = {r["column"]: r for r in check_rules(df, review.rules)}
    assert results["land_size_m2"]["n_violations"] == 1          # 99999
    assert results["price"]["n_violations"] == 1                 # "$1", parsed from text
    assert results["type"]["examples"] == ["Castle"]


def test_malformed_reply_raises():
    with pytest.raises(AgentausError):
        parse_review("I cannot help with that.", {"a"})


def test_invalid_items_are_skipped_not_fatal():
    reply = json.dumps({"rules": [{"column": "a", "rule": "magic", "reason": "x"},
                                  {"column": "a", "rule": "not_null", "reason": "ok"}],
                        "matching": [{"column": "a", "comparison": "jaro_winkler"}],
                        "formats": "not a list"})
    review = parse_review(reply, {"a"})
    assert [r.rule for r in review.rules] == ["not_null"]       # the valid rule is kept
    assert review.matching_for("a").comparison == "jaro_winkler"
    assert len(review.skipped) == 2                             # "magic" rule + bad formats


def test_too_strict_rule_gets_warning(df):
    from wrangle_agent.semantic_review import Rule
    strict = Rule(column="land_size_m2", rule="between", min=500, max=1000, reason="too strict")
    loose = Rule(column="land_size_m2", rule="between", min=10, max=50000, reason="plausible")
    strict_result, loose_result = check_rules(df, [strict, loose])
    assert "warning" in strict_result        # every value breaks it
    assert "warning" not in loose_result     # only the 99999 breaks it