"""Tests for the quality assessment module. Run: python -m pytest"""

import pandas as pd

from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.quality_assessment import (
    _label_consistency,
    _normalise_label,
    _value_pattern,
    assess_quality,
)


def test_normalise_label_groups_spellings():
    assert _normalise_label("BRADDON") == "braddon"
    assert _normalise_label(" Braddon. ") == "braddon"


def test_label_consistency_example():
    s = pd.Series(["Braddon", "BRADDON", "BRADDON", "Acton", "Acton"])
    score, variants = _label_consistency(s)
    assert score == 80.0
    assert set(variants["braddon"]) == {"BRADDON", "Braddon"}


def test_value_pattern_ignores_number_size():
    assert _value_pattern("$797,089") == _value_pattern("$1,072,223") == "$9"
    assert _value_pattern("01/02/2025") != _value_pattern("2025-02-01")


def test_assess_quality_on_small_dataset():
    df = pd.DataFrame({
        "price": ["$100", "$200", "$300", "$400"],
        "city": ["Canberra", "canberra", "Canberra", "Sydney"],
        "rooms": [1.0, None, 3.0, 4.0],
    })
    report = assess_quality(df, profile_dataframe(df))
    assert report["columns"]["rooms"]["completeness"] == 75.0
    assert report["columns"]["city"]["consistency"] == 75.0
    assert report["dataset"]["uniqueness"] == 100.0


def test_dataset_scores_are_weighted_by_number_of_values():
    df = pd.DataFrame({"price": ["$1"] * 300 + [None] * 100,
                       "date": ["01/01/2025"] * 95 + ["soon"] * 5 + [None] * 300})
    report = assess_quality(df, profile_dataframe(df))
    # price: validity 100 on 300 values; date: validity 95 on 100 values
    # weighted: (100*300 + 95*100) / 400 = 98.75   (unweighted would be 97.5)
    assert report["dataset"]["validity"] == 98.75


def test_update_with_review_adds_rule_validity_and_id_uniqueness():
    from wrangle_agent.rules import check_rules
    from wrangle_agent.semantic_review import Rule
    from wrangle_agent.quality_assessment import update_with_review

    df = pd.DataFrame({"listing_id": list(range(1, 31)) + [1, 2],
                       "land": [400.0] * 30 + [99999.0, None]})
    quality = assess_quality(df, profile_dataframe(df))
    assert quality["columns"]["land"]["validity"] == 100.0          # type only

    rules = [Rule(column="land", rule="between", min=10, max=50000, reason="plausible"),
             Rule(column="land", rule="not_null", reason="needed")]
    updated = update_with_review(df, quality, ["listing_id"], check_rules(df, rules))

    land = updated["columns"]["land"]
    assert land["validity"] == round(30 / 31 * 100, 2)              # 99999 now counts
    assert any("break the rule" in issue for issue in land["issues"])
    assert updated["columns"]["listing_id"]["uniqueness"] == 93.75  # 30 distinct of 32
    assert quality["columns"]["land"]["validity"] == 100.0          # original unchanged