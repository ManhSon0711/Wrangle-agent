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