"""Tests for parsing and standardisation (certain fixes only)."""

import pandas as pd

from wrangle_agent.profiler import profile_dataframe
from wrangle_agent.semantic_review import CategoricalDecision, ColumnFormat, Review, Rule
from wrangle_agent.standardise import (
    choose_dayfirst,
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


def test_parse_numeric_text_with_decimal_comma():
    parsed, _ = parse_numeric_text(pd.Series(["1.234,56", "€ 7,5"]), decimal=",")
    assert parsed.tolist() == [1234.56, 7.5]


def test_parse_datetime_text_reads_day_first():
    parsed, n_failed = parse_datetime_text(pd.Series(["01/02/2025", "soon"]))
    assert parsed.iloc[0] == pd.Timestamp("2025-02-01")
    assert n_failed == 1


def test_date_order_comes_from_the_data_when_possible():
    assert choose_dayfirst({"day_first_only": 3, "month_first_only": 0}, False)[0] is True
    assert choose_dayfirst({"day_first_only": 0, "month_first_only": 2}, True)[0] is False
    assert choose_dayfirst({"ambiguous": 9}, False)[0] is False       # model decides
    assert choose_dayfirst({"ambiguous": 9}, None)[0] is True         # default
    assert choose_dayfirst({"day_first_only": 1, "month_first_only": 1}, None)[0] is None


def test_mixed_date_orders_are_left_for_review():
    df = pd.DataFrame({"d": ["13/02/2025", "02/13/2025"] * 15})
    out, log = standardise_dataframe(df, profile_dataframe(df))
    assert not pd.api.types.is_datetime64_any_dtype(out["d"])        # not parsed
    assert log[0]["action"] == "needs_review"


def test_labels_keep_an_existing_spelling_never_invent_one():
    s = pd.Series(["NSW"] * 100 + ["nsw"] * 5 + ["NSw"])
    out, _ = standardise_labels(s)
    assert set(out) == {"NSW"}                                        # never "Nsw"


def test_labels_use_official_spelling_and_leave_typos_alone():
    s = pd.Series(["BRADDON"] * 47 + ["Braddon"] * 36 + ["braddon "] * 3 + ["Bradon"] * 2)
    out, log = standardise_labels(s, allowed=["Braddon"])
    assert out.value_counts().to_dict() == {"Braddon": 86, "Bradon": 2}
    assert all(entry["method"] == "official spelling" for entry in log)


def test_labels_without_rule_use_most_common_trimmed_spelling():
    s = pd.Series(["belconnen "] * 44 + ["Belconnen"] * 34)
    out, _ = standardise_labels(s)
    assert set(out) == {"belconnen"}                                  # trailing space removed


def test_potential_categories_need_confirmation():
    df = pd.DataFrame({"agent": [f"Agent {i % 120}" for i in range(300)] + ["AGENT 1"]})
    profile = profile_dataframe(df)
    assert profile["columns"][0]["kind"] == "potential_categorical"

    unconfirmed, _ = standardise_dataframe(df, profile)
    review = Review(categorical_columns=[CategoricalDecision(column="agent", is_categorical=True,
                                                             reason="agent names")])
    confirmed, _ = standardise_dataframe(df, profile, review)
    assert "AGENT 1" in set(unconfirmed["agent"])
    assert "AGENT 1" not in set(confirmed["agent"])


def test_review_formats_and_rules_are_used():
    df = pd.DataFrame({"price": ["1.234,56"] * 30, "type": ["unit"] * 20 + ["Unit"] * 10})
    review = Review(formats=[ColumnFormat(column="price", decimal=",")],
                    rules=[Rule(column="type", rule="allowed_values", values=["Unit"], reason="x")])
    out, _ = standardise_dataframe(df, profile_dataframe(df), review)
    assert out["price"].iloc[0] == 1234.56
    assert set(out["type"]) == {"Unit"}