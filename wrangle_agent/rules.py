"""Step 4 — Rule-based validity.

Apply the validation rules proposed by Agentaus to the real data.
The model proposes, Python measures: every violation count comes from code.
"""

from __future__ import annotations

import pandas as pd

from wrangle_agent.semantic_review import Rule

MAX_EXAMPLES = 5


def _as_numbers(s: pd.Series) -> pd.Series:
    """
    - Input: a column, numeric or numbers stored as text
    - Output: the column as numbers (values that cannot be parsed become NaN)
    - Goal: let range rules work on columns such as price = "$797,089"
    - Example: ["$797,089", "12"] -> [797089.0, 12.0]
    """
    if pd.api.types.is_numeric_dtype(s):
        return s
    cleaned = s.astype(str).str.replace(r"[,$%\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def check_rule(df: pd.DataFrame, rule: Rule) -> dict:
    """
    - Input: the dataset and one validated rule
    - Output: a dict with how many values were checked, how many broke the rule,
      the validity score and a few example violations
    - Goal: turn an AI-proposed rule into a measured result
    - Example: land_size_m2 between 10 and 50000 -> {"n_checked": 295,
      "n_violations": 5, "validity": 98.31, "examples": ["99999.0"]}
    """
    s = df[rule.column]

    if rule.rule == "not_null":
        checked = s
        broken = s.isna()
    elif rule.rule == "between":
        numbers = _as_numbers(s)
        checked = numbers.dropna()
        broken = pd.Series(False, index=checked.index)
        if rule.min is not None:
            broken |= checked < rule.min
        if rule.max is not None:
            broken |= checked > rule.max
    else:  # allowed_values
        checked = s.dropna().astype(str)
        broken = ~checked.isin(rule.values or [])

    n_checked = int(len(checked))
    n_violations = int(broken.sum())
    examples = checked[broken].astype(str).unique()[:MAX_EXAMPLES].tolist() if rule.rule != "not_null" else []
    return {
        **rule.model_dump(exclude_none=True),
        "n_checked": n_checked,
        "n_violations": n_violations,
        "validity": round((n_checked - n_violations) / n_checked * 100, 2) if n_checked else 100.0,
        "examples": examples,
    }


def check_rules(df: pd.DataFrame, rules: list[Rule]) -> list[dict]:
    """
    - Input: the dataset and the list of validated rules
    - Output: one result dict per rule (see check_rule)
    - Goal: measure rule-based validity for the whole dataset
    - Example: check_rules(df, review.rules) -> [{"column": "bedrooms", ...}, ...]
    """
    return [check_rule(df, rule) for rule in rules]