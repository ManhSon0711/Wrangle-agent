"""Step 2 — Quality assessment.

Score a dataset on the core data quality dimensions, using the profile
from Step 1 plus the raw data where a value-level check is needed.

Measured here (objective, from the data alone):
- Completeness: share of values that are not missing
- Uniqueness:   share of records that are not exact duplicates
- Validity:     share of values that conform to the column's inferred type
- Consistency:  share of values written in the dominant format / spelling

Not measured (need external reference data or context):
- Accuracy:     whether values match the real world (needs a ground truth)
- Timeliness:   whether values are up to date (needs to know what "current" means)

All scores are percentages from 0 to 100. Dataset-level validity and consistency
are averages of the column scores, weighted by how many values each column has.

Scoring happens in two passes:
1. assess_quality(): everything Python can measure on its own (validity = type only)
2. update_with_review(): once Agentaus has confirmed the identifier columns and
   proposed validation rules (and rules.py has checked them), validity also counts
   rule violations and identifier columns get a uniqueness score
"""

from __future__ import annotations

import copy
import re

import pandas as pd

from wrangle_agent.profiler import _datetime_parse_rate, _numeric_parse_rate

ISSUE_THRESHOLD = 95.0   # a column scoring below this on a dimension gets an issue message

def _normalise_label(value: str) -> str:
    """
    - Input: one text value
    - Output: a simplified key: lower case, no punctuation, single spaces
    - Goal: group spellings that refer to the same thing, so variants can be counted
    - Example: "BRADDON", "Braddon ", "Braddon." -> "braddon"
    """
    value = re.sub(r"[^\w\s]", "", str(value).lower()) # delete punctuation
    value = re.sub(r"\s+", " ", value).strip() # cut white space into one left
    return value

def _label_consistency(s: pd.Series) -> tuple[float, dict]:
    """
    - Input: a categorical or text column (pd.Series)
    - Output: (consistency score, {normalised key: [raw variants]} for keys with 2+ variants)
    - Goal: measure how consistently the same category is written. Within each group
      of variants, the most common spelling counts as consistent, the rest do not
    - Example: suburb with "Braddon" x36, "BRADDON" x47 -> group "braddon" has 83 values,
      47 use the dominant spelling, so 36 count as inconsistent
    - Example 2:
    "Braddon" → "braddon" 
    -> considered as inconsistent because BRADDON is more popular
    "BRADDON" → "braddon"
    "BRADDON" → "braddon"
    "Acton"   → "acton"
    "Acton"   → "acton"
    consistency = (2 + 2) / 5 × 100 = 80%
    """
    non_null = s.dropna().astype(str)
    if(non_null.empty):
        # empty values have 100.0 consistency score with key = empty
        return 100.0, {}
    keys = non_null.map(_normalise_label)
    n_consistent = 0
    variants = {}

    for key, raw_values in non_null.groupby(keys):
        counts = raw_values.value_counts()
        n_consistent += int(counts.iloc[0])          # the dominant spelling
        if len(counts) > 1:
            variants[key] = counts.index.tolist()

    return round(n_consistent / len(non_null) * 100, 2), variants

def _value_pattern(value: str) -> str:
    """
    - Input: one text value
    - Output: its shape: each number (digits with any , or . separators) becomes 9,
      each run of letters becomes A
    - Goal: compare formats regardless of the actual values or their size
    - Example: "01/02/2025" -> "9/9/9", "2025-02-01" -> "9-9-9",
      "$797,089" and "$1,072,223" -> "$9", "500 AUD" -> "9 A"
    """
    pattern = re.sub(r"\d[\d,.]*", "9", str(value))
    return re.sub(r"[A-Za-z]+", "A", pattern)

def _format_consistency(s: pd.Series) -> tuple[float, dict]:
    """
    - Input: a column of numbers or dates stored as text
    - Output: (consistency score, {pattern: count} for the most common patterns)
    - Goal: measure whether values share one format, which matters before parsing
    - Example: dates written as "01/02/2025" (290 rows) and "2025-02-01" (10 rows)
      -> 96.67, {"9/9/9": 290, "9-9-9": 10}
    """
    non_null = s.dropna().astype(str)
    if non_null.empty:
        return 100.0, {}
    patterns = non_null.map(_value_pattern).value_counts()
    score = patterns.iloc[0] / len(non_null) * 100
    return round(float(score), 2), {str(k): int(v) for k, v in patterns.head(5).items()}

def _validity(s: pd.Series, kind: str) -> float | None:
    """
    - Input: a column and its kind from the profiler
    - Output: share of non-missing values that conform to that kind, or None if
      validity cannot be judged without rules (categories, free text, identifiers)
    - Goal: type validity, i.e. detect values that break the column's type,
      e.g. "N/A" in a price column. Range and cross-column rules need context
      and are left to the planner
    - Example: price = ["$797,089", "$505,525", "call agent"] -> 66.67
    """
    non_null = s.dropna()
    if non_null.empty:
        return None
    if kind == "numeric_as_text":
        return round(_numeric_parse_rate(non_null) * 100, 2)
    if kind == "datetime_as_text":
        return round(_datetime_parse_rate(non_null) * 100, 2)
    if kind in ("numeric", "datetime"):
        return 100.0     # pandas already stored every value with this type
    return None          # range or domain rules needed (e.g. "age between 5 and 18")

def _weighted_average(columns: dict, dim: str) -> float | None:
    """
    - Input: the per-column results and a dimension name ("validity" or "consistency")
    - Output: the average score over columns that have it, weighted by each column's
      number of non-missing values, or None if no column has the dimension
    - Goal: a dataset-level score where a column with 10,000 values counts more than
      a column with 10, instead of every column counting the same
    - Example: validity 100 on 300 values and 50 on 100 values -> 87.5 (not 75)
    """
    scored = [(c[dim], c["n_values"]) for c in columns.values() if dim in c and c["n_values"]]
    total = sum(n for _, n in scored)
    if not total:
        return None
    return round(sum(score * n for score, n in scored) / total, 2)


def assess_quality(df: pd.DataFrame, profile: dict) -> dict:
    """
    - Input: the dataset (pd.DataFrame) and its profile from profile_dataframe()
    - Output: a JSON-serialisable dict with dataset-level scores, per-column scores
      and issues, and the dimensions that could not be measured
    - Goal: turn the profile into a quality report, the "before" picture that the
      planner uses to choose steps and that the final report compares against
    - Example: assess_quality(df, profile)
      -> {"dataset": {"completeness": 97.8, "uniqueness": 96.77, ...},
          "columns": {"suburb": {"consistency": 69.03, "issues": [...]}, ...}, ...}
    """
    columns = {}
    for col in profile["columns"]:
        name, kind = col["name"], col["kind"]
        s = df[name]
        result = {"kind": kind, "completeness": round(100 - col["missing_pct"], 2),
                  "n_values": int(s.notna().sum())}
        issues = []
        validity = _validity(s, kind)
        if validity is not None:
            result["validity"] = validity

        if kind in ("categorical", "text"):
            result["consistency"], variants = _label_consistency(s)
            if variants:
                result["variants"] = variants
                issues.append(f"{len(variants)} value(s) written in more than one way")
        elif kind in ("numeric_as_text", "datetime_as_text"):
            result["consistency"], result["formats"] = _format_consistency(s)
            issues.append(f"stored as text, needs parsing to {kind.split('_')[0]}")
        if result["completeness"] < ISSUE_THRESHOLD:
            issues.append(f"{col['missing_pct']}% missing")
        if validity is not None and validity < ISSUE_THRESHOLD:
            issues.append(f"{round(100 - validity, 2)}% of values do not match the type")
        if result.get("consistency", 100) < ISSUE_THRESHOLD:
            issues.append(f"consistency only {result['consistency']}%")
        n_outliers = col.get("stats", {}).get("n_outliers_iqr", 0)
        if n_outliers:
            issues.append(f"{n_outliers} IQR outlier(s), check whether they are errors")
        if kind == "potential_id":
            issues.append("possible identifier, to be confirmed by the planner")

        result["issues"] = issues
        columns[name] = result
    n_rows = profile["n_rows"]
    total_cells = n_rows * profile["n_cols"]
    dataset = {
        "completeness": round(float(df.notna().sum().sum() / total_cells * 100), 2) if total_cells else 100.0,
        "uniqueness": round((n_rows - profile["n_duplicate_rows"]) / n_rows * 100, 2) if n_rows else 100.0,
    }
    for dim in ("validity", "consistency"):
        score = _weighted_average(columns, dim)
        if score is not None:
            dataset[dim] = score

    return {
        "dataset": dataset,
        "columns": columns,
        "not_measured": {
            "accuracy": "needs reference data to compare against the real world",
            "timeliness": "needs to know when values were last updated and what counts as current",
        },
    }

def update_with_review(
    df: pd.DataFrame,
    quality: dict,
    id_columns: list[str],
    rule_results: list[dict],
) -> dict:
    """
    - Input: the dataset, the quality report from assess_quality(), the columns that
      Agentaus confirmed as identifiers, and the rule-check results from rules.py
    - Output: an updated copy of the quality report (the original is not changed)
    - Goal: the second scoring pass, for what needs the model's judgement first:
        * validity: a column's validity becomes the lower of its type validity and
          its rule validity, so values such as land_size_m2 = 99999 now count.
          "not_null" rules are left out, since missing values are already scored
          by completeness and would otherwise be counted twice
        * uniqueness: each confirmed identifier column is scored by its share of
          distinct values, since every value of an ID should be unique
    - Example: land_size_m2 validity 100 (all numbers) and 5 values breaking the rule
      10-50000 -> validity 98.31, with the issue
      "5 value(s) break the rule between 10.0 and 50000.0 (e.g. 99999.0)"
    """
    updated = copy.deepcopy(quality)
    columns = updated["columns"]

    for r in rule_results:
        col = columns.get(r["column"])
        if col is None or r["rule"] == "not_null":
            continue
        col["validity"] = min(col.get("validity", 100.0), r["validity"])
        col["validity_basis"] = "type and rules"
        if r["n_violations"]:
            limits = (f"between {r.get('min')} and {r.get('max')}" if r["rule"] == "between"
                      else "of allowed values")
            example = f" (e.g. {', '.join(r['examples'][:3])})" if r.get("examples") else ""
            col["issues"].append(f"{r['n_violations']} value(s) break the rule {limits}{example}")

    for name in id_columns:
        col = columns.get(name)
        if col is None:
            continue
        values = df[name].dropna()
        uniqueness = round(values.nunique() / len(values) * 100, 2) if len(values) else 100.0
        col["uniqueness"] = uniqueness
        col["issues"] = [i for i in col["issues"] if not i.startswith("possible identifier")]
        if uniqueness < 100:
            col["issues"].append(f"identifier is not unique: {len(values) - values.nunique()} "
                                 "repeated value(s), a sign of duplicate records")

    validity = _weighted_average(columns, "validity")
    if validity is not None:
        updated["dataset"]["validity"] = validity
    updated["dataset"]["validity_basis"] = "type and rules"
    return updated