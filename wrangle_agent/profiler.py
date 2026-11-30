"""Step 1 — Profiling (COMP3430 Lecture 5: data profiling).

Summarise a DataFrame into a compact, JSON-serialisable profile.
The profile describes columns, not rows, and the data is never modified.

Design principle: Python measures, AI interprets.
This module only computes objective evidence (types, ratios, distributions).
Semantic judgements, such as whether a column is really an identifier,
are left to the Agentaus planner, which sees this profile plus metadata
and the user's goal. The model never sees the raw rows, which keeps the
data private and the prompt small regardless of dataset size.
"""

from __future__ import annotations

import pandas as pd

SAMPLE_VALUES = 5             # example values shown per column
CATEGORICAL_MAX_UNIQUE = 20   # <= this many distinct values -> categorical
PARSE_THRESHOLD = 0.9         # share of text values that must parse as number/date
ID_STRONG_RATIO = 0.98        # unique ratio for a strong identifier suspicion
ID_WEAK_RATIO = 0.60          # unique ratio for a weak suspicion (e.g. duplicated IDs)


def _id_evidence(s: pd.Series) -> dict:
    """
    - Input: a column (pd.Series)
    - Output: a dict of evidence: unique_ratio, id_like_type, is_sequential, strength
    - Goal: collect objective signals that a column *might* be an identifier,
      without deciding. The planner makes the final call using the column
      name, sample values and metadata.
    - Example: listing_id = 1000, 1001, 1002, ... (with some duplicated rows)
      -> {"unique_ratio": 0.968, "id_like_type": True,
          "is_sequential": True, "strength": "weak"}
    """
    non_null = s.dropna()
    if non_null.empty:
        return {"unique_ratio": 0.0, "id_like_type": False, "is_sequential": False, "strength": None}

    unique_ratio = non_null.nunique() / len(non_null)

    # identifiers are integers or strings; continuous floats (price, weight) are not
    id_like_type = bool(pd.api.types.is_integer_dtype(s) or not pd.api.types.is_numeric_dtype(s))

    # sequential integers (1000, 1001, 1002, ...) are typical of database keys
    is_sequential = False
    if pd.api.types.is_integer_dtype(s) and non_null.nunique() > 1:
        diffs = pd.Series(sorted(non_null.unique())).diff().dropna()
        is_sequential = bool((diffs == 1).all())

    # with only a handful of values, almost any column looks unique, so a
    # small column never counts as an identifier on its unique ratio alone
    if len(non_null) <= CATEGORICAL_MAX_UNIQUE:
        strength = None
    elif unique_ratio >= ID_STRONG_RATIO:
        strength = "strong"
    elif unique_ratio >= ID_WEAK_RATIO:
        strength = "weak"
    else:
        strength = None

    return {
        "unique_ratio": round(float(unique_ratio), 3),
        "id_like_type": id_like_type,
        "is_sequential": is_sequential,
        "strength": strength,
    }


def _numeric_parse_rate(non_null: pd.Series) -> float:
    """
    - Input: the non-missing values of a text column
    - Output: share of values (0 to 1) that become numbers after removing $ , % and spaces
    - Goal: detect numbers stored as text, a parsing problem (Lecture 8)
    - Example: ["$797,089", "$505,525", "N/A"] -> 0.667
    """
    cleaned = non_null.astype(str).str.replace(r"[,$%\s]", "", regex=True)
    return float(pd.to_numeric(cleaned, errors="coerce").notna().mean())


def _datetime_parse_rate(non_null: pd.Series) -> float:
    """
    - Input: the non-missing values of a text column
    - Output: share of values (0 to 1) that parse as dates
    - Goal: detect dates stored as text, so they can be standardised later
    - Example: ["01/01/2025", "02/01/2025", "hello"] -> 0.667
    """
    parsed = pd.to_datetime(non_null.astype(str), errors="coerce", format="mixed", dayfirst=True)
    return float(parsed.notna().mean())


def _infer_kind(s: pd.Series) -> str:
    """
    - Input: a column (pd.Series)
    - Output: the column's data kind as a label: "empty", "numeric", "datetime",
      "numeric_as_text", "datetime_as_text", "potential_id", "categorical" or "text"
    - Goal: classify the *real* data type, not just the pandas dtype
    - Example: in column "price", "$797,089" is considered a string by pandas,
      so this function labels it "numeric_as_text"
    - Structure: Is the column empty?                          → "empty"
    │
    Does pandas already store it as numbers?
    ├─ id_like_type AND (strength OR sequential)  → "potential_id"
    └─ otherwise                                  → "numeric"
    │
    Does pandas already store it as dates?        → "datetime"
    │
    (remaining: text columns)
    ├─ ≥ 90% of values parse as numbers?          → "numeric_as_text"
    ├─ ≥ 90% of values parse as dates?            → "datetime_as_text"
    ├─ has an ID strength signal?                 → "potential_id"
    ├─ ≤ 20 distinct values?                      → "categorical"
    └─ otherwise                                  → "text"
    """
    non_null = s.dropna()
    if non_null.empty:
        return "empty"

    # 1. pandas already knows it is a number
    if pd.api.types.is_numeric_dtype(s):
        ev = _id_evidence(s)
        if ev["id_like_type"] and (ev["strength"] or ev["is_sequential"]):
            return "potential_id"
        return "numeric"

    # 2. pandas already knows it is a date
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"

    # 3. text column: check for numbers or dates stored as text first,
    #    otherwise unique prices or dates would be mistaken for identifiers
    if _numeric_parse_rate(non_null) >= PARSE_THRESHOLD:
        return "numeric_as_text"
    if _datetime_parse_rate(non_null) >= PARSE_THRESHOLD:
        return "datetime_as_text"

    # 4. genuine text: identifier, category or free text
    if _id_evidence(s)["strength"]:
        return "potential_id"
    if non_null.nunique() <= CATEGORICAL_MAX_UNIQUE:
        return "categorical"
    return "text"


def _numeric_stats(s: pd.Series) -> dict:
    """
    - Input: a numeric column (pd.Series)
    - Output: a dict with mean, std, five-number summary, skew and IQR outlier count
    - Goal: single-column statistics from Lecture 5 (5-number summary, distribution shape)
    - Example: land_size_m2 -> {"median": 416.0, "max": 99999.0, "skew": 7.52,
      "n_outliers_iqr": 18, ...}, showing a heavy right skew and suspicious values
    """
    s = s.dropna()
    if s.empty:
        return {}
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    return {
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std()), 4),
        "min": float(s.min()),
        "q1": float(q1),
        "median": float(s.median()),
        "q3": float(q3),
        "max": float(s.max()),
        "skew": round(float(s.skew()), 4),
        "n_outliers_iqr": n_outliers,
    }


def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    - Input: a whole dataset (pd.DataFrame)
    - Output: a JSON-serialisable dict with dataset-level facts (rows, columns,
      duplicate rows) and one entry per column (kind, missing %, unique count,
      sample values, plus stats / value counts / ID evidence where relevant)
    - Goal: the main entry point of this module. Its output feeds the quality
      assessment (module 2) and the Agentaus planner
    - Example: profile_dataframe(pd.read_csv("data/sample_housing.csv"))
      -> {"n_rows": 310, "n_cols": 7, "n_duplicate_rows": 10, "columns": [...]}
    """
    columns = []
    for name in df.columns:
        s = df[name]
        kind = _infer_kind(s)
        col = {
            "name": str(name),
            "dtype": str(s.dtype),
            "kind": kind,
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "n_unique": int(s.nunique()),
            "sample_values": [str(v) for v in s.dropna().unique()[:SAMPLE_VALUES]],
        }
        if kind == "numeric":
            col["stats"] = _numeric_stats(s)
        elif kind == "categorical":
            # inconsistent labels ("Braddon", "BRADDON", "belconnen ") show up here
            col["value_counts"] = {str(k): int(v) for k, v in s.value_counts().head(10).items()}
        elif kind == "potential_id":
            col["id_evidence"] = _id_evidence(s)
        columns.append(col)

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
    }