"""Step 1 — Profiling.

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

import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

SAMPLE_VALUES = 5             # example values shown per column
CATEGORICAL_MAX_UNIQUE = 20   # <= this many distinct (normalised) values -> categorical
CATEGORICAL_MIN_REPEATS = 5.0      # each value repeated this often on average -> categorical
POTENTIAL_CATEGORICAL_REPEATS = 2.0  # between this and the above -> ask the model to confirm
PARSE_THRESHOLD = 0.9         # share of text values that must parse as number/date
ID_STRONG_RATIO = 0.98        # unique ratio for a strong identifier suspicion
ID_WEAK_RATIO = 0.60          # unique ratio for a weak suspicion (e.g. duplicated IDs)
MIN_CORRELATION = 0.5              # only report column pairs with |correlation| at least this strong
MIN_MISSING_PATTERN_SHARE = 0.01   # ignore missing-value patterns covering less than 1% of rows
MAX_REPORTED_PAIRS = 20            # keep the profile short: report at most this many pairs
SIGNIFICANCE_LEVEL = 0.05          # for tests, before the Bonferroni correction


def _normalise_label(value: str) -> str:
    """
    - Input: one text value
    - Output: a simplified key: lower case, no punctuation, single spaces
    - Goal: group spellings that refer to the same thing, so variants can be counted
    - Example: "BRADDON", "Braddon ", "Braddon." -> "braddon"
    """
    value = re.sub(r"[^\w\s]", "", str(value).lower())  # delete punctuation
    value = re.sub(r"\s+", " ", value).strip()           # collapse whitespace, trim ends
    return value


def _categorical_evidence(non_null: pd.Series) -> dict:
    """
    - Input: the non-missing values of a text column
    - Output: a dict of evidence: distinct values before and after normalisation,
      average number of repeats per normalised value, average length and word count
    - Goal: tell categories apart from free text. Counting on normalised values means
      "BRADDON", "Braddon " and "braddon" count as one category, not three. Categories
      repeat a lot and are short; free text rarely repeats and is long
    - Example: 10,000 listings with 300 suburbs ->
      {"n_unique_raw": 412, "n_unique_normalised": 300, "avg_repeats": 33.3,
       "avg_length": 9.4, "avg_words": 1.1}
    """
    text = non_null.astype(str)
    keys = text.map(_normalise_label)
    n_unique = max(keys.nunique(), 1)
    return {
        "n_unique_raw": int(text.nunique()),
        "n_unique_normalised": int(keys.nunique()),
        "avg_repeats": round(len(text) / n_unique, 2),
        "avg_length": round(float(text.str.len().mean()), 1),
        "avg_words": round(float(text.str.split().str.len().mean()), 1),
    }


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
    - Goal: detect numbers stored as text, a parsing problem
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


def _date_order_evidence(non_null: pd.Series) -> dict:
    """
    - Input: the non-missing values of a column of dates stored as text
    - Output: counts of dates that can only be day-first (first part > 12), only
      month-first (second part > 12), ambiguous (both parts <= 12), or year-first
      (e.g. 2025-02-01, which has a standard order)
    - Goal: let Python settle the date order from the data whenever it can; only a
      column where every date is ambiguous needs the description or the model
    - Example: ["13/02/2025", "03/04/2025"] -> {"day_first_only": 1,
      "month_first_only": 0, "ambiguous": 1, "year_first": 0}
    """
    counts = {"day_first_only": 0, "month_first_only": 0, "ambiguous": 0, "year_first": 0}
    for value in non_null.astype(str):
        if re.match(r"^\s*\d{4}[/\-.]", value):
            counts["year_first"] += 1
            continue
        match = re.match(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}", value)
        if not match:
            continue
        first, second = int(match.group(1)), int(match.group(2))
        if first > 12 >= second:
            counts["day_first_only"] += 1
        elif second > 12 >= first:
            counts["month_first_only"] += 1
        elif first <= 12 and second <= 12:
            counts["ambiguous"] += 1
    return counts


def _infer_kind(s: pd.Series) -> str:
    """
    - Input: a column (pd.Series)
    - Output: the column's data kind as a label: "empty", "numeric", "datetime",
      "numeric_as_text", "datetime_as_text", "potential_id", "categorical",
      "potential_categorical" (to be confirmed by the model) or "text"
    - Goal: classify the *real* data type, not just the pandas dtype
    - Example: in column "price", "$797,089" is considered a string by pandas,
      so this function labels it "numeric_as_text"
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

    # 4. genuine text: identifier, category or free text. Categories are counted on
    #    normalised values, so spelling variants do not make a column look like text
    if _id_evidence(s)["strength"]:
        return "potential_id"
    ev = _categorical_evidence(non_null)
    if ev["n_unique_normalised"] <= CATEGORICAL_MAX_UNIQUE or ev["avg_repeats"] >= CATEGORICAL_MIN_REPEATS:
        return "categorical"
    if ev["avg_repeats"] >= POTENTIAL_CATEGORICAL_REPEATS:
        return "potential_categorical"
    return "text"


def _numeric_stats(s: pd.Series) -> dict:
    """
    - Input: a numeric column (pd.Series)
    - Output: a dict with mean, std, five-number summary, skew and IQR outlier count
    - Goal: single-column statistics (5-number summary, distribution shape)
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


def _numeric_view(df: pd.DataFrame, columns: list[dict]) -> pd.DataFrame:
    """
    - Input: the dataset and the per-column profiles
    - Output: a DataFrame of the numeric columns, with numbers stored as text parsed
      (identifiers and constant columns left out)
    - Goal: let correlations include columns such as price = "$797,089", which would
      otherwise be skipped even though they are often the most important ones
    - Example: price "$797,089" -> 797089.0; listing_id is dropped
    """
    out = {}
    for col in columns:
        s = df[col["name"]]
        if col["kind"] == "numeric":
            out[col["name"]] = s
        elif col["kind"] == "numeric_as_text":
            cleaned = s.astype("string").str.replace(r"[,$%\s]", "", regex=True)
            out[col["name"]] = pd.to_numeric(cleaned, errors="coerce")
    view = pd.DataFrame(out, index=df.index).astype(float)
    return view.loc[:, view.nunique() > 1]


def _chi2_p_value(a: pd.Series, b: pd.Series) -> float:
    """
    - Input: two categorical columns (same rows), e.g. "is bedrooms missing" and property_type
    - Output: the p-value of a chi-square test of independence (1.0 if it cannot be run)
    - Goal: test whether one column depends on the other beyond what chance would give
    - Example: bedrooms missing in 40% of Units but no Houses -> p close to 0
    """
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return 1.0
    return round(float(chi2_contingency(table)[1]), 4)


def _eta(categories: pd.Series, values: pd.Series) -> float:
    """
    - Input: a categorical column and a numeric column (same rows)
    - Output: the correlation ratio eta, from 0 (no relation) to 1 (fully determined)
    - Goal: measure how much a category explains a number, e.g. property_type -> bedrooms
    - Example: Houses all have 4 bedrooms and Units all have 2 -> eta = 1.0
    """
    data = pd.DataFrame({"g": categories, "y": values}).dropna()
    if data["g"].nunique() < 2 or data["y"].nunique() < 2:
        return 0.0
    overall = data["y"].mean()
    groups = data.groupby("g")["y"]
    between = (groups.count() * (groups.mean() - overall) ** 2).sum()
    total = ((data["y"] - overall) ** 2).sum()
    return float(np.sqrt(between / total))


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    """
    - Input: two categorical columns (same rows)
    - Output: Cramer's V, from 0 (independent) to 1 (one fully determines the other)
    - Goal: measure association between two categories, e.g. suburb and property_type
    - Example: every Braddon listing is a Unit and every Acton listing a House -> 1.0
    """
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    n = table.sum()
    if n == 0 or min(table.shape) < 2:
        return 0.0
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def _missing_patterns(df: pd.DataFrame, columns: list[dict]) -> dict:
    """
    - Input: the dataset (pd.DataFrame) and the per-column profiles from
      profile_dataframe(), which give each column's name and kind
    - Output: a dict with
        "complete_rows": how many rows have no missing values,
        "patterns": the combinations of columns that are missing together, each with
          its row count and share of rows (patterns below MIN_MISSING_PATTERN_SHARE
          are left out),
        "co_missing": pairs of columns whose missingness is correlated at least
          MIN_CORRELATION (they tend to be missing in the same rows),
        "missing_by_group": for each column with missing values and each categorical
          column, the missing rate and row count within each category, the gap
          between the highest and lowest rate, and a chi-square test of whether
          "is missing" depends on the category. "significant" uses a Bonferroni
          correction (SIGNIFICANCE_LEVEL / number of tests), because running many
          tests makes some small p-values appear by chance
    - Goal: show whether values are missing at random or follow a pattern, like the
      missing-data pattern table in Rattle (mice::md.pattern). A pattern decides how
      to fill: missing at random -> an overall median is fine; missing more often in
      one category -> fill within groups; whole rows mostly empty -> drop them
    - Example: sample_housing.csv ->
        {"complete_rows": 262,
         "patterns": [{"missing": ["bedrooms"], "n_rows": 33, "pct": 10.65},
                      {"missing": ["land_size_m2"], "n_rows": 15, "pct": 4.84}],
         "co_missing": [],
         "missing_by_group": [{"column": "bedrooms", "group_by": "property_type",
                               "pct_by_group": {"House": 12.7, "Townhouse": 8.8, "Unit": 10.4},
                               "n_by_group": {"House": 102, "Townhouse": 102, "Unit": 106},
                               "gap": 3.9, "p_value": 0.658, "significant": false}, ...]}
      no co-missing pairs and no significant group effect: consistent with values
      missing completely at random (MCAR)
    """
    missing = df.isna()
    n_rows = len(df)
    result = {"complete_rows": int((~missing.any(axis=1)).sum()), "patterns": [],
              "co_missing": [], "missing_by_group": []}
    if n_rows == 0 or not missing.any().any():
        return result

    # 1. patterns: each distinct combination of missing columns, like md.pattern
    for pattern, count in missing.value_counts().items():
        missing_cols = [name for name, is_missing in zip(missing.columns, pattern) if is_missing]
        if missing_cols and count / n_rows >= MIN_MISSING_PATTERN_SHARE:
            result["patterns"].append({"missing": [str(c) for c in missing_cols],
                                       "n_rows": int(count), "pct": round(count / n_rows * 100, 2)})

    # 2. co_missing: correlation between the missing / not missing indicators
    with_missing = missing.loc[:, missing.any() & ~missing.all()]
    if with_missing.shape[1] > 1:
        corr = with_missing.astype(int).corr()
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1:]:
                if abs(corr.loc[a, b]) >= MIN_CORRELATION:
                    result["co_missing"].append({"columns": [str(a), str(b)],
                                                 "nullity_corr": round(float(corr.loc[a, b]), 3)})

    # 3. missing_by_group: is a column missing more often in some categories?
    categorical = [c["name"] for c in columns if c["kind"] == "categorical"]
    for name in with_missing.columns:
        for group in categorical:
            if group == name:
                continue
            grouped = missing[name].groupby(df[group])
            rates, sizes = grouped.mean() * 100, grouped.size()
            if len(rates) < 2:
                continue
            result["missing_by_group"].append({
                "column": str(name), "group_by": str(group),
                "pct_by_group": {str(k): round(float(v), 1) for k, v in rates.items()},
                "n_by_group": {str(k): int(v) for k, v in sizes.items()},
                "gap": round(float(rates.max() - rates.min()), 1),
                "p_value": _chi2_p_value(missing[name], df[group]),
            })
    threshold = SIGNIFICANCE_LEVEL / max(len(result["missing_by_group"]), 1)   # Bonferroni
    for r in result["missing_by_group"]:
        r["significant"] = r["p_value"] < threshold
    result["missing_by_group"].sort(key=lambda r: r["p_value"])
    result["missing_by_group"] = result["missing_by_group"][:MAX_REPORTED_PAIRS]
    return result


def _correlations(df: pd.DataFrame, columns: list[dict]) -> list[dict]:
    """
    - Input: the dataset (pd.DataFrame) and the per-column profiles from
      profile_dataframe(), which give each column's name and kind
    - Output: a list of strongly related column pairs (at least MIN_CORRELATION),
      strongest first, each with the measure used and its value:
        numeric - numeric:         Spearman (rank-based, robust to outliers such as
                                   99999), with Pearson alongside for comparison
        categorical - numeric:     correlation ratio (eta)
        categorical - categorical: Cramer's V
      Identifiers are left out, and numbers stored as text are parsed first
    - Goal: the multiple-column half of profiling: which columns depend on each
      other, e.g. to choose a group_by column when filling missing values, to spot
      redundant columns, or a feature suspiciously close to the target
    - Example: [{"columns": ["property_type", "bedrooms"], "measure": "eta",
                 "value": 0.71}, ...]
      a large gap between Spearman and Pearson for the same pair suggests that
      outliers are distorting the linear (Pearson) correlation
    """
    numeric = _numeric_view(df, columns)
    categorical = [c["name"] for c in columns if c["kind"] == "categorical" and df[c["name"]].nunique() > 1]
    pairs = []

    if numeric.shape[1] > 1:
        spearman = numeric.corr(method="spearman")
        pearson = numeric.corr(method="pearson")
        names = list(numeric.columns)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                value = spearman.loc[a, b]
                if pd.notna(value) and abs(value) >= MIN_CORRELATION:
                    pairs.append({"columns": [str(a), str(b)], "measure": "spearman",
                                  "value": round(float(value), 3),
                                  "pearson": round(float(pearson.loc[a, b]), 3)})

    for group in categorical:
        for name in numeric.columns:
            value = _eta(df[group], numeric[name])
            if value >= MIN_CORRELATION:
                pairs.append({"columns": [str(group), str(name)], "measure": "eta",
                              "value": round(value, 3)})

    for i, a in enumerate(categorical):
        for b in categorical[i + 1:]:
            value = _cramers_v(df[a], df[b])
            if value >= MIN_CORRELATION:
                pairs.append({"columns": [str(a), str(b)], "measure": "cramers_v",
                              "value": round(value, 3)})

    pairs.sort(key=lambda p: abs(p["value"]), reverse=True)
    return pairs[:MAX_REPORTED_PAIRS]


def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    - Input: a whole dataset (pd.DataFrame)
    - Output: a JSON-serialisable dict with dataset-level facts (rows, columns,
      duplicate rows), one entry per column (kind, missing %, unique count,
      sample values, plus stats / value counts / ID evidence where relevant),
      and two multiple-column summaries: missing-value patterns and correlations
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
        elif kind in ("categorical", "potential_categorical"):
            # inconsistent labels ("Braddon", "BRADDON", "belconnen ") show up here
            col["value_counts"] = {str(k): int(v) for k, v in s.value_counts().head(10).items()}
            col["categorical_evidence"] = _categorical_evidence(s.dropna())
        elif kind == "potential_id":
            col["id_evidence"] = _id_evidence(s)
        elif kind == "datetime_as_text":
            col["date_order"] = _date_order_evidence(s.dropna())
        columns.append(col)

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
        "missing_patterns": _missing_patterns(df, columns),
        "correlations": _correlations(df, columns),
    }