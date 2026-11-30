"""Step 6 — Cleaning toolbox.

Methods for the problems whose right fix depends on the user's goal:
duplicate records, outliers / rule violations, and missing values.

Python provides the tools; the planner (Agentaus) chooses which ones to use
and why. Each step is a validated `Step`, and every tool returns the new data
plus a log entry describing exactly what it changed.

Steps always run in this order, whatever order the planner gives:
duplicates -> outliers -> missing values.
Duplicates would be counted twice when computing a median, and outliers such
as 99999 would drag a mean or median if values were filled before handling them.
"""

from __future__ import annotations

from typing import Callable, Literal

import pandas as pd
from pydantic import BaseModel

ToolName = Literal[
    "drop_duplicates", "keep_latest",
    "outliers_to_missing", "drop_outlier_rows", "cap_outliers",
    "drop_missing_rows", "fill_median", "fill_mean", "fill_mode", "fill_group_median",
]


class Step(BaseModel):
    tool: ToolName
    column: str | None = None        # column the tool acts on
    id_column: str | None = None     # for duplicates: rows with the same ID are duplicates
    date_column: str | None = None   # for keep_latest: which record is the newest
    group_by: str | None = None      # for fill_group_median
    min: float | None = None         # for outlier tools: valid range (else IQR bounds)
    max: float | None = None
    reason: str = ""


STAGE = {
    "drop_duplicates": 0, "keep_latest": 0,
    "outliers_to_missing": 1, "drop_outlier_rows": 1, "cap_outliers": 1,
    "drop_missing_rows": 2, "fill_median": 2, "fill_mean": 2, "fill_mode": 2, "fill_group_median": 2,
}


# --- duplicates -------------------------------------------------------------

def drop_duplicates(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; optional step.id_column
    - Output: (data without duplicates, log)
    - Goal: keep the first copy of each record. Without id_column, rows must be identical;
      with id_column, rows sharing an ID count as duplicates
    - Example: 310 rows with 10 exact copies -> 300 rows, {"rows_removed": 10}
    """
    subset = [step.id_column] if step.id_column else None
    out = df.drop_duplicates(subset=subset, keep="first")
    return out, {"rows_removed": len(df) - len(out)}


def keep_latest(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.id_column and step.date_column are required
    - Output: (one row per ID, the most recent by date_column; log)
    - Goal: for data that is updated over time (e.g. people moving house), keep the
      newest version of each record rather than the first one
    - Example: ID 7 listed 2025-01-01 and 2025-06-01 -> only the June row is kept
    """
    if not (step.id_column and step.date_column):
        raise ValueError("keep_latest needs id_column and date_column")
    dates = pd.to_datetime(df[step.date_column], errors="coerce", format="mixed", dayfirst=True)
    order = dates.sort_values(kind="stable", na_position="first").index
    out = df.loc[order].drop_duplicates(subset=[step.id_column], keep="last").sort_index()
    return out, {"rows_removed": len(df) - len(out)}


# --- outliers ---------------------------------------------------------------

def _bounds(s: pd.Series, step: Step) -> tuple[float, float]:
    """
    - Input: a numeric column and the step
    - Output: (lower, upper) valid range
    - Goal: use the range given by the planner (usually from a validation rule);
      for any side not given, fall back to the IQR fence Q1 - 1.5*IQR / Q3 + 1.5*IQR
    - Example: land_size_m2 with min=10, max=50000 -> (10, 50000)
    """
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = step.min if step.min is not None else q1 - 1.5 * iqr
    upper = step.max if step.max is not None else q3 + 1.5 * iqr
    return float(lower), float(upper)


def _outlier_mask(df: pd.DataFrame, step: Step) -> tuple[pd.Series, tuple[float, float]]:
    s = df[step.column]
    lower, upper = _bounds(s.dropna(), step)
    return (s < lower) | (s > upper), (lower, upper)


def outliers_to_missing(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric), optional step.min / step.max
    - Output: (data with out-of-range values set to missing, log)
    - Goal: treat impossible values (data-entry errors, placeholders like 99999) as
      unknown, so a later fill step can replace them
    - Example: land_size_m2 = 99999 x5, range 10-50000 -> 5 values become NaN
    """
    mask, bounds = _outlier_mask(df, step)
    out = df.copy()
    examples = out.loc[mask, step.column].unique()[:5].tolist()
    out.loc[mask, step.column] = pd.NA
    return out, {"values_changed": int(mask.sum()), "bounds": bounds, "examples": examples}


def drop_outlier_rows(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric), optional step.min / step.max
    - Output: (data without the rows that have out-of-range values, log)
    - Goal: remove whole records whose value is not trustworthy
    - Example: 5 rows with land_size_m2 = 99999 -> those 5 rows removed
    """
    mask, bounds = _outlier_mask(df, step)
    return df.loc[~mask], {"rows_removed": int(mask.sum()), "bounds": bounds}


def cap_outliers(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric), optional step.min / step.max
    - Output: (data with values clipped to the valid range, log)
    - Goal: keep extreme but real values while limiting their influence (winsorising)
    - Example: range 10-50000 -> 99999 becomes 50000
    """
    mask, (lower, upper) = _outlier_mask(df, step)
    out = df.copy()
    out[step.column] = out[step.column].clip(lower, upper)
    return out, {"values_changed": int(mask.sum()), "bounds": (lower, upper)}


# --- missing values ---------------------------------------------------------

def drop_missing_rows(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column
    - Output: (data without rows missing that column, log)
    - Goal: the simplest fix when few values are missing and data is plentiful
    - Example: bedrooms missing in 33 of 300 rows -> 267 rows left
    """
    out = df.dropna(subset=[step.column])
    return out, {"rows_removed": len(df) - len(out)}


def _fill(df: pd.DataFrame, column: str, value) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    n_missing = int(out[column].isna().sum())
    out[column] = out[column].fillna(value)
    return out, n_missing


def fill_median(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric)
    - Output: (data with missing values replaced by the column median, log)
    - Goal: robust filling for skewed data, where the mean is pulled by extremes
    - Example: bedrooms median 3 -> 33 missing values become 3
    """
    value = float(df[step.column].median())
    out, n = _fill(df, step.column, value)
    return out, {"values_filled": n, "fill_value": value}


def fill_mean(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric)
    - Output: (data with missing values replaced by the column mean, log)
    - Goal: filling for roughly symmetric data without strong outliers
    - Example: a column with mean 3.03 -> missing values become 3.03
    """
    value = float(df[step.column].mean())
    out, n = _fill(df, step.column, value)
    return out, {"values_filled": n, "fill_value": round(value, 4)}


def fill_mode(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (any type, usually categorical)
    - Output: (data with missing values replaced by the most common value, log)
    - Goal: filling for categories, where a mean or median makes no sense
    - Example: property_type mostly "Unit" -> missing values become "Unit"
    """
    value = df[step.column].mode().iloc[0]
    out, n = _fill(df, step.column, value)
    return out, {"values_filled": n, "fill_value": str(value)}


def fill_group_median(df: pd.DataFrame, step: Step) -> tuple[pd.DataFrame, dict]:
    """
    - Input: the dataset; step.column (numeric) and step.group_by (a category)
    - Output: (data with each missing value replaced by the median of its group, log)
    - Goal: more accurate filling when the value depends on a category; groups with no
      known values fall back to the overall median
    - Example: bedrooms by property_type -> missing House rows get the House median (4),
      missing Unit rows get the Unit median (2)
    """
    group_medians = df.groupby(step.group_by)[step.column].median()
    overall = float(df[step.column].median())
    filler = df[step.group_by].map(group_medians).fillna(overall)
    out = df.copy()
    n_missing = int(out[step.column].isna().sum())
    out[step.column] = out[step.column].fillna(filler)
    return out, {
        "values_filled": n_missing,
        "fill_values": {str(k): float(v) for k, v in group_medians.dropna().items()},
    }


TOOLBOX: dict[str, Callable[[pd.DataFrame, Step], tuple[pd.DataFrame, dict]]] = {
    "drop_duplicates": drop_duplicates,
    "keep_latest": keep_latest,
    "outliers_to_missing": outliers_to_missing,
    "drop_outlier_rows": drop_outlier_rows,
    "cap_outliers": cap_outliers,
    "drop_missing_rows": drop_missing_rows,
    "fill_median": fill_median,
    "fill_mean": fill_mean,
    "fill_mode": fill_mode,
    "fill_group_median": fill_group_median,
}

NUMERIC_TOOLS = {"outliers_to_missing", "drop_outlier_rows", "cap_outliers",
                 "fill_median", "fill_mean", "fill_group_median"}


def _problem(df: pd.DataFrame, step: Step) -> str | None:
    """
    - Input: the dataset and one step
    - Output: a description of why the step cannot run, or None if it can
    - Goal: catch bad plans (missing or unknown columns, numeric tools on text)
      before they touch the data
    - Example: fill_median on "suburb" -> "fill_median needs a numeric column"
    """
    needs_column = step.tool not in ("drop_duplicates", "keep_latest")
    if needs_column and not step.column:
        return f"{step.tool} needs a column"
    for name in (step.column, step.id_column, step.date_column, step.group_by):
        if name and name not in df.columns:
            return f"unknown column '{name}'"
    if step.tool in NUMERIC_TOOLS and not pd.api.types.is_numeric_dtype(df[step.column]):
        return f"{step.tool} needs a numeric column"
    if step.tool == "fill_group_median" and not step.group_by:
        return "fill_group_median needs group_by"
    return None


def apply_steps(df: pd.DataFrame, steps: list[Step]) -> tuple[pd.DataFrame, list[dict]]:
    """
    - Input: the dataset and the steps chosen by the planner
    - Output: (the cleaned dataset, a log entry per step)
    - Goal: run the plan safely: in stage order (duplicates -> outliers -> missing),
      skipping and logging any step that cannot run instead of crashing
    - Example: [fill_median bedrooms, drop_duplicates] -> drop_duplicates runs first
    """
    out, log = df, []
    for step in sorted(steps, key=lambda s: STAGE[s.tool]):   # sorted() is stable
        entry = step.model_dump(exclude_none=True)
        problem = _problem(out, step)
        if problem:
            log.append({**entry, "status": "skipped", "problem": problem})
            continue
        try:
            out, details = TOOLBOX[step.tool](out, step)
            log.append({**entry, "status": "done", **details})
        except ValueError as exc:
            log.append({**entry, "status": "skipped", "problem": str(exc)})
    return out.reset_index(drop=True), log