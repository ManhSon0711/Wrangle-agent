"""Step 5 — Parsing and standardisation.

The first step that changes the data. It only makes fixes that are certain and
right whatever the user's goal:

- numbers stored as text  -> numbers   ("$797,089" -> 797089)
- dates stored as text    -> datetimes ("13/02/2025" -> 2025-02-13), with the
  day/month order taken from the data itself whenever it can be
- surface differences in labels -> one spelling ("BRADDON", "braddon " -> "Braddon")

It never guesses: typos such as "Bradon" are left for typos.py, where the model
decides. A label's spelling is never invented: it is the official spelling from
the model's allowed_values rule if there is one, otherwise the most common
spelling already in the data (so "NSW" never becomes "Nsw").

Every change is logged so the user can see exactly what was done.
"""

from __future__ import annotations

import pandas as pd

from wrangle_agent.profiler import _date_order_evidence, _normalise_label
from wrangle_agent.semantic_review import Review


def parse_numeric_text(s: pd.Series, decimal: str = ".") -> tuple[pd.Series, int]:
    """
    - Input: a column of numbers stored as text; decimal is "." (1,234.56) or "," (1.234,56)
    - Output: (the column as numbers, how many non-missing values could not be parsed)
    - Goal: turn "$797,089" into 797089; values that are not numbers become missing
      and are counted, so the loss is visible in the log
    - Example: ["$797,089", "45%", "call agent"] -> ([797089.0, 45.0, NaN], 1)
    """
    text = s.astype("string").str.replace(r"[$€£%\s]", "", regex=True)
    if decimal == ",":
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        text = text.str.replace(",", "", regex=False)
    parsed = pd.to_numeric(text, errors="coerce")
    n_failed = int((parsed.isna() & s.notna()).sum())
    return parsed, n_failed


def parse_datetime_text(s: pd.Series, dayfirst: bool = True) -> tuple[pd.Series, int]:
    """
    - Input: a column of dates stored as text; dayfirst=True reads 01/02/2025 as 1 Feb
    - Output: (the column as datetimes, how many non-missing values could not be parsed)
    - Goal: store dates with a real date type so they can be sorted and compared
    - Example: ["01/02/2025", "2025-03-04", "soon"] -> ([2025-02-01, 2025-03-04, NaT], 1)
    """
    parsed = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)
    n_failed = int((parsed.isna() & s.notna()).sum())
    return parsed, n_failed


def choose_dayfirst(evidence: dict, model_choice: bool | None) -> tuple[bool | None, str]:
    """
    - Input: date-order evidence from the profiler, and the model's choice (or None)
    - Output: (dayfirst, basis): True / False, or None if the column mixes both orders
    - Goal: let the data decide whenever it can. A date like 13/02/2025 can only be
      day-first, and one like 02/13/2025 only month-first. Only when every date is
      ambiguous (both parts <= 12) does the model's choice, or a day-first default, apply
    - Example: {"day_first_only": 184, "month_first_only": 0, "ambiguous": 126}
      -> (True, "data: 184 date(s) can only be day-first")
    """
    day, month = evidence.get("day_first_only", 0), evidence.get("month_first_only", 0)
    if day and month:
        return None, f"mixed: {day} day-first and {month} month-first date(s)"
    if day:
        return True, f"data: {day} date(s) can only be day-first"
    if month:
        return False, f"data: {month} date(s) can only be month-first"
    if model_choice is not None:
        return model_choice, "model / description (every date is ambiguous)"
    return True, "assumed day-first (every date is ambiguous, no other information)"


def _canonical_spelling(raw_counts: pd.Series, official: str | None) -> str:
    """
    - Input: the raw spellings of one label group with their counts, and the official
      spelling from the model's allowed_values rule (or None)
    - Output: the spelling to use for the whole group
    - Goal: never invent a spelling. Use the official one if given; otherwise the most
      common spelling in the data (trimmed of spaces), ties broken alphabetically so
      the result is the same on every run
    - Example: {"NSW": 100, "nsw": 5, "NSw": 1} -> "NSW";
      {"BRADDON": 47, "Braddon": 36} with official "Braddon" -> "Braddon"
    """
    if official:
        return official
    trimmed = raw_counts.groupby(raw_counts.index.str.strip()).sum()
    best = trimmed.max()
    return sorted(k for k, v in trimmed.items() if v == best)[0]


def standardise_labels(s: pd.Series, allowed: list[str] | None = None) -> tuple[pd.Series, list[dict]]:
    """
    - Input: a category column, and the model's allowed values for it (or None)
    - Output: (the column with one spelling per label group, log of changes)
    - Goal: remove surface differences only: case, spaces, punctuation. Values whose
      letters differ (typos such as "Bradon") are a different group and left alone
    - Example: ["BRADDON", "Braddon", "braddon ", "Bradon"] with allowed ["Braddon"]
      -> ["Braddon", "Braddon", "Braddon", "Bradon"]
    """
    non_null = s.dropna().astype(str)
    if non_null.empty:
        return s, []
    official = {_normalise_label(v): v for v in (allowed or [])}
    counts = non_null.value_counts()
    keys = counts.index.map(_normalise_label)

    mapping, log = {}, []
    for key, group in counts.groupby(keys):
        target = _canonical_spelling(group, official.get(key))
        for raw, n in group.items():
            if raw != target:
                mapping[raw] = target
                log.append({"from": raw, "to": target, "count": int(n),
                            "method": "official spelling" if key in official else "most common spelling"})
    return s.replace(mapping), log


def label_columns(profile: dict, review: Review | None) -> list[str]:
    """
    - Input: the profile and the model's review (None when running without AI)
    - Output: the names of the columns to treat as categories
    - Goal: certain categories always; possible categories only once the model has
      confirmed them
    - Example: suburb (categorical) and agent (potential_categorical, confirmed)
      -> ["suburb", "agent"]
    """
    names = []
    for col in profile["columns"]:
        if col["kind"] == "categorical":
            names.append(col["name"])
        elif col["kind"] == "potential_categorical" and review and review.is_categorical(col["name"]):
            names.append(col["name"])
    return names


def standardise_dataframe(
    df: pd.DataFrame,
    profile: dict,
    review: Review | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    - Input: the dataset, its profile, and the model's review (None without AI)
    - Output: (a standardised copy of the dataset, a log of every change)
    - Goal: apply all certain, goal-independent fixes, choosing the fix from each
      column's kind
    - Example: standardise_dataframe(df, profile, review)
      -> price becomes numeric, listed_date becomes datetime, suburb spellings unified
    """
    out = df.copy()
    log = []
    kinds = {c["name"]: c for c in profile["columns"]}

    for name, col in kinds.items():
        fmt = review.format_for(name) if review else None
        if col["kind"] == "numeric_as_text":
            decimal = fmt.decimal if fmt and fmt.decimal else "."
            out[name], n_failed = parse_numeric_text(out[name], decimal)
            log.append({"column": name, "action": "parse_numeric", "decimal": decimal,
                        "n_unparsed": n_failed})
        elif col["kind"] == "datetime_as_text":
            evidence = col.get("date_order") or _date_order_evidence(out[name].dropna())
            dayfirst, basis = choose_dayfirst(evidence, fmt.dayfirst if fmt else None)
            if dayfirst is None:
                log.append({"column": name, "action": "needs_review",
                            "problem": f"dates left as text, {basis}"})
                continue
            out[name], n_failed = parse_datetime_text(out[name], dayfirst)
            log.append({"column": name, "action": "parse_datetime", "dayfirst": dayfirst,
                        "basis": basis, "n_unparsed": n_failed})

    for name in label_columns(profile, review):
        allowed = review.allowed_values(name) if review else None
        out[name], changes = standardise_labels(out[name], allowed)
        log += [{"column": name, "action": "unify_spelling", **c} for c in changes]

    return out, log