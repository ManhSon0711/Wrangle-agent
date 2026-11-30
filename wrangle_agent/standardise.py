"""Step 5 — Parsing and standardisation.

The first step that changes the data. It only makes fixes that are right
whatever the user's goal:

- numbers stored as text  -> numbers   ("$797,089" -> 797089)
- dates stored as text    -> datetimes ("01/02/2025" -> 2025-02-01)
- inconsistent labels     -> one canonical spelling ("BRADDON", "Bradon" -> "Braddon")

Label matching works in three stages:
1. exact match after normalisation       ("BRADDON " -> "braddon" -> "Braddon")
2. fuzzy match for typos (Jaro-Winkler), auto-merged only when the variant is
   very similar AND rare compared with the canonical value
3. grey-zone cases are sent to Agentaus in one call; anything else is left unchanged

Every change is logged so the user can see exactly what was done.
"""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd
from pydantic import BaseModel
from rapidfuzz.distance import JaroWinkler

from wrangle_agent.quality_assessment import _normalise_label
from wrangle_agent.semantic_review import Rule, _extract_json

AUTO_MERGE_SIMILARITY = 0.95   # at or above: likely a typo
ASK_AI_SIMILARITY = 0.85       # between this and AUTO: grey zone, ask Agentaus
RARE_RATIO = 0.10              # a typo must appear <= 10% as often as the canonical value


class MergeDecision(BaseModel):
    value: str
    merge_into: str | None    # canonical value, or None to keep the value as it is
    reason: str


class MergeDecisions(BaseModel):
    decisions: list[MergeDecision] = []


def parse_numeric_text(s: pd.Series) -> tuple[pd.Series, int]:
    """
    - Input: a column of numbers stored as text
    - Output: (the column as numbers, how many non-missing values could not be parsed)
    - Goal: turn "$797,089" into 797089; values that are not numbers become missing
      and are counted, so the loss is visible in the log
    - Example: ["$797,089", "45%", "call agent"] -> ([797089.0, 45.0, NaN], 1)
    """
    cleaned = s.astype("string").str.replace(r"[,$%\s]", "", regex=True)
    parsed = pd.to_numeric(cleaned, errors="coerce")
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


def _display_form(value: str) -> str:
    """
    - Input: one raw spelling
    - Output: a clean display form: trimmed, trailing punctuation removed,
      Title Case if the value was all upper or all lower case
    - Goal: pick a readable canonical spelling when no rule provides one
    - Example: "BRADDON" -> "Braddon", "belconnen " -> "Belconnen", "Kingston." -> "Kingston"
    """
    value = str(value).strip().rstrip(".,;:")
    if value.isupper() or value.islower():
        value = value.title()
    return value


def _canonical_map(s: pd.Series, allowed: list[str] | None) -> dict[str, str]:
    """
    - Input: a label column, and the allowed values from a rule if Agentaus proposed one
    - Output: {normalised key: canonical spelling}
    - Goal: decide which values are "correct". With a rule, use its list. Without one,
      go from the most common value down: a value becomes canonical unless it looks
      like a more common value already chosen (then it is a possible typo or variant,
      and the matching step decides what to do with it)
    - Example: Braddon x40, Bradon x2, Acton x30 -> {"braddon": "Braddon", "acton": "Acton"}
    """
    if allowed:
        return {_normalise_label(v): v for v in allowed}

    non_null = s.dropna().astype(str)
    keys = non_null.map(_normalise_label)
    groups = sorted(non_null.groupby(keys), key=lambda g: len(g[1]), reverse=True)
    canonical = {}
    for key, raw_values in groups:
        looks_like_existing = any(
            JaroWinkler.similarity(key, k) >= ASK_AI_SIMILARITY for k in canonical
        )
        if not looks_like_existing:
            canonical[key] = _display_form(raw_values.value_counts().index[0])
    return canonical


def standardise_labels(s: pd.Series, allowed: list[str] | None = None) -> tuple[pd.Series, list[dict], list[dict]]:
    """
    - Input: a categorical/text column, and optional allowed values from a rule
    - Output: (standardised column, log of changes, grey-zone cases for Agentaus)
    - Goal: map every spelling variant and typo to one canonical value, safely
    - Example: ["BRADDON", "Bradon", "Braddon", ...] -> all "Braddon";
      log: [{"from": "BRADDON", "to": "Braddon", "method": "exact"},
            {"from": "Bradon", "to": "Braddon", "method": "fuzzy", "similarity": 0.971}]
    """
    canonical = _canonical_map(s, allowed)
    if not canonical:
        return s, [], []

    counts = s.dropna().astype(str).value_counts()
    key_counts = counts.groupby(counts.index.map(_normalise_label)).sum()
    mapping, log, grey_zone = {}, [], []

    for raw, n in counts.items():
        key = _normalise_label(raw)

        # 1. exact match after normalisation
        if key in canonical:
            target = canonical[key]
            if raw != target:
                mapping[raw] = target
                log.append({"from": raw, "to": target, "count": int(n), "method": "exact"})
            continue

        # 2. fuzzy match against the closest canonical key
        best_key = max(canonical, key=lambda k: JaroWinkler.similarity(key, k))
        similarity = round(JaroWinkler.similarity(key, best_key), 3)
        target = canonical[best_key]
        is_rare = key_counts[key] <= RARE_RATIO * key_counts.get(best_key, 0)

        if similarity >= AUTO_MERGE_SIMILARITY and is_rare:
            mapping[raw] = target
            log.append({"from": raw, "to": target, "count": int(n), "method": "fuzzy",
                        "similarity": similarity})
        elif similarity >= ASK_AI_SIMILARITY:
            grey_zone.append({"value": raw, "closest": target, "similarity": similarity,
                              "count": int(n), "closest_count": int(key_counts.get(best_key, 0))})

    return s.replace(mapping), log, grey_zone


MERGE_SYSTEM_PROMPT = """You are a careful data quality expert.
You receive label values from a dataset that look similar to a known canonical value.
For each one, decide whether it is a typo or variant of that canonical value
(merge it) or a genuinely different value (keep it). Use the counts: typos are
usually rare. Use real-world knowledge, e.g. whether both are real place names.

Return ONLY a JSON object, no other text:
{"decisions": [{"value": str, "merge_into": str or null, "reason": str}]}
"merge_into" must be the given canonical value, or null to keep the value.
Keep each reason to one short sentence.
"""


def resolve_grey_zone(cases: list[dict], description: str, ask: Callable[[str, str], str]) -> dict[str, str]:
    """
    - Input: grey-zone cases from all columns (each with its column name), the dataset
      description, and the function that calls the model
    - Output: {(column, value): canonical value} for the values the model chose to merge
    - Goal: one Agentaus call for all uncertain matches. A decision is only accepted
      if it merges into the canonical value that was offered
    - Example: [{"column": "suburb", "value": "Kingstown", "closest": "Kingston", ...}]
      -> {} if the model says Kingstown is a different place
    """
    if not cases:
        return {}
    user = f"Dataset description: {description}\n\nCases:\n{json.dumps(cases)}"
    try:
        decisions = MergeDecisions.model_validate(_extract_json(ask(MERGE_SYSTEM_PROMPT, user)))
    except Exception:
        return {}   # if the reply cannot be used, leave the grey-zone values unchanged

    offered = {c["value"]: (c["column"], c["closest"]) for c in cases}
    accepted = {}
    for d in decisions.decisions:
        if d.value in offered and d.merge_into == offered[d.value][1]:
            accepted[(offered[d.value][0], d.value)] = d.merge_into
    return accepted


def standardise_dataframe(
    df: pd.DataFrame,
    profile: dict,
    rules: list[Rule] | None = None,
    description: str = "",
    ask: Callable[[str, str], str] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    - Input: the dataset, its profile, optional rules from the semantic review, the
      dataset description, and optionally the function that calls Agentaus
    - Output: (a standardised copy of the dataset, a log of every change)
    - Goal: apply all goal-independent fixes, choosing the fix from each column's kind
    - Example: standardise_dataframe(df, profile, review.rules, "Canberra housing", ask_agentaus)
      -> price becomes numeric, listed_date becomes datetime, suburb spellings are merged
    """
    out = df.copy()
    log, grey_zone = [], []
    allowed_by_column = {r.column: r.values for r in (rules or []) if r.rule == "allowed_values"}

    for col in profile["columns"]:
        name, kind = col["name"], col["kind"]
        if kind == "numeric_as_text":
            out[name], n_failed = parse_numeric_text(out[name])
            log.append({"column": name, "action": "parse_numeric", "n_unparsed": n_failed})
        elif kind == "datetime_as_text":
            out[name], n_failed = parse_datetime_text(out[name])
            log.append({"column": name, "action": "parse_datetime", "n_unparsed": n_failed})
        elif kind in ("categorical", "text"):
            out[name], changes, cases = standardise_labels(out[name], allowed_by_column.get(name))
            log += [{"column": name, "action": "merge_label", **c} for c in changes]
            grey_zone += [{"column": name, **c} for c in cases]

    if ask is not None:
        for (name, value), target in resolve_grey_zone(grey_zone, description, ask).items():
            out[name] = out[name].replace({value: target})
            log.append({"column": name, "action": "merge_label", "from": value, "to": target,
                        "method": "agentaus"})
        grey_zone = []

    for case in grey_zone:   # unresolved: left unchanged, but reported
        log.append({"action": "needs_review", **case})
    return out, log