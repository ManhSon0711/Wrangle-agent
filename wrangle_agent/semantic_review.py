"""Step 3 — Semantic review with Agentaus.

Python measures, AI interprets. This step sends the profile and quality
report (never the raw rows) plus the user's description and goal to
Agentaus, and asks in one call for the judgements that need context:

1. Which potential_id columns really are identifiers
2. Which potential_categorical columns really are categories
3. Validation rules for each column (e.g. bedrooms between 0 and 10)
4. Formats that the data cannot settle on its own: day-first or month-first
   dates when every date is ambiguous, and the decimal separator
5. For each category column, how to look for typos: a blocking method and a
   string comparison method suited to what the column contains

The reply is validated with pydantic before it is used, because a model can
return malformed JSON or mention columns that do not exist. Each section and
each item is checked on its own, so one bad item does not discard the rest.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Literal

from pydantic import BaseModel, ValidationError

from wrangle_agent.agentaus_client import AgentausError, ask_agentaus

Blocking = Literal["none", "first_letter", "soundex", "metaphone"]
Comparison = Literal["exact_only", "jaccard", "dice", "edit_distance", "bag_distance", "jaro", "jaro_winkler"]


class IdDecision(BaseModel):
    column: str
    is_id: bool
    reason: str


class CategoricalDecision(BaseModel):
    column: str
    is_categorical: bool
    reason: str


class Rule(BaseModel):
    column: str
    rule: Literal["between", "allowed_values", "not_null"]
    min: float | None = None
    max: float | None = None
    values: list[str] | None = None
    reason: str


class ColumnFormat(BaseModel):
    column: str
    dayfirst: bool | None = None                # for dates: True = day/month/year
    decimal: Literal[".", ","] | None = None    # for numbers stored as text
    reason: str = ""


class Matching(BaseModel):
    column: str
    blocking: Blocking = "none"
    comparison: Comparison = "jaro_winkler"
    reason: str = ""


class Review(BaseModel):
    id_columns: list[IdDecision] = []
    categorical_columns: list[CategoricalDecision] = []
    rules: list[Rule] = []
    formats: list[ColumnFormat] = []
    matching: list[Matching] = []
    skipped: list[str] = []   # items in the reply that were invalid and ignored

    def is_categorical(self, column: str) -> bool:
        return any(d.column == column and d.is_categorical for d in self.categorical_columns)

    def format_for(self, column: str) -> ColumnFormat | None:
        return next((f for f in self.formats if f.column == column), None)

    def matching_for(self, column: str) -> Matching | None:
        return next((m for m in self.matching if m.column == column), None)

    def allowed_values(self, column: str) -> list[str] | None:
        rule = next((r for r in self.rules if r.column == column and r.rule == "allowed_values"), None)
        return rule.values if rule else None


SYSTEM_PROMPT = """You are a careful data quality expert.
You receive a JSON profile and quality report of a dataset (never the raw rows),
a description of the data, and the user's goal.

Return ONLY a JSON object, no other text, with this exact shape:
{
  "id_columns": [{"column": str, "is_id": bool, "reason": str}],
  "categorical_columns": [{"column": str, "is_categorical": bool, "reason": str}],
  "rules": [{"column": str, "rule": "between" | "allowed_values" | "not_null",
             "min": number or null, "max": number or null,
             "values": [str] or null, "reason": str}],
  "formats": [{"column": str, "dayfirst": bool or null, "decimal": "." or "," or null,
               "reason": str}],
  "matching": [{"column": str,
                "blocking": "none" | "first_letter" | "soundex" | "metaphone",
                "comparison": "exact_only" | "jaccard" | "dice" | "edit_distance" |
                              "bag_distance" | "jaro" | "jaro_winkler",
                "reason": str}]
}

Guidelines:
- id_columns: decide for every column whose kind is "potential_id". Use the column
  name, sample values, id_evidence and the description. Highly varied measurements
  such as salary or price are NOT identifiers.
- categorical_columns: decide for every column whose kind is "potential_categorical",
  using its name, sample values and categorical_evidence. Short labels that repeat
  (suburbs, product types) are categories; free text (comments, descriptions) is not.
- rules: propose realistic validity rules based on what each column means.
  Use "between" for plausible numeric ranges (works for numbers stored as text too),
  "allowed_values" for categories with a known fixed set (write each value in its
  correct official spelling, e.g. "NSW", "Braddon"), "not_null" for fields that must
  always be present. Only use column names that appear in the profile.
- formats: only for columns whose kind is "datetime_as_text" or "numeric_as_text".
  For dates, the profile gives "date_order" evidence; set dayfirst only if the
  description says the order, or every date is ambiguous and the context suggests
  one (e.g. Australian data -> day first). Leave it null otherwise. For numbers,
  set decimal to "," only for European-style numbers such as 1.234,56.
- matching: for every categorical or potential_categorical column, choose how to
  look for typos. comparison: "jaro_winkler" or "jaro" for short names (people,
  places), "edit_distance" for longer strings with occasional typos, "bag_distance"
  as a fast approximation of edit distance, "jaccard" or "dice" (on character
  bigrams) for multi-word values where word order may vary, and "exact_only" for
  codes where one different character means a different value (postcodes, product
  codes, licence numbers). blocking: "soundex" or "metaphone" for English names,
  "first_letter" as a simple default, "none" when in doubt.
- The description may be detailed. When it states facts about the data (what a row
  represents, units, valid ranges, codes used for missing values such as 99999, date
  formats), follow them over your own assumptions, and mention them in the reason.
- Keep each reason to one short sentence.
"""


def build_prompt(profile: dict, quality: dict, description: str, goal: str) -> str:
    """
    - Input: profile (step 1), quality report (step 2), the user's description and goal
    - Output: the user prompt as one text block
    - Goal: give the model everything it needs to interpret the columns, in compact JSON
    - Example: build_prompt(profile, quality, "Canberra housing listings", "predict price")
      -> "Dataset description: Canberra housing listings\\nGoal: predict price\\n..."
    """
    return (
        f"Dataset description: {description}\n"
        f"Goal: {goal}\n\n"
        f"Profile:\n{json.dumps(profile, default=str)}\n\n"
        f"Quality report:\n{json.dumps(quality, default=str)}"
    )


def _extract_json(text: str) -> dict:
    """
    - Input: the model's raw reply
    - Output: the JSON object inside it, as a dict
    - Goal: tolerate replies wrapped in ```json fences or with extra words around them
    - Example: 'Sure! ```json {"rules": []} ```' -> {"rules": []}
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)   # from the first { to the last }
    if not match:
        raise ValueError("no JSON object found in the model reply")
    return json.loads(match.group(0))


SECTIONS = {
    "id_columns": IdDecision,
    "categorical_columns": CategoricalDecision,
    "rules": Rule,
    "formats": ColumnFormat,
    "matching": Matching,
}


def parse_review(text: str, valid_columns: set[str]) -> Review:
    """
    - Input: the model's raw reply and the dataset's real column names
    - Output: a validated Review
    - Goal: never trust the model blindly. Each item of each section is checked with
      pydantic on its own: invalid items and items about columns that do not exist
      are dropped and listed in review.skipped, while the valid items are kept
    - Example: a rule of type "magic", or a rule for "bathrooms" when the data has no
      such column -> dropped, the other rules kept
    """
    try:
        data = _extract_json(text)
    except ValueError as exc:
        raise AgentausError(f"Model reply did not contain valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AgentausError("Model reply was not a JSON object")

    review, skipped = {}, []
    for section, model in SECTIONS.items():
        items = data.get(section) or []
        if not isinstance(items, list):
            skipped.append(f"{section}: not a list")
            items = []
        kept = []
        for item in items:
            try:
                parsed = model.model_validate(item)
            except ValidationError as exc:
                skipped.append(f"{section}: invalid item {item!r} ({exc.error_count()} error(s))")
                continue
            if parsed.column not in valid_columns:
                skipped.append(f"{section}: unknown column '{parsed.column}'")
                continue
            kept.append(parsed)
        review[section] = kept
    return Review(**review, skipped=skipped)


def review_with_agentaus(
    profile: dict,
    quality: dict,
    description: str,
    goal: str,
    ask: Callable[[str, str], str] = ask_agentaus,
) -> Review:
    """
    - Input: profile, quality report, description, goal; `ask` is the function that
      calls the model (replaceable by a fake one in tests, so tests need no API key)
    - Output: a validated Review (IDs, categories, rules, formats, typo-matching methods)
    - Goal: the single Agentaus call of this step
    - Example: review_with_agentaus(profile, quality, "Canberra housing", "predict price")
      -> Review(id_columns=[IdDecision(column="listing_id", is_id=True, ...)], rules=[...])
    """
    reply = ask(SYSTEM_PROMPT, build_prompt(profile, quality, description, goal))
    return parse_review(reply, {c["name"] for c in profile["columns"]})