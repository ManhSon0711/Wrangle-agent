"""Step 3 — Semantic review with Agentaus.

Python measures, AI interprets. This step sends the profile and quality
report (never the raw rows) plus the user's description and goal to
Agentaus, and asks for the judgements that need context:

1. Which potential_id columns really are identifiers
2. Validation rules for each column (e.g. bedrooms between 0 and 10)

The reply is validated with pydantic before it is used, because a model
can return malformed JSON or mention columns that do not exist.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Literal

from pydantic import BaseModel, ValidationError

from wrangle_agent.agentaus_client import AgentausError, ask_agentaus


class IdDecision(BaseModel):
    column: str
    is_id: bool
    reason: str


class Rule(BaseModel):
    column: str
    rule: Literal["between", "allowed_values", "not_null"]
    min: float | None = None
    max: float | None = None
    values: list[str] | None = None
    reason: str


class Review(BaseModel):
    id_columns: list[IdDecision] = []
    rules: list[Rule] = []


SYSTEM_PROMPT = """You are a careful data quality expert.
You receive a JSON profile and quality report of a dataset (never the raw rows),
a short description of the data, and the user's goal.

Return ONLY a JSON object, no other text, with this exact shape:
{
  "id_columns": [{"column": str, "is_id": bool, "reason": str}],
  "rules": [{"column": str, "rule": "between" | "allowed_values" | "not_null",
             "min": number or null, "max": number or null,
             "values": [str] or null, "reason": str}]
}

Guidelines:
- id_columns: decide for every column whose kind is "potential_id". Use the column
  name, sample values, id_evidence and the description. Highly varied measurements
  such as salary or price are NOT identifiers.
- rules: propose realistic validity rules based on what each column means.
  Use "between" for plausible numeric ranges (works for numbers stored as text too),
  "allowed_values" for categories with a known fixed set, "not_null" for fields
  that must always be present. Only use column names that appear in the profile.
- The description may be detailed. When it states facts about the data (what a row
  represents, units, valid ranges, codes used for missing values such as 99999),
  follow them over your own assumptions, and mention them in the reason.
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
        f"Profile:\n{json.dumps(profile)}\n\n"
        f"Quality report:\n{json.dumps(quality)}"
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


def parse_review(text: str, valid_columns: set[str]) -> Review:
    """
    - Input: the model's raw reply and the dataset's real column names
    - Output: a validated Review
    - Goal: never trust the model blindly. Check the JSON shape with pydantic and
      drop anything that refers to a column that does not exist
    - Example: a rule for "bathrooms" when the data has no such column -> dropped
    """
    try:
        review = Review.model_validate(_extract_json(text))
    except (ValueError, ValidationError) as exc:
        raise AgentausError(f"Model reply did not match the expected format: {exc}") from exc

    review.id_columns = [d for d in review.id_columns if d.column in valid_columns]
    review.rules = [r for r in review.rules if r.column in valid_columns]
    return review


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
    - Output: a validated Review (identifier decisions + validation rules)
    - Goal: the single Agentaus call of this step
    - Example: review_with_agentaus(profile, quality, "Canberra housing", "predict price")
      -> Review(id_columns=[IdDecision(column="listing_id", is_id=True, ...)], rules=[...])
    """
    reply = ask(SYSTEM_PROMPT, build_prompt(profile, quality, description, goal))
    return parse_review(reply, {c["name"] for c in profile["columns"]})