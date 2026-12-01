"""Step 7 — Planner.

Agentaus chooses which cleaning tools to apply, based on the data's remaining
problems and the user's goal. Python then runs the plan (see cleaning.py).

The planner sees the profile of the standardised data, the remaining rule
violations, the dataset description and the goal, never the raw rows. Its reply
is validated with pydantic, and steps are checked again before they run.

Without AI (--no-ai), default_plan() builds a simple goal-agnostic plan instead.
"""

from __future__ import annotations

import json
from typing import Callable

from pydantic import BaseModel, ValidationError

from wrangle_agent.agentaus_client import AgentausError, ask_agentaus
from wrangle_agent.cleaning import Step
from wrangle_agent.semantic_review import _extract_json


class Plan(BaseModel):
    steps: list[Step] = []


TOOL_GUIDE = """Available tools (use only these names):
Duplicates:
- drop_duplicates: keep the first copy of each record. Optional id_column: rows sharing that ID are duplicates.
- keep_latest: keep the newest record per ID. Needs id_column and date_column.
Outliers / rule violations (numeric column; min/max = valid range, else IQR fences are used):
- outliers_to_missing: set out-of-range values to missing (use for impossible values or placeholders), then fill them.
- drop_outlier_rows: remove rows with out-of-range values.
- cap_outliers: clip values to the range (keeps extreme but real values, limits their influence).
- leave outliers alone (add no step) when they are what the analysis is looking for, e.g. fraud detection.
Missing values:
- drop_missing_rows: remove rows where the column is missing.
- fill_median: numeric, robust to skew. fill_mean: numeric, roughly symmetric data.
- fill_mode: most common value, for categories.
- fill_group_median: numeric, median within each group of group_by (a categorical column).
"""

SYSTEM_PROMPT = f"""You are a careful data cleaning expert.
You receive a JSON profile of a dataset (never the raw rows), the validation rules it
still breaks, a short description of the data, and the user's goal. Choose the cleaning
steps that best serve that goal.

{TOOL_GUIDE}
Return ONLY a JSON object, no other text, with this exact shape:
{{"steps": [{{"tool": str, "column": str or null, "id_column": str or null,
             "date_column": str or null, "group_by": str or null,
             "min": number or null, "max": number or null, "reason": str}}]}}

Guidelines:
- Fix outliers before filling missing values in the same column, so fills are not distorted.
- When a rule gives a valid range for a column, pass it as min/max to outlier tools.
- Use the profile's "missing_patterns" and "correlations" as evidence when filling:
  if a column's missingness depends significantly on a category, or a category is
  strongly related to the column (eta), prefer fill_group_median with that category
  as group_by; if columns are usually missing together in the same rows, consider
  drop_missing_rows. Cite the evidence in the reason.
- Do not modify identifier columns.
- The description and goal may be detailed. Follow any facts and constraints they state
  (e.g. codes used for missing values, rows that must not be dropped).
- If the goal names a target column to predict, never fill or alter that column:
  use drop_missing_rows for it instead, since filled targets would corrupt the model.
- Only use column names that appear in the profile. Add no step for columns that need none.
- Each reason must explain the choice in terms of the user's goal, in one short sentence.
"""


def build_plan_prompt(profile: dict, rule_results: list[dict], description: str, goal: str) -> str:
    """
    - Input: profile of the standardised data, rule-check results, description, goal
    - Output: the user prompt as one text block
    - Goal: give the planner the remaining problems (missing values, outliers,
      duplicates, rule violations) and the purpose that decides how to fix them
    - Example: build_plan_prompt(profile, rules_after, "Canberra housing", "predict price")
    """
    broken = [
        {k: r[k] for k in ("column", "rule", "min", "max", "n_violations", "examples") if k in r}
        for r in rule_results if r["n_violations"]
    ]
    return (
        f"Dataset description: {description}\n"
        f"Goal: {goal}\n\n"
        f"Profile:\n{json.dumps(profile, default=str)}\n\n"
        f"Rules still broken:\n{json.dumps(broken, default=str)}"
    )


def make_plan(
    profile: dict,
    rule_results: list[dict],
    description: str,
    goal: str,
    ask: Callable[[str, str], str] = ask_agentaus,
) -> Plan:
    """
    - Input: profile, rule results, description, goal; `ask` calls the model
      (replaceable by a fake one in tests)
    - Output: a validated Plan (a list of cleaning Steps, each with a reason)
    - Goal: the single Agentaus call that decides how to clean the data for this goal
    - Example: make_plan(profile, rules_after, "Canberra housing", "predict house price")
      -> Plan(steps=[Step(tool="drop_duplicates", ...), Step(tool="fill_group_median", ...)])
    """
    reply = ask(SYSTEM_PROMPT, build_plan_prompt(profile, rule_results, description, goal))
    try:
        plan = Plan.model_validate(_extract_json(reply))
    except (ValueError, ValidationError) as exc:
        raise AgentausError(f"Planner reply did not match the expected format: {exc}") from exc

    id_columns = {c["name"] for c in profile["columns"] if c["kind"] == "potential_id"}
    plan.steps = [s for s in plan.steps if s.column not in id_columns]   # never edit IDs
    return plan


def default_plan(profile: dict, rule_results: list[dict]) -> Plan:
    """
    - Input: profile of the standardised data and rule-check results (may be empty)
    - Output: a simple goal-agnostic Plan
    - Goal: a sensible fallback without AI: remove exact duplicates, turn values that
      break a range rule into missing values, then fill numbers with the median
      (robust to skew) and categories with the mode
    - Example: default_plan(profile, []) -> drop_duplicates + fill_median for each
      numeric column with missing values
    """
    steps = []
    if profile["n_duplicate_rows"]:
        steps.append(Step(tool="drop_duplicates", reason="exact duplicate rows"))

    for r in rule_results:
        if r["rule"] == "between" and r["n_violations"]:
            steps.append(Step(tool="outliers_to_missing", column=r["column"], min=r.get("min"),
                              max=r.get("max"), reason="values outside the valid range"))

    range_fixed = {s.column for s in steps if s.tool == "outliers_to_missing"}
    for col in profile["columns"]:
        if col["missing_pct"] == 0 and col["name"] not in range_fixed:
            continue
        if col["kind"] == "numeric":
            steps.append(Step(tool="fill_median", column=col["name"], reason="median is robust to skew"))
        elif col["kind"] == "categorical":
            steps.append(Step(tool="fill_mode", column=col["name"], reason="most common category"))
    return Plan(steps=steps)