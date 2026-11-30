"""Tests for the planner, using a fake model (no API key needed)."""

import json

import pandas as pd
import pytest

from wrangle_agent.agentaus_client import AgentausError
from wrangle_agent.cleaning import apply_steps
from wrangle_agent.planner import default_plan, make_plan
from wrangle_agent.profiler import profile_dataframe


@pytest.fixture
def df():
    return pd.DataFrame({
        "listing_id": list(range(1000, 1030)) + [1000],
        "type": (["House", "Unit"] * 16)[:31],
        "rooms": [3.0, None] * 15 + [3.0],
        "land": [400.0] * 29 + [99999.0, 400.0],
    })


FAKE_PLAN = json.dumps({"steps": [
    {"tool": "fill_group_median", "column": "rooms", "group_by": "type", "reason": "rooms depend on type"},
    {"tool": "outliers_to_missing", "column": "land", "min": 10, "max": 50000, "reason": "99999 is a placeholder"},
    {"tool": "fill_median", "column": "land", "reason": "robust for price prediction"},
    {"tool": "drop_duplicates", "reason": "duplicates would bias the model"},
    {"tool": "fill_median", "column": "listing_id", "reason": "should be ignored"},
]})


def test_plan_from_fake_model_cleans_data(df):
    plan = make_plan(profile_dataframe(df), [], "housing", "predict price",
                     ask=lambda system, user: FAKE_PLAN)
    assert "listing_id" not in [s.column for s in plan.steps]   # IDs are never edited
    out, log = apply_steps(df, plan.steps)
    assert all(entry["status"] == "done" for entry in log)
    assert out.isna().sum().sum() == 0
    assert out["land"].max() == 400


def test_unknown_tool_is_rejected(df):
    bad = json.dumps({"steps": [{"tool": "delete_everything", "reason": "?"}]})
    with pytest.raises(AgentausError):
        make_plan(profile_dataframe(df), [], "", "", ask=lambda system, user: bad)


def test_goal_is_sent_to_the_model(df):
    seen = {}

    def spy(system, user):
        seen["user"] = user
        return json.dumps({"steps": []})

    make_plan(profile_dataframe(df), [], "housing", "detect fraudulent listings", ask=spy)
    assert "detect fraudulent listings" in seen["user"]


def test_default_plan_without_ai(df):
    rules = [{"column": "land", "rule": "between", "min": 10, "max": 50000, "n_violations": 1}]
    plan = default_plan(profile_dataframe(df), rules)
    tools = [(s.tool, s.column) for s in plan.steps]
    assert ("drop_duplicates", None) in tools
    assert ("outliers_to_missing", "land") in tools
    assert ("fill_median", "rooms") in tools