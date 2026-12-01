"""Tests for the multiple-column parts of the profiler."""

import numpy as np
import pandas as pd

from wrangle_agent.profiler import profile_dataframe


def _people(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "person_id": np.arange(n),
        "type": rng.choice(["House", "Unit"], n),
        "rooms": rng.integers(1, 5, n).astype(float),
    })
    df["land"] = np.where(df["type"] == "House", 600.0, 100.0) + rng.normal(0, 20, n)
    df["price"] = [f"${int(v):,}" for v in df["land"] * 1000 + rng.normal(0, 5000, n)]
    return df, rng


def test_missing_pattern_table_and_co_missing():
    df, _ = _people()
    df.loc[:49, ["rooms", "land"]] = np.nan            # missing together in 50 rows
    patterns = profile_dataframe(df)["missing_patterns"]
    assert patterns["complete_rows"] == 350
    assert patterns["patterns"][0] == {"missing": ["rooms", "land"], "n_rows": 50, "pct": 12.5}
    assert patterns["co_missing"][0]["columns"] == ["rooms", "land"]


def test_missing_more_often_in_one_group_is_significant():
    df, rng = _people()
    df.loc[(df["type"] == "Unit") & (rng.random(len(df)) < 0.4), "rooms"] = np.nan
    by_group = profile_dataframe(df)["missing_patterns"]["missing_by_group"]
    rooms_by_type = next(r for r in by_group if r["column"] == "rooms" and r["group_by"] == "type")
    assert rooms_by_type["significant"]
    assert rooms_by_type["pct_by_group"]["House"] == 0.0


def test_random_missing_is_not_significant():
    df, rng = _people()
    df.loc[rng.random(len(df)) < 0.1, "rooms"] = np.nan
    by_group = profile_dataframe(df)["missing_patterns"]["missing_by_group"]
    assert not any(r["significant"] for r in by_group)


def test_correlations_cover_all_column_types():
    df, _ = _people()
    pairs = profile_dataframe(df)["correlations"]
    found = {(tuple(p["columns"]), p["measure"]) for p in pairs}
    assert (("land", "price"), "spearman") in found         # price parsed from "$600,123"
    assert (("type", "land"), "eta") in found
    assert not any("person_id" in p["columns"] for p in pairs)   # IDs are left out
    assert not any("rooms" in p["columns"] for p in pairs)       # random column: no relation


def test_cramers_v_for_two_categories():
    df = pd.DataFrame({"suburb": ["Acton", "Braddon"] * 30,
                       "type": ["House", "Unit"] * 30})
    pairs = profile_dataframe(df)["correlations"]
    assert pairs[0]["measure"] == "cramers_v" and pairs[0]["value"] == 1.0