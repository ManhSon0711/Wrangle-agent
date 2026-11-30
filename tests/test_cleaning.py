"""Tests for the cleaning toolbox."""

import pandas as pd
import pytest

from wrangle_agent.cleaning import Step, apply_steps


@pytest.fixture
def df():
    return pd.DataFrame({
        "id": [1, 2, 2, 3, 4, 5],
        "type": ["House", "Unit", "Unit", "House", "Unit", "House"],
        "rooms": [4.0, 2.0, 2.0, None, None, 5.0],
        "land": [400.0, 300.0, 300.0, 99999.0, 350.0, 500.0],
        "listed": ["01/01/2025", "01/02/2025", "01/02/2025", "01/03/2025", "01/04/2025", "01/05/2025"],
    })


def test_steps_run_in_stage_order(df):
    steps = [Step(tool="fill_median", column="land"),
             Step(tool="outliers_to_missing", column="land", min=10, max=50000),
             Step(tool="drop_duplicates")]
    out, log = apply_steps(df, steps)
    assert [entry["tool"] for entry in log] == ["drop_duplicates", "outliers_to_missing", "fill_median"]
    assert len(out) == 5
    assert out["land"].max() < 99999                 # outlier removed before filling
    assert out["land"].isna().sum() == 0


def test_fill_group_median_uses_each_group(df):
    out, log = apply_steps(df, [Step(tool="fill_group_median", column="rooms", group_by="type")])
    assert out.loc[3, "rooms"] == 4.5                # House median of 4 and 5
    assert out.loc[4, "rooms"] == 2.0                # Unit median
    assert log[0]["values_filled"] == 2


def test_cap_outliers_clips_to_range(df):
    out, _ = apply_steps(df, [Step(tool="cap_outliers", column="land", min=10, max=50000)])
    assert out["land"].max() == 50000


def test_keep_latest_keeps_newest_record():
    df = pd.DataFrame({"id": [7, 7, 8], "suburb": ["Acton", "Braddon", "Kingston"],
                       "updated": ["01/01/2025", "01/06/2025", "01/03/2025"]})
    out, _ = apply_steps(df, [Step(tool="keep_latest", id_column="id", date_column="updated")])
    assert out.loc[out["id"] == 7, "suburb"].item() == "Braddon"


def test_bad_steps_are_skipped_not_crashing(df):
    steps = [Step(tool="fill_median", column="type"),      # text column
             Step(tool="fill_median", column="bathrooms"),  # unknown column
             Step(tool="keep_latest", id_column="id")]       # missing date_column
    out, log = apply_steps(df, steps)
    assert [entry["status"] for entry in log] == ["skipped"] * 3
    assert out.equals(df.reset_index(drop=True))