from __future__ import annotations

import numpy as np

from f1_mvp.features import FEATURES, build_features
from tests.conftest import synthetic_world


def test_all_features_present_and_bounded(world):
    df = build_features(world)
    assert set(FEATURES) <= set(df.columns)
    for column in ("quali_pct", "grid_pct", "practice_rank", "sprint_pct", "driver_form", "team_form"):
        values = df[column].dropna()
        assert values.between(0, 1).all(), column
    assert df["t"].nunique() == world.groupby(["year", "round"]).ngroups


def test_targets(world):
    df = build_features(world)
    assert (df.groupby("t")["podium"].sum() == 3).all()
    assert (df.groupby("t")["winner"].sum() == 1).all()


def test_form_uses_only_earlier_weekends(world):
    """Changing a weekend's race result must not change any feature of that weekend."""
    base = build_features(world)
    last = world[["year", "round"]].drop_duplicates().iloc[-1]
    changed = world.copy()
    mask = (changed["year"] == last["year"]) & (changed["round"] == last["round"])
    changed.loc[mask, "race_pos"] = changed.loc[mask, "race_pos"].to_numpy()[::-1]
    after = build_features(changed)
    t = base["t"].max()
    a = base[base["t"] == t].set_index("driver")[FEATURES]
    b = after[after["t"] == t].set_index("driver")[FEATURES]
    assert np.allclose(a.to_numpy(float), b.loc[a.index].to_numpy(float), equal_nan=True)


def test_first_weekend_has_no_form(world):
    df = build_features(world)
    assert df.loc[df["t"] == 0, ["driver_form", "team_form", "driver_podium_rate"]].isna().all().all()
    assert df.loc[df["t"] == 1, "driver_form"].notna().all()


def test_sprint_features_only_on_sprint_weekends(world):
    df = build_features(world)
    assert df.loc[df["is_sprint"] == 0, "sprint_pct"].isna().all()
    assert df.loc[df["is_sprint"] == 1, "sprint_pct"].notna().all()


def test_sprint_retirement_counts_as_last(world):
    world = world.copy()
    first = world.index[world["is_sprint"]][0]
    world.loc[first, ["sprint_pos", "sprint_classified"]] = [np.nan, False]
    df = build_features(world)
    row = df[(df["driver"] == world.loc[first, "driver"]) & (df["t"] == 0)]
    assert row["sprint_pct"].iloc[0] == 1.0


def test_pending_race_still_gets_features():
    world = synthetic_world(n_weekends=5, pending_last=True)
    df = build_features(world)
    last = df[df["t"] == df["t"].max()]
    assert not last["race_done"].any()
    assert last["podium"].sum() == 0
    assert last["driver_form"].notna().all()
    assert last["grid_pct"].notna().all()  # falls back to the qualifying order


def test_grid_is_not_a_model_feature():
    """The official grid is unknown before the race: using it would be train/serve skew."""
    assert "grid_pct" not in FEATURES and "grid_penalty" not in FEATURES


def test_team_form_follows_constructor_lineage():
    world = synthetic_world(n_weekends=4)
    renamed = world.copy()
    late = renamed["round"] >= 3
    renamed.loc[late & renamed["team"].eq("Team0"), "team"] = "Red Bull Racing"
    renamed.loc[~late & renamed["team"].eq("Team0"), "team"] = "Red Bull"
    df = build_features(renamed)
    after_rename = df[(df["round"] == 3) & (df["team"] == "Red Bull Racing")]
    assert after_rename["team_form"].notna().all()  # history carried over from "Red Bull"


def test_feature_dtypes(world):
    df = build_features(world)
    assert (df[FEATURES].dtypes == "float32").all()
    assert df["podium"].dtype == "int8"
