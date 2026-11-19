from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_mvp import data, schema
from tests.conftest import synthetic_world, write_world


def test_coerce_types(world):
    df = schema.coerce(world)
    assert df["race_pos"].dtype == "Int8"
    assert df["fp1_best"].dtype == "float32"
    assert df["driver"].dtype == "string"
    assert df["race_done"].dtype == bool
    assert df["year"].dtype == "int16"
    assert pd.api.types.is_datetime64_any_dtype(df["event_date"])
    assert df.loc[~df["race_classified"], "race_pos"].isna().all()  # a retirement is <NA>, not NaN.0


@pytest.mark.parametrize(
    ("name", "lineage"),
    [("Red Bull Racing", "red_bull"), ("Red Bull", "red_bull"), ("Alpine F1 Team", "alpine"),
     ("AlphaTauri", "racing_bulls"), ("RB F1 Team", "racing_bulls"), ("Alfa Romeo", "sauber"),
     ("Kick Sauber", "sauber"), ("Audi", "sauber"), ("Some New Team", "some_new_team")],
)  # fmt: skip
def test_constructor_lineage(name, lineage):
    assert schema.constructor_id(name) == lineage


def test_validate_accepts_clean_data(world):
    schema.validate(schema.coerce(world))


def _broken(world, mutate):
    df = world.copy()
    mutate(df)
    with pytest.raises(schema.DataValidationError) as error:
        schema.validate(schema.coerce(df))
    return str(error.value)


def test_validate_rejects_duplicate_driver(world):
    def mutate(d):
        d.loc[1, "driver"] = d.loc[0, "driver"]

    assert "duplicate" in _broken(world, mutate)


def test_validate_rejects_repeated_race_position(world):
    def mutate(d):
        first = d.index[d["race_classified"]][:2]
        d.loc[first, "race_pos"] = 1

    assert "race_pos repeats" in _broken(world, mutate)


def test_validate_rejects_negative_gap(world):
    assert "negative" in _broken(world, lambda d: d.__setitem__("fp1_best", -d["fp1_best"].fillna(0) - 1))


def test_coerce_rejects_fractional_position(world):
    world = world.copy()
    world.loc[0, "race_pos"] = 1.5
    with pytest.raises(schema.DataValidationError):
        schema.coerce(world)


def test_resequence_breaks_ties_with_tiebreaks():
    pos = pd.Series([1, 2, 2, 4], index=list("ABCD"), dtype=float)
    grid = pd.Series([1, 20, 3, 4], index=list("ABCD"), dtype=float)
    assert data.resequence(pos, grid).tolist() == [1, 3, 2, 4]


def test_load_repairs_duplicate_quali_positions(tmp_path):
    world = synthetic_world(n_weekends=2)
    first = world.index[(world["year"] == 2022) & (world["round"] == 1)]
    a, b = first[0], first[1]
    world.loc[b, "quali_pos"] = world.loc[a, "quali_pos"]  # the source left two drivers on one position
    world.loc[b, "grid_pos"] = 20
    write_world(world, tmp_path)
    loaded = data.load_weekends(tmp_path)
    weekend = loaded[(loaded["year"] == 2022) & (loaded["round"] == 1)]
    assert sorted(weekend["quali_pos"].tolist()) == list(range(1, 21))
    assert np.isfinite(weekend["quali_pos"].astype(float)).all()
