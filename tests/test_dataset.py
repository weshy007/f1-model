from __future__ import annotations

import json

import pandas as pd
import pytest

from f1_mvp import dataset
from f1_mvp.features import FEATURES
from tests.conftest import synthetic_world

CONFIG = dataset.SplitConfig(train_until=2022, validation=2023, test=2024)


@pytest.fixture
def ds() -> pd.DataFrame:
    # 50 weekends: 2022 rounds 1-20, 2023 rounds 1-20, 2024 rounds 1-10 (last one not run yet)
    return dataset.build_dataset(synthetic_world(n_weekends=50, pending_last=True), CONFIG)


def test_splits_by_season(ds):
    seasons = ds.groupby("split", observed=True)["year"].unique().map(sorted).to_dict()
    assert seasons == {"train": [2022], "validation": [2023], "test": [2024], "inference": [2024]}
    assert ds.loc[ds["split"] == "inference", "round"].unique().tolist() == [10]


def test_no_race_in_two_splits_and_time_order(ds):
    assert (ds.groupby("t")["split"].nunique() == 1).all()
    assert ds.loc[ds["split"] == "train", "t"].max() < ds.loc[ds["split"] == "validation", "t"].min()
    assert ds.loc[ds["split"] == "validation", "t"].max() < ds.loc[ds["split"] == "test", "t"].min()


def test_dtypes(ds):
    assert (ds[FEATURES].dtypes == "float32").all()
    assert ds["driver"].dtype == "category" and ds["constructor"].dtype == "category"
    assert ds["race_pos"].dtype == "Int8"
    assert ds["podium"].dtype == "int8"
    assert ds["split"].dtype == "category"


def test_check_splits_rejects_leaky_split(ds):
    broken = ds.copy()
    first_val = broken.index[broken["split"] == "validation"][0]
    broken.loc[first_val, "split"] = "train"  # one driver of a validation race moved into training
    with pytest.raises(AssertionError):
        dataset.check_splits(broken)


def test_split_config_must_be_in_time_order():
    with pytest.raises(ValueError):
        dataset.SplitConfig(train_until=2024, validation=2023, test=2025)


def test_save_and_load_roundtrip(ds, tmp_path):
    path = dataset.save(ds, CONFIG, tmp_path)
    loaded = dataset.load(path)
    pd.testing.assert_frame_equal(loaded, ds, check_categorical=False)
    card = json.loads((tmp_path / "dataset_card.json").read_text())
    assert card["splits"]["train"]["races"] == 20
    assert card["splits"]["test"]["races"] == 9
    assert len(card["sha256"]) == 64
    assert set(card["feature_groups"]) == {"practice", "qualifying", "sprint", "form"}
