from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_mvp import tracking
from f1_mvp.features import build_features
from f1_mvp.model import PodiumModel
from tests.conftest import synthetic_world

META = {"trained_through": {"year": 2023, "round": 19}}


@pytest.fixture
def world():
    # rounds 2022 1-20, 2023 1-20; 2023 round 20 has not been run yet
    raw = synthetic_world(n_weekends=40, seed=5, pending_last=True)
    df = build_features(raw)
    model = PodiumModel("logreg").fit(df[df["race_done"]])
    return raw, df, model


def test_records_pending_race_once(world, tmp_path):
    _, df, model = world
    ledger = tmp_path / "ledger.csv"
    first = tracking.record(df, model, META, "sha", ledger, datetime(2024, 1, 1, tzinfo=UTC))
    assert [(y, r) for y, r, _ in first] == [(2023, 20)]
    again = tracking.record(df, model, META, "sha", ledger)
    assert again == []  # never recorded twice
    rows = tracking.read_ledger(ledger)
    assert rows["predicted"].notna().sum() == 3
    assert len(rows) == (df["t"] == df["t"].max()).sum()  # every driver of the race


def test_does_not_record_races_the_model_was_trained_on(world, tmp_path):
    _, df, model = world
    assert tracking.record(df, model, {"trained_through": {"year": 2023, "round": 20}}, "sha", tmp_path / "l.csv") == []


def test_scores_recorded_probabilities_after_the_race(world, tmp_path):
    raw, df, model = world
    ledger = tmp_path / "ledger.csv"
    tracking.record(df, model, META, "sha", ledger)
    assert "race not run yet" in tracking.report(df, tracking.read_ledger(ledger))

    # the race is run: fill in a result, rebuild features; the ledger's probabilities are what gets scored
    done = raw.copy()
    last = done["round"].eq(20) & done["year"].eq(2023)
    order = done.loc[last, "quali_pos"].rank(method="first").astype(int)
    done.loc[last, "race_pos"] = order
    done.loc[last, "race_classified"] = True
    done.loc[last, "race_done"] = True
    done.loc[last, "grid_pos"] = order
    df_after = build_features(done)
    recorded = tracking.read_ledger(ledger)
    scored = tracking.scored_races(df_after, recorded)
    assert len(scored) == len(recorded)
    assert scored["p_podium"].tolist() == pytest.approx(recorded.sort_values(["predicted", "p_podium"], ascending=[True, False], na_position="last")["p_podium"].tolist())
    text = tracking.report(df_after, recorded)
    assert "SCORE OVER 1 RACE" in text and "actual podium" in text
