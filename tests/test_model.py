from __future__ import annotations

import pandas as pd
import pytest

from f1_mvp.features import build_features
from f1_mvp.model import MODEL_KINDS, PodiumModel, backtest, make_classifier, rank_podium, score, summarize
from tests.conftest import synthetic_world


def test_score():
    assert score(["A", "B", "C"], ["A", "B", "C"]) == {"podium_hits": 3, "exact_positions": 3, "winner_hit": 1, "perfect": 1}
    assert score(["A", "B", "C"], ["B", "A", "D"]) == {"podium_hits": 2, "exact_positions": 0, "winner_hit": 0, "perfect": 0}


def test_rank_podium_picks_three_by_podium_and_orders_by_win():
    weekend = pd.DataFrame(
        {"driver": list("ABCDE"), "p_podium": [0.9, 0.8, 0.7, 0.1, 0.2], "p_win": [0.2, 0.5, 0.1, 0.0, 0.0], "quali_pct": [0, 0.25, 0.5, 0.75, 1]}
    )
    ranked = rank_podium(weekend)
    assert ranked.dropna(subset=["predicted"])["driver"].tolist() == ["B", "A", "C"]
    assert ranked["predicted"].notna().sum() == 3


def test_unknown_model_kind():
    with pytest.raises(ValueError):
        make_classifier("nope")


def test_predict_requires_fit(world):
    with pytest.raises(RuntimeError):
        PodiumModel().predict(build_features(world))


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_model_learns_planted_signal(kind):
    df = build_features(synthetic_world(n_weekends=40, seed=1))
    results = backtest(df, kind=kind, min_train_weekends=15)
    assert len(results) == 25
    # picking 3 of 20 at random finds 0.45 podium drivers on average
    assert results["model_podium_hits"].mean() >= 1.5
    assert results["brier"].mean() < 0.1
    table = summarize(results)
    assert list(table.columns) == ["model", "starting grid"]


def test_backtest_never_trains_on_the_predicted_weekend(monkeypatch):
    df = build_features(synthetic_world(n_weekends=14))
    seen = []
    original = PodiumModel.fit

    def spy(self, train):
        seen.append(train["t"].max())
        return original(self, train)

    monkeypatch.setattr(PodiumModel, "fit", spy)
    results = backtest(df, min_train_weekends=10)
    assert [t - 1 for t in results["t"]] == seen


def test_predicts_a_weekend_whose_race_is_pending():
    df = build_features(synthetic_world(n_weekends=20, pending_last=True))
    last = df["t"].max()
    model = PodiumModel().fit(df[df["t"] < last])
    ranked = model.predict(df[df["t"] == last])
    assert ranked["predicted"].notna().sum() == 3
    assert ranked["p_podium"].between(0, 1).all()
    assert model.n_train_weekends == 19


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_feature_missing_from_all_training_races(kind):
    """Sprint Qualifying did not exist in 2022: a column with no data at all must not break training."""
    df = build_features(synthetic_world(n_weekends=15))
    df.loc[df["t"] < 14, "sq_rank"] = float("nan")
    model = PodiumModel(kind).fit(df[df["t"] < 14])
    assert "sq_rank" not in model.columns
    assert model.predict(df[df["t"] == 14])["predicted"].notna().sum() == 3
