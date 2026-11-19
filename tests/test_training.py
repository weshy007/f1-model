from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from f1_mvp import dataset, evaluation, training
from f1_mvp.cli import main
from f1_mvp.model import normalize_race
from tests.conftest import synthetic_world, write_world

CONFIG = dataset.SplitConfig(train_until=2022, validation=2023, test=2024)
FAST = [
    training.Candidate("baseline: qualifying only", "logreg", {"C": 1.0}, True, ("quali_pct",)),
    training.Candidate("logreg", "logreg", {"C": 0.3}),
    training.Candidate("logreg norm", "logreg", {"C": 0.3}, True),
]


@pytest.fixture(scope="module")
def ds() -> pd.DataFrame:
    return dataset.build_dataset(synthetic_world(n_weekends=50, seed=3, pending_last=True), CONFIG)


@pytest.fixture(scope="module")
def result(ds) -> training.TrainResult:
    return training.run(ds, FAST, n_boot=200)


# --- evaluation ------------------------------------------------------------------------------


def test_normalize_race_sums_and_caps():
    p = normalize_race(np.array([0.9, 0.9, 0.9, 0.6, 0.1, 0.1]), 3.0)
    assert p.sum() == pytest.approx(3.0)
    assert p.max() <= 1.0
    assert set(np.argsort(-p)[:3]) == {0, 1, 2}  # order is preserved
    w = normalize_race(np.array([0.2, 0.2, 0.1]), 1.0)
    assert w.sum() == pytest.approx(1.0) and w[0] == pytest.approx(0.4)


def _race(p_podium, p_win, podium, winner):
    n = len(p_podium)
    return pd.DataFrame({
        "t": 0, "year": 2024, "round": 1, "driver": [f"D{i}" for i in range(n)],
        "p_podium": p_podium, "p_win": p_win, "podium": podium, "winner": winner,
        "race_pos": [1, 2, 3, 4][:n], "race_classified": True, "race_done": True,
        "quali_pos": [2, 1, 3, 4][:n], "grid_pct": [0.0, 0.3, 0.6, 1.0][:n],
        "predicted": [1, 2, 3, np.nan][:n],
    })  # fmt: skip


def test_race_scores_perfect_and_wrong():
    good = evaluation.race_scores(_race([0.99, 0.99, 0.99, 0.01], [0.97, 0.01, 0.01, 0.01], [1, 1, 1, 0], [1, 0, 0, 0]))
    assert good["podium_hits"] == 3 and good["winner_hit"] == 1 and good["exact_positions"] == 3
    assert good["podium_logloss"] < 0.02 and good["winner_logloss"] < 0.05
    bad = evaluation.race_scores(_race([0.01, 0.01, 0.01, 0.99], [0.01, 0.01, 0.01, 0.97], [1, 1, 1, 0], [1, 0, 0, 0]))
    assert bad["podium_logloss"] > 3 and bad["brier"] > good["brier"]


def test_baselines_use_their_order():
    race = _race([0.5] * 4, [0.25] * 4, [1, 1, 1, 0], [1, 0, 0, 0])
    assert evaluation.baseline_scores(race, "quali_pos") == {"podium_hits": 3, "exact_positions": 1, "winner_hit": 0}
    assert evaluation.baseline_scores(race, "grid_pct")["winner_hit"] == 1


def test_bootstrap_interval_contains_mean_and_paired_verdict():
    per_race = pd.DataFrame({"a": np.r_[np.ones(15), np.zeros(5)], "b": np.zeros(20)})
    ci = evaluation.bootstrap(per_race, ["a"], n=500).loc["a"]
    assert ci["mean"] == pytest.approx(0.75)
    assert ci["low"] <= ci["mean"] <= ci["high"]
    assert evaluation.paired_difference(per_race, "a", "b", n=500)["verdict"] == "better"
    assert evaluation.paired_difference(per_race, "b", "a", n=500)["verdict"] == "worse"


# --- training protocol ---------------------------------------------------------------------


def test_selection_uses_validation_only(ds, monkeypatch):
    seen = []
    original = training.evaluate

    def spy(model, train, target):
        seen.append((set(train["split"].astype(str)), set(target["split"].astype(str))))
        return original(model, train, target)

    monkeypatch.setattr(training, "evaluate", spy)
    training.select(ds, FAST)
    assert all(tr == {"train"} and tg == {"validation"} for tr, tg in seen)


def test_run_selects_scores_and_refits(result, ds):
    assert result.candidate.name.startswith(result.selection.index[0])
    assert result.group_steps[0]["step"] == "start"
    assert result.selection["combined_logloss"].is_monotonic_increasing
    assert np.allclose(result.selection["combined_logloss"], result.selection["podium_logloss"] + result.selection["winner_logloss"])
    assert result.test["races"] == ds.loc[ds["split"] == "test", "t"].nunique()
    assert set(result.ablation.index) == {"all", "without practice", "without qualifying", "without sprint", "without form"}
    # final model sees every finished race, never the pending one
    assert result.model.n_train_weekends == ds.loc[ds["race_done"], "t"].nunique()
    assert result.trained_through == (2024, 9)


def test_select_groups_only_drops_when_validation_improves(ds):
    cand = FAST[1]
    kept, steps = training.select_groups(ds, cand, min_gain=float("inf"))
    assert kept == cand and len(steps) == 1  # nothing can save an infinite amount
    reduced, steps = training.select_groups(ds, cand, min_gain=float("-inf"))
    # always dropping: stops when one group is left, and each step strictly reduces the features
    assert len(reduced.features) < len(cand.features)
    assert [s["features"] for s in steps] == sorted((s["features"] for s in steps), reverse=True)
    assert all(step["step"].startswith("drop ") for step in steps[1:])


def test_model_beats_random_on_planted_signal(result):
    hits = result.test["intervals"].loc["podium_hits", "mean"]
    assert hits > 1.5  # random picks find 0.45


def test_save_and_load_artifact(result, tmp_path):
    path = training.save(result, tmp_path, {"sha256": "abc", "split_config": {"test": 2024}})
    model, meta = training.load(path)
    assert meta["trained_through"] == {"year": 2024, "round": 9}
    assert meta["dataset_sha256"] == "abc"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["test"]["races"] == result.test["races"]
    assert {r["metric"] for r in report["test"]["metrics"]} >= {"podium_logloss", "podium_hits"}
    assert model.columns == result.model.columns


def test_format_report(result):
    text = training.format_report(result)
    for heading in ("MODEL SELECTION", "ABLATION", "TEST", "Calibration"):
        assert heading in text


def test_run_requires_all_splits(ds):
    with pytest.raises(ValueError):
        training.run(ds[ds["split"] != "test"], FAST)


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_dataset_train_predict(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(training, "default_candidates", lambda: FAST)
    write_world(synthetic_world(n_weekends=50, seed=3, pending_last=True), tmp_path)
    common = ["--data-dir", str(tmp_path)]
    years = ["--train-until", "2022", "--validation", "2023", "--test", "2024"]
    main([*common, "dataset", *years, "--out", str(tmp_path / "processed")])
    assert (tmp_path / "processed" / "dataset.parquet").exists()
    assert "validation" in capsys.readouterr().out

    models = tmp_path / "models"
    main([*common, "train", *years, "--out", str(models), "--dataset-out", str(tmp_path / "processed"), "--bootstrap", "100"])
    assert "MODEL SELECTION" in capsys.readouterr().out
    assert (models / "podium_model.joblib").exists()

    # the pending race comes after the saved model's cutoff: the saved model is used
    main([*common, "predict", "--model-path", str(models / "podium_model.joblib")])
    assert "saved model" in capsys.readouterr().out
    # a past race was in the saved model's training data: fit on earlier races instead
    main([*common, "predict", "--year", "2023", "--round", "5", "--model-path", str(models / "podium_model.joblib")])
    assert "fitted on the" in capsys.readouterr().out
