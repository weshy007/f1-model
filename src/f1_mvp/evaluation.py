"""Scoring predicted podiums: per-race metrics, baselines, bootstrap intervals and calibration.

The unit of evaluation is the race, not the driver row: rows within a race are not independent
(exactly three podium places), so averages and confidence intervals are taken over races.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6

METRICS = {
    "podium_logloss": "podium log-loss (lower is better)",
    "winner_logloss": "winner log-loss (lower is better)",
    "brier": "podium Brier score (lower is better)",
    "podium_hits": "podium drivers right (of 3)",
    "exact_positions": "exact positions right (of 3)",
    "winner_hit": "winner right",
}
PROBABILISTIC = ("podium_logloss", "winner_logloss", "brier")


def actual_podium(race: pd.DataFrame) -> list[str]:
    finished = race[race["race_classified"].astype(bool) & race["race_pos"].le(3).fillna(False)]
    return finished.sort_values("race_pos")["driver"].astype(str).tolist()


def hit_scores(predicted: list[str], actual: list[str]) -> dict:
    return {
        "podium_hits": len(set(predicted) & set(actual)),
        "exact_positions": sum(p == a for p, a in zip(predicted, actual, strict=False)),
        "winner_hit": int(bool(predicted) and bool(actual) and predicted[0] == actual[0]),
    }


def race_scores(race: pd.DataFrame) -> dict:
    """Scores for one race with ``p_podium``, ``p_win`` and ``predicted`` (1-3) columns."""
    y = race["podium"].to_numpy(float)
    p = np.clip(race["p_podium"].to_numpy(float), EPS, 1 - EPS)
    win = race["p_win"].to_numpy(float)
    win = np.clip(win / win.sum(), EPS, 1.0)
    winner = race["winner"].to_numpy(bool)
    predicted = race.dropna(subset=["predicted"]).sort_values("predicted")["driver"].astype(str).tolist()
    return {
        "podium_logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "winner_logloss": float(-np.log(win[winner][0])) if winner.any() else np.nan,
        "brier": float(np.mean((p - y) ** 2)),
        **hit_scores(predicted, actual_podium(race)),
    }


def baseline_scores(race: pd.DataFrame, order_column: str) -> dict:
    """Hit scores for "the first three by ``order_column``" (qualifying order, starting grid)."""
    predicted = race.sort_values(order_column)["driver"].astype(str).head(3).tolist()
    return hit_scores(predicted, actual_podium(race))


def score_races(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per race: model scores plus the qualifying-order and starting-grid baselines."""
    rows = []
    for t, race in scored.groupby("t", sort=True):
        if len(actual_podium(race)) < 3:
            continue  # not run, or an incomplete classification
        row = {"t": t, "year": int(race["year"].iloc[0]), "round": int(race["round"].iloc[0])}
        row.update(race_scores(race))
        row.update({f"quali_{k}": v for k, v in baseline_scores(race, "quali_pos").items()})
        row.update({f"grid_{k}": v for k, v in baseline_scores(race, "grid_pct").items()})
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap(per_race: pd.DataFrame, columns: list[str], n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean and 95% percentile interval of each column, resampling races with replacement."""
    rng = np.random.default_rng(seed)
    values = per_race[columns].to_numpy(float)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = np.nanmean(values[idx], axis=1)
    lo, hi = np.nanpercentile(means, [2.5, 97.5], axis=0)
    return pd.DataFrame({"mean": np.nanmean(values, axis=0), "low": lo, "high": hi}, index=columns)


def paired_difference(per_race: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0) -> dict:
    """Mean of ``a - b`` over races with a bootstrap 95% interval; 'real' if it excludes zero."""
    diff = (per_race[a] - per_race[b]).to_frame("d")
    row = bootstrap(diff, ["d"], n, seed).loc["d"]
    verdict = "better" if row["low"] > 0 else ("worse" if row["high"] < 0 else "within noise")
    return {"mean": float(row["mean"]), "low": float(row["low"]), "high": float(row["high"]), "verdict": verdict}


def calibration(scored: pd.DataFrame, bins=(0, 0.05, 0.15, 0.3, 0.5, 0.7, 1.0)) -> pd.DataFrame:
    """Predicted podium chance against how often it happened, by probability bin."""
    done = scored[scored["race_done"]]
    cut = pd.cut(done["p_podium"], bins=list(bins), include_lowest=True)
    table = done.groupby(cut, observed=True).agg(
        drivers=("podium", "size"), predicted=("p_podium", "mean"), observed=("podium", "mean")
    )
    return table
