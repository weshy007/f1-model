"""The podium model: P(top 3) and P(win) per driver, and the walk-forward backtest.

Two classifiers share the same features. ``P(podium)`` picks the three drivers; ``P(win)`` orders
them into P1, P2, P3. Both are trained only on weekends whose race has been run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1_mvp.features import FEATURES, feature_matrix

MODEL_KINDS = ("logreg", "gbm")


DEFAULT_PARAMS = {
    "logreg": {"C": 0.3},
    "gbm": {"learning_rate": 0.05, "max_iter": 200, "max_depth": 3, "min_samples_leaf": 20, "l2_regularization": 1.0},
}


def make_classifier(kind: str = "logreg", **params):
    """A fresh, unfitted classifier. Both kinds accept missing values (sessions that did not happen)."""
    if kind not in DEFAULT_PARAMS:
        raise ValueError(f"unknown model kind {kind!r}; choose from {MODEL_KINDS}")
    params = {**DEFAULT_PARAMS[kind], **params}
    if kind == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=5000, **params),
        )
    return HistGradientBoostingClassifier(random_state=0, **params)


def normalize_race(p: np.ndarray, total: float) -> np.ndarray:
    """Rescale one race's probabilities to sum to ``total`` (3 podium places, 1 winner), each at most 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0)
    out = p.copy()
    capped = np.zeros(len(p), dtype=bool)
    for _ in range(len(p)):
        free = total - capped.sum()
        out[~capped] = p[~capped] * free / p[~capped].sum()
        newly = (out > 1.0) & ~capped
        if not newly.any():
            break
        capped |= newly
        out[capped] = 1.0
    return out


@dataclass
class PodiumModel:
    """P(podium) picks three drivers, P(win) orders them.

    ``features`` restricts the inputs (ablations, baselines); ``normalize`` rescales probabilities
    within each race so they respect 3 podium places and 1 winner.
    """

    kind: str = "logreg"
    params: dict = field(default_factory=dict)
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    normalize: bool = False
    podium_clf: object = field(default=None, repr=False)
    win_clf: object = field(default=None, repr=False)
    n_train_weekends: int = 0
    columns: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame) -> PodiumModel:
        """Fit on feature rows (from ``build_features``) of weekends whose race has been run."""
        train = train[train["race_done"].astype(bool)]
        if train["podium"].nunique() < 2:
            raise ValueError("Need weekends with race results to train on.")
        # features that never occur in the training races (e.g. Sprint Qualifying before 2023) are left out
        self.columns = [c for c in self.features if train[c].notna().any()]
        if not self.columns:
            raise ValueError("None of the requested features has data in the training races.")
        x = feature_matrix(train, self.columns)
        self.podium_clf = make_classifier(self.kind, **self.params).fit(x, train["podium"])
        self.win_clf = make_classifier(self.kind, **self.params).fit(x, train["winner"])
        self.n_train_weekends = int(train["t"].nunique())
        return self

    def predict_proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``frame`` (one or more races) with ``p_podium`` and ``p_win`` per driver."""
        if self.podium_clf is None:
            raise RuntimeError("Model is not fitted.")
        x = feature_matrix(frame, self.columns)
        out = frame.copy()
        out["p_podium"] = self.podium_clf.predict_proba(x)[:, 1].astype("float64")
        out["p_win"] = self.win_clf.predict_proba(x)[:, 1].astype("float64")
        if self.normalize:
            for _, idx in out.groupby("t").groups.items():
                out.loc[idx, "p_podium"] = normalize_race(out.loc[idx, "p_podium"].to_numpy(), 3.0)
                out.loc[idx, "p_win"] = normalize_race(out.loc[idx, "p_win"].to_numpy(), 1.0)
        return out

    def predict(self, weekend: pd.DataFrame) -> pd.DataFrame:
        """One weekend's drivers with ``p_podium``, ``p_win`` and ``predicted`` position (1-3, else NaN)."""
        return rank_podium(self.predict_proba(weekend))

    def predict_races(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Several races at once, each ranked separately."""
        scored = self.predict_proba(frame)
        return pd.concat([rank_podium(race) for _, race in scored.groupby("t", sort=True)])


def rank_podium(weekend: pd.DataFrame) -> pd.DataFrame:
    """Pick the three most likely podium finishers and order them by win chance."""
    out = weekend.copy()
    top = out.sort_values(["p_podium", "quali_pct"], ascending=[False, True]).head(3)
    order = top.sort_values(["p_win", "p_podium"], ascending=False).index
    out["predicted"] = np.nan
    out.loc[order, "predicted"] = np.arange(1, len(order) + 1)
    return out.sort_values(["predicted", "p_podium"], ascending=[True, False], na_position="last")


def actual_podium(weekend: pd.DataFrame) -> list[str]:
    finished = weekend[weekend["race_classified"] & weekend["race_pos"].le(3)]
    return finished.sort_values("race_pos")["driver"].tolist()


def grid_podium(weekend: pd.DataFrame) -> list[str]:
    """The benchmark: the first three cars on the starting grid."""
    return weekend.sort_values("grid_pct")["driver"].head(3).tolist()


def score(predicted: list[str], actual: list[str]) -> dict:
    """How a predicted P1-P3 compares with the real podium."""
    return {
        "podium_hits": len(set(predicted) & set(actual)),
        "exact_positions": sum(p == a for p, a in zip(predicted, actual, strict=False)),
        "winner_hit": int(bool(predicted) and bool(actual) and predicted[0] == actual[0]),
        "perfect": int(predicted == actual and len(actual) == 3),
    }


def backtest(df: pd.DataFrame, kind: str = "logreg", min_train_weekends: int = 10) -> pd.DataFrame:
    """Walk forward through finished weekends: train on everything earlier, predict the next one.

    Returns one row per weekend with the model's and the grid baseline's scores.
    """
    rows = []
    done = sorted(df.loc[df["race_done"], "t"].unique())
    for i, t in enumerate(done):
        if i < min_train_weekends:
            continue
        train = df[df["t"].isin(done[:i])]
        weekend = df[df["t"] == t]
        actual = actual_podium(weekend)
        if len(actual) < 3:
            continue
        ranked = PodiumModel(kind).fit(train).predict(weekend)
        predicted = ranked.dropna(subset=["predicted"])["driver"].tolist()
        model_score = score(predicted, actual)
        grid_score = score(grid_podium(weekend), actual)
        brier = float(((ranked["p_podium"] - ranked["podium"]) ** 2).mean())
        rows.append(
            {
                "t": t, "year": int(weekend["year"].iloc[0]), "round": int(weekend["round"].iloc[0]),
                "event": weekend["event"].iloc[0], "predicted": "-".join(predicted), "actual": "-".join(actual),
                **{f"model_{k}": v for k, v in model_score.items()},
                **{f"grid_{k}": v for k, v in grid_score.items()},
                "brier": brier,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average backtest scores for the model and the grid baseline, side by side."""
    if results.empty:
        return pd.DataFrame()
    metrics = {
        "podium_hits": "podium drivers right (of 3)",
        "exact_positions": "exact positions right (of 3)",
        "winner_hit": "winner right",
        "perfect": "whole podium in order",
    }
    table = pd.DataFrame(
        {
            "model": [results[f"model_{k}"].mean() for k in metrics],
            "starting grid": [results[f"grid_{k}"].mean() for k in metrics],
        },
        index=list(metrics.values()),
    )
    return table


def by_season(results: pd.DataFrame) -> pd.DataFrame:
    """Per-season averages: podium drivers right and winner right, model against the grid."""
    columns = {
        "model_podium_hits": "podium (model)", "grid_podium_hits": "podium (grid)",
        "model_winner_hit": "winner (model)", "grid_winner_hit": "winner (grid)",
    }  # fmt: skip
    table = results.groupby("year")[list(columns)].mean().rename(columns=columns)
    table.insert(0, "races", results.groupby("year").size())
    return table


__all__ = ["FEATURES", "MODEL_KINDS", "PodiumModel", "backtest", "by_season", "summarize", "score", "rank_podium"]
