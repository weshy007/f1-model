"""Turn stored weekends into model features, without leaking anything from the race being predicted.

Every feature is known once the last session before the Grand Prix has finished:

* this weekend's sessions: practice/Sprint Qualifying pace, qualifying, the Sprint, the grid;
* form: exponentially weighted results from *earlier* weekends only.

Positions are expressed as within-weekend percentiles (0 = best, 1 = worst) so that weekends with
different numbers of drivers and tracks with different lap times are comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1_mvp.data import SESSION_KEYS

FORM_HALFLIFE = 4  # weekends: how quickly old results fade

FEATURES = [
    # practice and Sprint Qualifying pace
    "fp1_rank", "fp2_rank", "fp3_rank", "sq_rank", "practice_rank", "long_run_rank", "team_practice_rank",
    # qualifying and grid
    "quali_pct", "quali_gap", "grid_pct", "grid_penalty",
    # Sprint
    "is_sprint", "sprint_pct", "sprint_gain",
    # form from earlier weekends
    "driver_form", "team_form", "driver_podium_rate", "team_podium_rate", "driver_quali_form",
]  # fmt: skip


def _pct(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Position within the group scaled to 0 (best) .. 1 (worst); NaN stays NaN."""
    rank = values.groupby(groups).rank(method="average")
    count = values.notna().groupby(groups).transform("sum")
    return ((rank - 1) / (count - 1)).where(count > 1)


def _ewm_earlier(series: pd.Series) -> pd.Series:
    """Weighted mean of EARLIER values only, skipping missing ones."""
    return series.shift(1).ewm(halflife=FORM_HALFLIFE, ignore_na=True).mean()


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Add the ``FEATURES`` columns plus ``t`` (weekend index) and the ``podium``/``winner`` targets."""
    df = raw.sort_values(["year", "round", "quali_pos"]).reset_index(drop=True).copy()
    df["t"] = df.groupby(["year", "round"]).ngroup()
    n = df.groupby("t")["driver"].transform("count")

    # --- practice pace --------------------------------------------------------------------
    for key in SESSION_KEYS:
        df[f"{key}_rank"] = _pct(df[f"{key}_best"], df["t"])
        df[f"{key}_long_rank"] = _pct(df[f"{key}_long"], df["t"])
    df["practice_rank"] = df[[f"{k}_rank" for k in SESSION_KEYS]].mean(axis=1)
    df["long_run_rank"] = df[[f"{k}_long_rank" for k in SESSION_KEYS]].mean(axis=1)
    df["team_practice_rank"] = df.groupby(["t", "team"])["practice_rank"].transform("mean")

    # --- qualifying and grid --------------------------------------------------------------
    df["quali_pct"] = (df["quali_pos"] - 1) / (n - 1)
    df["quali_gap"] = df["quali_gap"].clip(upper=5.0)
    grid = df["grid_pos"].fillna(df["quali_pos"])  # grid is only published with the race result
    df["grid_pct"] = ((grid - 1) / (n - 1)).clip(0, 1)
    df["grid_penalty"] = df["grid_pct"] - df["quali_pct"]  # > 0: starts behind where they qualified

    # --- Sprint ----------------------------------------------------------------------------
    df["is_sprint"] = df["is_sprint"].astype(float)
    sprint_finish = df["sprint_pos"].where(df["sprint_classified"])
    sprint_ran = df.groupby("t")["sprint_classified"].transform("any")
    df["sprint_pct"] = _pct(sprint_finish, df["t"]).where(sprint_ran)
    df.loc[sprint_ran & sprint_finish.isna(), "sprint_pct"] = 1.0  # did not finish the Sprint
    sprint_grid_pct = _pct(df["sprint_grid"], df["t"])
    df["sprint_gain"] = sprint_grid_pct - df["sprint_pct"]  # > 0: gained places in the Sprint

    # --- targets ---------------------------------------------------------------------------
    finished = df["race_classified"] & df["race_pos"].notna()
    df["podium"] = (finished & (df["race_pos"] <= 3)).astype(int)
    df["winner"] = (finished & (df["race_pos"] == 1)).astype(int)
    race_pct = ((df["race_pos"] - 1) / (n - 1)).where(finished, 1.0)  # a retirement counts as last
    race_pct = race_pct.where(df["race_done"])  # no result yet: no form update
    podium_seen = df["podium"].astype(float).where(df["race_done"])

    # --- form from earlier weekends ----------------------------------------------------------
    df["_race_pct"], df["_podium_seen"] = race_pct, podium_seen
    by_driver = df.groupby("driver", sort=False)
    df["driver_form"] = by_driver["_race_pct"].transform(_ewm_earlier)
    df["driver_podium_rate"] = by_driver["_podium_seen"].transform(_ewm_earlier)
    df["driver_quali_form"] = by_driver["quali_pct"].transform(_ewm_earlier)

    team = df.groupby(["t", "team"], as_index=False).agg(team_pct=("_race_pct", "mean"), team_podium=("_podium_seen", "max"))
    team = team.sort_values("t")
    team["team_form"] = team.groupby("team")["team_pct"].transform(_ewm_earlier)
    team["team_podium_rate"] = team.groupby("team")["team_podium"].transform(_ewm_earlier)
    df = df.merge(team[["t", "team", "team_form", "team_podium_rate"]], on=["t", "team"], how="left")
    df = df.drop(columns=["_race_pct", "_podium_seen"])
    return df.sort_values(["t", "quali_pos"]).reset_index(drop=True)


def feature_matrix(df: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
    return df[columns or FEATURES].to_numpy(dtype=float)
