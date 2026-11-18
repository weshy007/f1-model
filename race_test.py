"""Predict RACE and SPRINT finishing order before the event, at three moments.

  A. before practice            form only (how drivers/teams finished recently)
  B. after practice, pre-quali  form + practice pace        <- the F1 Fantasy lineup lock
  C. after qualifying           grid + form + practice pace <- the plain starting grid is the benchmark

Every predictor uses only earlier weekends plus information available at that moment, and the
models are fitted walk-forward (earlier weekends only). Targets: race finishing order among the
drivers who finished, and the Sprint finishing order on Sprint weekends.

    python fetch_openf1.py     # re-run once: it adds the race grid and Sprint results (cached otherwise)
    python race_test.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import theory_test as tt

FORM = ["rform_carry", "rform_season", "form_carry", "form_season"]
PRACTICE = ["pace_drv", "pace_team"]
GRID = ["grid_pct"]
PENALTY = ["quali_pct", "penalty_pct"]  # where he qualified, and how many places he lost to penalties
ORDER = ["A: form only", "B: form+practice", "C: grid only", "C: grid+form+practice", "C+: grid+quali+penalty"]


def _ewm_prev_na(series: pd.Series) -> pd.Series:
    """Weighted mean of EARLIER values, skipping missing ones (retirements)."""
    return series.shift(1).ewm(halflife=tt.HALFLIFE, min_periods=1, ignore_na=True).mean()


def _pct(position: pd.Series, groups: pd.Series) -> pd.Series:
    """0 = best, 1 = worst among the drivers that have a position that weekend."""
    rank = position.groupby(groups).rank(method="first")
    count = rank.groupby(groups).transform("max")
    return ((rank - 1) / (count - 1)).where(count > 1)


def add_race_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = tt.add_features(raw)
    if "grid_pos" not in df:
        df["grid_pos"] = np.nan
    df["r_pct"] = _pct(df["race_pos"].where(df["race_classified"]), df["t"])
    df["grid_pct"] = (df["grid_pos"].fillna(df["quali_pos"]) - 1) / (df["n_drivers"] - 1)
    df["quali_pct"] = (df["quali_pos"] - 1) / (df["n_drivers"] - 1)
    df["penalty_pct"] = df["grid_pct"] - df["quali_pct"]  # > 0: started further back than he qualified

    team = (
        df.groupby(["year", "round", "team"], as_index=False)["r_pct"].mean().rename(columns={"r_pct": "team_r"}).sort_values(["year", "round"])
    )
    team["team_rform_carry"] = team.groupby("team")["team_r"].transform(_ewm_prev_na)
    team["team_rform_season"] = team.groupby(["year", "team"])["team_r"].transform(_ewm_prev_na)
    df = df.merge(team[["year", "round", "team", "team_rform_carry", "team_rform_season"]], on=["year", "round", "team"], how="left")
    df = df.sort_values(["t", "driver"]).reset_index(drop=True)
    df["drv_rform_carry"] = df.groupby("driver")["r_pct"].transform(_ewm_prev_na)
    df["drv_rform_season"] = df.groupby(["year", "driver"])["r_pct"].transform(_ewm_prev_na)
    df["rform_carry"] = df[["drv_rform_carry", "team_rform_carry"]].mean(axis=1).fillna(0.5)
    df["rform_season"] = df[["drv_rform_season", "team_rform_season"]].mean(axis=1).fillna(0.5)

    if "sprint_pos" in df:
        df["s_pct"] = _pct(df["sprint_pos"].where(df["sprint_classified"].fillna(False).astype(bool)), df["t"])
        df["sprint_grid_pct"] = (df["sprint_grid_pos"] - 1) / (df["n_drivers"] - 1)
        df["sprint_weekend"] = df.groupby("t")["sprint_classified"].transform("any")
    else:
        df["s_pct"], df["sprint_grid_pct"], df["sprint_weekend"] = np.nan, np.nan, False
    return df


def evaluate_order(df: pd.DataFrame, preds: dict[str, pd.Series], pos_col: str, pct_col: str) -> pd.DataFrame:
    """Per weekend: rank correlation with the real finishing order, plus winner/podium/top-10 hits."""
    rows = []
    for t, g in df.groupby("t"):
        actual = g[g[pct_col].notna()]
        if len(actual) < 8:
            continue
        for name, series in preds.items():
            p = series.loc[g.index]
            if p.isna().any() or p.nunique() < 3:
                continue
            order = p.rank(method="first")
            top = lambda k: set(g.index[order <= k])  # noqa: E731
            real = lambda k: set(actual.index[actual[pos_col].rank(method="first") <= k])  # noqa: E731
            rows.append(
                {
                    "t": t, "year": int(g["year"].iloc[0]), "predictor": name,
                    "spearman": stats.spearmanr(p.loc[actual.index], actual[pct_col])[0],
                    "winner_hit": float(top(1) == real(1)),
                    "podium_hit": len(top(3) & real(3)) / 3,
                    "top10_hit": len(top(10) & real(10)) / 10,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def _fair(per: pd.DataFrame, df: pd.DataFrame, need_sprint: bool = False) -> pd.DataFrame:
    """Keep weekends where every predictor exists and practice information is present."""
    wide = per.pivot(index="t", columns="predictor", values="spearman")
    ok = set(wide.dropna().index) & set(df.loc[df["has_pace"], "t"])
    if need_sprint:
        ok &= set(df.loc[df["sprint_weekend"], "t"])
    return per[per["t"].isin(ok)]


def run(raw: pd.DataFrame, min_train: int = 150) -> dict:
    df = add_race_features(raw)
    kw = {"min_train": min_train, "target": "r_pct"}
    race = {
        "A: form only": tt.walk_forward_ridge(df, FORM, **kw),
        "B: form+practice": tt.walk_forward_ridge(df, FORM + PRACTICE, **kw),
        "C: grid only": df["grid_pct"],
        "C: grid+form+practice": tt.walk_forward_ridge(df, FORM + PRACTICE + GRID, **kw),
        "C+: grid+quali+penalty": tt.walk_forward_ridge(df, FORM + PRACTICE + GRID + PENALTY, **kw),
    }
    race_per = _fair(evaluate_order(df, race, "race_pos", "r_pct"), df)

    sprint_per, sprint = pd.DataFrame(), {}
    if df["sprint_weekend"].any():
        sdf = df.copy()
        sdf["grid_pct"] = sdf["sprint_grid_pct"]  # the Sprint grid is the Sprint Qualifying order
        only = df["sprint_weekend"]
        sprint = {  # race-trained models, scored on Sprint weekends with the Sprint grid
            "A: form only": race["A: form only"],
            "B: form+practice": race["B: form+practice"],
            "C: grid only": sdf["grid_pct"],
            "C: grid+form+practice": tt.walk_forward_ridge(df, FORM + PRACTICE + GRID, predict_df=sdf, **kw),
        }
        sprint = {k: v.where(only) for k, v in sprint.items()}
        sprint_per = _fair(evaluate_order(df[only], {k: v[only] for k, v in sprint.items()}, "sprint_pos", "s_pct"), df, True)
    return {"df": df, "race": race_per, "sprint": sprint_per, "preds": race, "sprint_preds": sprint}


def _table(title: str, per: pd.DataFrame) -> list[str]:
    if per.empty:
        return []
    t = per.groupby("predictor")[["spearman", "winner_hit", "podium_hit", "top10_hit"]].mean().reindex(ORDER).dropna()
    lines = [f"\n{title}  ({per['t'].nunique()} weekends)",
             f"{'predictor':<24}{'order':>8}{'winner':>9}{'podium':>9}{'top-10':>9}"]  # fmt: skip
    for name, r in t.iterrows():
        lines.append(f"{name:<24}{r['spearman']:>8.3f}{r['winner_hit']:>9.0%}{r['podium_hit']:>9.0%}{r['top10_hit']:>9.0%}")
    return lines


def _gap(per: pd.DataFrame, a: str, b: str, label: str) -> str:
    available = set(per.get("predictor", pd.Series(dtype=str)))
    if a not in available or b not in available:
        return f"  {label}: unavailable"
    if per["t"].nunique() < 4:
        return f"  {label}: too few weekends"
    g = tt.paired_gap(per, a, b)
    flag = "real" if g["low"] > 0 else ("worse" if g["high"] < 0 else "within noise")
    return f"  {label:<44}{g['mean']:+.3f}  [{g['low']:+.3f}, {g['high']:+.3f}]  {flag}"


def report(result: dict) -> str:
    race, sprint = result["race"], result["sprint"]
    if race.empty:
        return "Not enough weekends. Run fetch_openf1.py for more seasons."
    latest = int(race["year"].max())
    lines = _table("RACE: predicted vs real finishing order, all weekends", race)
    lines += _table(f"RACE: {latest} only", race[race["year"] == latest])
    lines.append("\nWhat each extra piece of information is worth for the race (paired by weekend, rank correlation):")
    lines.append(_gap(race, "B: form+practice", "A: form only", "practice, on top of form (before quali)"))
    lines.append(_gap(race, "C: grid+form+practice", "B: form+practice", "knowing the grid, on top of form+practice"))
    lines.append(_gap(race, "C: grid+form+practice", "C: grid only", "form+practice, on top of the plain grid"))
    lines.append(_gap(race, "C+: grid+quali+penalty", "C: grid+form+practice", "qualifying order + penalty size, on top of the grid"))
    penalised = result["df"]["penalty_pct"].abs() > 1e-9
    lines.append(f"  ({int(penalised.sum())} of {len(result['df'])} driver-weekends started somewhere other than where they qualified: penalties, pit-lane starts, no time)")
    lines += _table("SPRINT: predicted vs real Sprint order (race-trained models, Sprint grid)", sprint)
    if not sprint.empty:
        lines.append(_gap(sprint, "B: form+practice", "A: form only", "practice, on top of form (Sprint)"))
        lines.append(_gap(sprint, "C: grid+form+practice", "C: grid only", "form+practice, on top of the Sprint grid"))
    lines.append(
        "\nHow to read it: 'order' is rank correlation with the real result (1.0 = perfect). A, B = what you can know "
        "at the lineup lock; C = after qualifying. If 'form+practice on top of the plain grid' is not 'real', "
        "post-qualifying predictions are not worth modelling beyond the grid."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "weekends.csv"))
    parser.add_argument("--min-train", type=int, default=150)
    args = parser.parse_args()
    raw = pd.read_csv(args.data)
    if "grid_pos" not in raw:
        print("NOTE: weekends.csv has no race grid / Sprint columns. Re-run fetch_openf1.py first (quick: cached).\n")
    print(report(run(raw, args.min_train)))


if __name__ == "__main__":
    main()