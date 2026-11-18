"""Test the theory: does practice pace predict qualifying order better than form alone?

Why this question: F1 Fantasy lineups lock at the start of Qualifying (Sprint weekends: at the
start of the Sprint), so the grid is unknown when you pick. What you do know is recent form
and the practice sessions. If practice pace does not beat form, the next step (pace models)
is not worth building.

Everything is predicted *before* the weekend's qualifying, using only earlier weekends'
results and this weekend's practice. Models are trained walk-forward (only earlier weekends).

    python theory_test.py                  # reads weekends.csv from fetch_openf1.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HALFLIFE = 3  # weekends: how quickly old form fades
PACE_COLUMNS = ["gap_fp1", "gap_fp2", "gap_fp3", "gap_sq"]
RIDGE_FEATURES = ["form_carry", "form_season", "pace_drv", "pace_team"]


def _ewm_prev(series: pd.Series) -> pd.Series:
    """Exponentially weighted mean of EARLIER values only (shifted by one)."""
    return series.shift(1).ewm(halflife=HALFLIFE, min_periods=1).mean()


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build predictors. Each row only uses earlier weekends plus this weekend's practice."""
    df = raw.sort_values(["year", "round", "driver"]).reset_index(drop=True)
    df["t"] = df.groupby(["year", "round"]).ngroup()
    df["q_pct"] = (df["quali_pos"] - 1) / (df["n_drivers"] - 1)  # 0 = pole, 1 = last

    # --- form: how the driver and the team qualified in earlier weekends ---
    team_week = (
        df.groupby(["year", "round", "team"], as_index=False)["q_pct"]
        .mean()
        .rename(columns={"q_pct": "team_q"})
        .sort_values(["year", "round"])
    )
    team_week["team_form_carry"] = team_week.groupby("team")["team_q"].transform(_ewm_prev)
    team_week["team_form_season"] = team_week.groupby(["year", "team"])["team_q"].transform(_ewm_prev)
    df = df.merge(
        team_week[["year", "round", "team", "team_form_carry", "team_form_season"]],
        on=["year", "round", "team"],
        how="left",
    ).sort_values(["t", "driver"]).reset_index(drop=True)
    df["drv_form_carry"] = df.groupby("driver")["q_pct"].transform(_ewm_prev)
    df["drv_form_season"] = df.groupby(["year", "driver"])["q_pct"].transform(_ewm_prev)
    # "carry" keeps last season's form into a new season; "season" starts fresh (the 2026 reset case)
    df["form_carry"] = df[["drv_form_carry", "team_form_carry"]].mean(axis=1).fillna(0.5)
    df["form_season"] = df[["drv_form_season", "team_form_season"]].mean(axis=1).fillna(0.5)

    # --- practice pace: rank of best-lap gap in each pre-qualifying session ---
    sessions = [c for c in PACE_COLUMNS if c in df.columns]
    driver_ranks, team_ranks = [], []
    for column in sessions:
        df[f"rk_{column}"] = df.groupby("t")[column].rank(pct=True)
        df[f"tb_{column}"] = df.groupby(["t", "team"])[column].transform("min")  # the team's quicker car
        df[f"trk_{column}"] = df.groupby("t")[f"tb_{column}"].rank(pct=True)
        driver_ranks.append(f"rk_{column}")
        team_ranks.append(f"trk_{column}")
    df["has_pace"] = df[sessions].notna().any(axis=1) if sessions else False
    df["pace_drv"] = df[driver_ranks].mean(axis=1).fillna(0.5) if sessions else 0.5
    df["pace_team"] = df[team_ranks].mean(axis=1).fillna(0.5) if sessions else 0.5
    df["pace"] = df[["pace_drv", "pace_team"]].mean(axis=1)
    return df


def walk_forward_ridge(
    df: pd.DataFrame,
    features: list[str],
    min_train: int = 150,
    alpha: float = 5.0,
    target: str = "q_pct",
    predict_df: pd.DataFrame | None = None,
) -> pd.Series:
    """Ridge regression of ``target`` (0 = best, 1 = worst) fitted only on EARLIER weekends.

    ``predict_df`` (same index/``t`` as ``df``) lets you score different inputs with the same model,
    e.g. a Sprint's grid in place of the race grid.
    """
    frame = df if predict_df is None else predict_df
    prediction = pd.Series(np.nan, index=frame.index)
    for t in sorted(frame["t"].unique()):
        train = df[(df["t"] < t) & df[target].notna()]
        if len(train) < min_train:
            continue
        x, y = train[features].to_numpy(float), train[target].to_numpy(float)
        mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
        xs = (x - mean) / scale
        weights = np.linalg.solve(xs.T @ xs + alpha * np.eye(len(features)), xs.T @ (y - y.mean()))
        now = frame["t"] == t
        prediction[now] = ((frame.loc[now, features].to_numpy(float) - mean) / scale) @ weights + y.mean()
    return prediction


def evaluate(df: pd.DataFrame, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    """One row per weekend per predictor: rank correlation with the real qualifying order."""
    rows = []
    for t, g in df.groupby("t"):
        for name, series in predictions.items():
            p = series.loc[g.index]
            if p.isna().any() or p.nunique() < 3:
                continue
            order = p.rank(method="first")
            top10_hit = len(set(g.index[order <= 10]) & set(g.index[g["quali_pos"] <= 10])) / 10
            pole_hit = float(order.loc[g.index[g["quali_pos"] == 1]].iloc[0] == 1)
            classified = g[g["race_classified"] & g["race_pos"].notna()]
            rows.append(
                {
                    "t": t,
                    "year": int(g["year"].iloc[0]),
                    "round": int(g["round"].iloc[0]),
                    "predictor": name,
                    "spearman": stats.spearmanr(p, g["q_pct"])[0],
                    "mae_places": float((order - g["quali_pos"]).abs().mean()),
                    "top10_hit": top10_hit,
                    "pole_hit": pole_hit,
                    "race_spearman": stats.spearmanr(p.loc[classified.index], classified["race_pos"])[0]
                    if len(classified) > 3
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def paired_gap(per: pd.DataFrame, a: str, b: str, metric: str = "spearman") -> dict:
    """Mean per-weekend difference a - b with a t-based 95% interval."""
    wide = per.pivot(index="t", columns="predictor", values=metric)
    diff = (wide[a] - wide[b]).dropna()
    mean, sem = float(diff.mean()), float(stats.sem(diff))
    half = float(stats.t.ppf(0.975, len(diff) - 1) * sem) if len(diff) > 2 else float("nan")
    return {"mean": mean, "low": mean - half, "high": mean + half, "weekends": len(diff)}


def run(raw: pd.DataFrame, min_train: int = 150) -> dict:
    df = add_features(raw)
    predictions = {
        "form_carry": df["form_carry"],
        "form_season": df["form_season"],
        "practice_pace": df["pace"],
        "blend_50_50": 0.5 * df["form_season"] + 0.5 * df["pace"],
        "ridge(form+pace)": walk_forward_ridge(df, RIDGE_FEATURES, min_train),
    }
    per = evaluate(df, predictions)
    # fair comparison: only weekends where every predictor exists and practice data is present
    wide = per.pivot(index="t", columns="predictor", values="spearman")
    pace_weeks = set(df.loc[df["has_pace"], "t"].unique())
    keep = [t for t in wide.dropna().index if t in pace_weeks]
    per = per[per["t"].isin(keep)]
    return {"df": df, "per": per, "min_train": min_train}


def session_table(df: pd.DataFrame, min_train: int = 150) -> pd.DataFrame:
    """Which practice session carries the signal? Each session vs form, on the weekends that have it."""
    counts = df.groupby("t").size().cumsum().shift(fill_value=0)  # driver-weekends available before t
    ready = set(counts[counts >= min_train].index)
    rows = []
    for column in PACE_COLUMNS:
        if column not in df.columns:
            continue
        pace = 0.5 * df[f"rk_{column}"] + 0.5 * df[f"trk_{column}"]
        has = df.groupby("t")[column].transform("count") > 0
        pace = pace.fillna(0.5).where(has & df["t"].isin(ready))
        per = evaluate(df, {"form_season": df["form_season"], "pace": pace})
        weeks = per[per["predictor"] == "pace"]["t"].unique()
        sub = per[per["t"].isin(weeks)]
        if len(weeks) < 4:
            continue
        mean = sub.groupby("predictor")["spearman"].mean()
        gap = paired_gap(sub, "pace", "form_season")
        rows.append(
            {
                "session": column.replace("gap_", "").upper(),
                "weekends": len(weeks),
                "form": mean["form_season"],
                "session_pace": mean["pace"],
                "gain": gap["mean"],
                "low": gap["low"],
                "high": gap["high"],
            }
        )
    return pd.DataFrame(rows)


def verdict(per: pd.DataFrame) -> tuple[str, dict]:
    best_form = max(["form_carry", "form_season"], key=lambda n: per[per["predictor"] == n]["spearman"].mean())
    gap = paired_gap(per, "ridge(form+pace)", best_form)
    if gap["low"] > 0 and gap["mean"] >= 0.05:
        text = "SUPPORTED: practice pace adds real signal on top of form. Worth building the pace model."
    elif gap["low"] > 0:
        text = "WEAK: practice pace helps, but by less than 0.05 rank correlation. Marginal."
    elif gap["high"] < 0:
        text = "NOT SUPPORTED: practice pace made predictions worse than form alone."
    else:
        text = "INCONCLUSIVE: the difference is within noise at this sample size."
    return text, {"best_form": best_form, **gap}


def report(result: dict) -> str:
    df, per = result["df"], result["per"]
    if per.empty:
        return "Not enough weekends with practice data and enough history to evaluate. Fetch more seasons."
    latest = int(per["year"].max())
    lines = []

    def table(title: str, subset: pd.DataFrame) -> None:
        if subset.empty:
            return
        t = subset.groupby("predictor")[["spearman", "mae_places", "top10_hit", "pole_hit", "race_spearman"]].mean()
        t = t.reindex([n for n in ["form_carry", "form_season", "practice_pace", "blend_50_50", "ridge(form+pace)"] if n in t.index])
        n = subset["t"].nunique()
        lines.append(f"\n{title}  ({n} weekends)")
        lines.append(f"{'predictor':<20}{'quali order':>12}{'places off':>12}{'top-10 hit':>12}{'pole hit':>10}{'vs race':>10}")
        for name, r in t.iterrows():
            lines.append(
                f"{name:<20}{r['spearman']:>12.3f}{r['mae_places']:>12.2f}{r['top10_hit']:>12.0%}{r['pole_hit']:>10.0%}{r['race_spearman']:>10.3f}"
            )

    table("ALL EVALUATED WEEKENDS", per)
    table(f"LATEST SEASON ({latest}, the new-cars year)", per[per["year"] == latest])
    table("FIRST 3 ROUNDS OF EACH SEASON (reset-sensitive)", per[per["round"] <= 3])

    sessions = session_table(df, result.get("min_train", 150))
    if not sessions.empty:
        lines.append("\nWHICH PRACTICE SESSION CARRIES THE SIGNAL? (each vs form, on weekends that have it)")
        lines.append(f"{'session':<9}{'weekends':>9}{'form':>8}{'session':>9}{'gain':>8}   95% interval")
        for _, r in sessions.iterrows():
            lines.append(f"{r['session']:<9}{r['weekends']:>9}{r['form']:>8.3f}{r['session_pace']:>9.3f}{r['gain']:>+8.3f}   [{r['low']:+.3f}, {r['high']:+.3f}]")
        lines.append("  (FP1/FP2/FP3 = practice sessions, SQ = Sprint Qualifying; sprint weekends have no FP2/FP3)")

    text, info = verdict(per)
    lines.append(
        f"\nPractice pace + form vs {info['best_form']} (paired over {info['weekends']} weekends): "
        f"{info['mean']:+.3f} rank correlation, 95% interval [{info['low']:+.3f}, {info['high']:+.3f}]"
    )
    if latest in set(per["year"]):
        sub = per[per["year"] == latest]
        if sub["t"].nunique() > 3:
            g = paired_gap(sub, "ridge(form+pace)", info["best_form"])
            lines.append(f"  same, {latest} only ({g['weekends']} weekends): {g['mean']:+.3f} [{g['low']:+.3f}, {g['high']:+.3f}]")
    lines.append(f"\nVERDICT: {text}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "weekends.csv"))
    parser.add_argument("--min-train", type=int, default=150, help="driver-weekends needed before predicting")
    args = parser.parse_args()
    result = run(pd.read_csv(args.data), args.min_train)
    print(report(result))
    result["per"].to_csv(Path(args.data).with_name("results_per_weekend.csv"), index=False)


if __name__ == "__main__":
    main()