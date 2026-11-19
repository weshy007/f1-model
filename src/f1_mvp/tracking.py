"""Prospective evaluation: record predictions before races are run, score them afterwards.

A held-out test season that has been looked at is no longer a clean test. Races that have not been
run yet are: the frozen saved model predicts them before the race, the prediction is appended to a
ledger with a timestamp and the model's hash, and it is scored once the result is in. Nothing in the
ledger is ever rewritten, and a race is only recorded while its result is still unknown.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from f1_mvp import evaluation
from f1_mvp.model import PodiumModel

LEDGER_COLUMNS = [
    "year", "round", "event", "driver", "team", "quali_pos", "p_podium", "p_win", "predicted",
    "recorded_utc", "model_sha256", "trained_through",
]  # fmt: skip


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ledger(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    return pd.read_csv(path)


def record(
    df: pd.DataFrame,
    model: PodiumModel,
    meta: dict,
    model_sha: str,
    ledger_path: Path,
    now: datetime | None = None,
) -> list[tuple[int, int, str]]:
    """Append predictions for every weekend whose race is still to run and that is not yet recorded.

    Only weekends after the model's training cutoff qualify. Returns the (year, round, event) recorded.
    """
    now = now or datetime.now(UTC)
    ledger = read_ledger(ledger_path)
    seen = set(zip(ledger["year"].astype(int), ledger["round"].astype(int), strict=False))
    cutoff = (int(meta["trained_through"]["year"]), int(meta["trained_through"]["round"]))
    recorded = []
    for _, weekend in df[~df["race_done"].astype(bool)].groupby("t", sort=True):
        year, rnd = int(weekend["year"].iloc[0]), int(weekend["round"].iloc[0])
        if (year, rnd) in seen or (year, rnd) <= cutoff:
            continue
        ranked = model.predict(weekend)
        rows = ranked.assign(
            recorded_utc=now.isoformat(timespec="seconds"),
            model_sha256=model_sha,
            trained_through=f"{cutoff[0]}-{cutoff[1]:02d}",
        )[LEDGER_COLUMNS]
        rows = rows.astype({"driver": str, "team": str, "event": str})
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(ledger_path, mode="a", header=not ledger_path.exists(), index=False)
        recorded.append((year, rnd, str(weekend["event"].iloc[0])))
    return recorded


def scored_races(df: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    """Ledger probabilities joined to the actual results of the races that have now been run."""
    if ledger.empty:
        return pd.DataFrame()
    done = df[df["race_done"].astype(bool)].copy()
    done["driver"] = done["driver"].astype(str)
    outcome = ["year", "round", "driver", "t", "race_pos", "race_classified", "race_done", "podium", "winner", "grid_pct"]
    merged = ledger.merge(done[outcome], on=["year", "round", "driver"], how="inner")
    return merged.sort_values(["t", "predicted", "p_podium"], ascending=[True, True, False], na_position="last")


def report(df: pd.DataFrame, ledger: pd.DataFrame) -> str:
    if ledger.empty:
        return "No predictions recorded yet."
    lines = []
    scored = scored_races(df, ledger)
    done_keys = set(zip(scored["year"], scored["round"], strict=False)) if not scored.empty else set()
    for (year, rnd), race in ledger.groupby(["year", "round"], sort=True):
        head = f"{year} round {rnd} {race['event'].iloc[0]}  (recorded {race['recorded_utc'].iloc[0]})"
        lines.append(head)
        if (year, rnd) not in done_keys:
            picks = race.dropna(subset=["predicted"]).sort_values("predicted")
            for _, r in picks.iterrows():
                lines.append(f"  P{int(r['predicted'])}  {r['driver']:<4} podium {r['p_podium']:>5.1%}   win {r['p_win']:>5.1%}")
            lines.append("  race not run yet\n")
            continue
        result = scored[(scored["year"] == year) & (scored["round"] == rnd)]
        picks = result.dropna(subset=["predicted"]).sort_values("predicted")
        for _, r in picks.iterrows():
            finish = f"P{int(r['race_pos'])}" if pd.notna(r["race_pos"]) and r["race_classified"] else "DNF"
            mark = "podium" if r["podium"] else "missed"
            lines.append(f"  P{int(r['predicted'])}  {r['driver']:<4} podium {r['p_podium']:>5.1%}   win {r['p_win']:>5.1%}   finished {finish:<4} {mark}")
        actual = evaluation.actual_podium(result)
        others = result[result["driver"].isin(actual) & result["predicted"].isna()]
        for _, r in others.iterrows():
            lines.append(f"      {r['driver']:<4} podium {r['p_podium']:>5.1%}   win {r['p_win']:>5.1%}   finished P{int(r['race_pos'])} (not picked)")
        lines.append(f"  actual podium: {'-'.join(actual)}\n")
    if scored.empty:
        return "\n".join(lines)
    per_race = evaluation.score_races(scored)
    if per_race.empty:
        return "\n".join(lines)
    n = len(per_race)
    lines.append(f"SCORE OVER {n} RACE(S) PREDICTED BEFORE THEY WERE RUN")
    lines.append(f"{'':<30}{'model':>8}{'qualifying':>12}{'grid':>8}")
    for metric, label in (("podium_hits", "podium drivers right (of 3)"), ("exact_positions", "exact positions right (of 3)"), ("winner_hit", "winner right")):
        lines.append(f"{label:<30}{per_race[metric].mean():>8.2f}{per_race[f'quali_{metric}'].mean():>12.2f}{per_race[f'grid_{metric}'].mean():>8.2f}")
    lines.append(f"{'podium log-loss':<30}{per_race['podium_logloss'].mean():>8.3f}")
    lines.append(f"{'winner log-loss':<30}{per_race['winner_logloss'].mean():>8.3f}")
    picked = scored.dropna(subset=["predicted"])
    lines.append(
        f"\nThe model's 3 picks per race: average podium chance {picked['p_podium'].mean():.1%}, "
        f"actual podium rate {picked['podium'].mean():.1%} ({int(picked['podium'].sum())} of {len(picked)})."
    )
    favourites = scored.loc[scored.groupby("t")["p_win"].idxmax()]
    lines.append(
        f"Favourite to win: average win chance {favourites['p_win'].mean():.1%}, "
        f"won {int(favourites['winner'].sum())} of {len(favourites)}."
    )
    if ledger["model_sha256"].nunique() > 1:
        lines.append("Note: the ledger holds predictions from more than one saved model.")
    if n < 10:
        lines.append(f"({n} race(s) is far too few to separate the model from the baselines; read these as a running tally.)")
    return "\n".join(lines)
