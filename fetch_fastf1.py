"""Build weekends.csv from FastF1: same file as fetch_openf1.py, different source.

Why use it: no live-session lockout (OpenF1 returns 401 while a session is running), and data
back to 2018, so 2022 can be part of the backtest. Results come via the Jolpica API, practice
laps from F1's own timing data. Everything is cached in ./fastf1_cache, so re-runs are fast.

    pip install fastf1
    python fetch_fastf1.py                       # 2022 .. current year
    python fetch_fastf1.py --years 2025 2026     # quicker first look

Use ONE source for all years (team names differ slightly between OpenF1 and FastF1): if you
switch, write to a new file with --out and pass it to the tests with --data.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import fastf1
except ImportError as error:  # pragma: no cover
    raise SystemExit("FastF1 is not installed. Run: pip install fastf1") from error

HERE = Path(__file__).resolve().parent

# sessions that happen BEFORE Qualifying and show car/driver pace -> short column name
PACE_SESSIONS = {
    "Practice 1": "fp1",
    "Practice 2": "fp2",
    "Practice 3": "fp3",
    "Sprint Qualifying": "sq",
    "Sprint Shootout": "sq",  # the 2023 name
}
SPRINT_SESSIONS = {"Sprint", "Sprint Qualifying", "Sprint Shootout"}


def best_lap_gaps(laps) -> pd.Series:
    """Each driver's best flying lap as % slower than the session's best (0 = fastest), by abbreviation."""
    if laps is None or len(laps) == 0:
        return pd.Series(dtype=float)
    d = pd.DataFrame(laps)
    d = d[d["LapTime"].notna() & d["PitOutTime"].isna() & d["PitInTime"].isna()]
    if "Deleted" in d:
        d = d[~d["Deleted"].eq(True)]  # lap times deleted for track limits
    if d.empty:
        return pd.Series(dtype=float)
    seconds = d["LapTime"].dt.total_seconds()
    best = seconds.groupby(d["Driver"]).min()
    return (best / best.min() - 1) * 100


def _results(session) -> pd.DataFrame:
    """Per-driver results indexed by abbreviation, with a clean 'classified' position."""
    r = pd.DataFrame(session.results).copy()
    if r.empty:
        return r
    classified_pos = pd.to_numeric(r["ClassifiedPosition"], errors="coerce")  # 'R', 'D', ... -> NaN
    r["classified"] = classified_pos.notna()
    r["pos"] = classified_pos
    r["dnf"] = r["ClassifiedPosition"].astype(str).str.upper().eq("R")
    r["GridPosition"] = pd.to_numeric(r["GridPosition"], errors="coerce")
    return r[~r["Abbreviation"].duplicated()].set_index("Abbreviation")


def _load(year: int, rnd: int, name: str, laps: bool, warn=print, messages: bool = False):
    """Load one session; a failure is reported and returns None (the weekend is skipped, not silently)."""
    try:
        session = fastf1.get_session(year, rnd, name)
        session.load(laps=laps, telemetry=False, weather=False, messages=messages)  # messages mark deleted laps
        return session
    except Exception as error:  # noqa: BLE001 - network/data problems vary widely
        warn(f"  ! {year} round {rnd} {name}: {type(error).__name__}: {error}")
        return None


def build_weekends(years: list[int], progress=print, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    rows: list[dict] = []
    skipped: list[str] = []
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            rnd = int(event["RoundNumber"])
            names = {}
            for i in range(1, 6):
                label = event.get(f"Session{i}")
                if isinstance(label, str) and label:
                    names[label] = pd.Timestamp(event.get(f"Session{i}DateUtc"))
            if "Qualifying" not in names or "Race" not in names:
                continue
            if pd.isna(names["Race"]) or names["Race"] + pd.Timedelta(hours=4) > now:
                continue  # not run yet

            q = _load(year, rnd, "Qualifying", laps=False, warn=progress)
            r = _load(year, rnd, "Race", laps=False, warn=progress)
            if q is None or r is None:
                skipped.append(f"{year} round {rnd}")
                continue
            qres = pd.DataFrame(q.results).copy()
            qres["Position"] = pd.to_numeric(qres["Position"], errors="coerce")
            qres = qres.dropna(subset=["Position"])
            race = _results(r)
            if qres.empty or race.empty or not race["Position"].notna().any():
                skipped.append(f"{year} round {rnd} (no results)")
                continue

            # Drivers who raced but have no qualifying classification (no time set, crashed in Q1...)
            # must not vanish: place them behind the classified drivers, in the order they started.
            extra = [d for d in race.index if d not in set(qres["Abbreviation"])]
            extra.sort(key=lambda d: race.loc[d, "GridPosition"] if race.loc[d, "GridPosition"] > 0 else 99)  # pit lane last
            if extra:
                add = pd.DataFrame(
                    {
                        "Abbreviation": extra,
                        "TeamName": [race.loc[d, "TeamName"] for d in extra],
                        "Position": range(len(qres) + 1, len(qres) + 1 + len(extra)),
                    }
                )
                qres = pd.concat([qres, add], ignore_index=True)
                progress(f"  note: {year} round {rnd}: {len(extra)} driver(s) had no qualifying time; placed behind the classified drivers")
            qres["quali_no_time"] = qres["Abbreviation"].isin(extra)
            # Race grid: GridPosition 0 means a pit-lane start; such drivers start behind everyone who has a grid slot.
            slots = race["GridPosition"].where(race["GridPosition"] > 0)
            grid_slots = {d: float(v) for d, v in slots.items() if pd.notna(v)}
            pit_lane = set()
            if grid_slots:  # only if the source gave a grid for this race at all
                pit_lane = {d for d in race.index if d not in grid_slots}
                for d in sorted(pit_lane):
                    grid_slots[d] = max(grid_slots.values()) + 1

            gaps: dict[str, pd.Series] = {}
            qstart = names["Qualifying"]
            for session_name, column in PACE_SESSIONS.items():
                # guard: only sessions that finished before Qualifying began (no look-ahead)
                if session_name in names and names[session_name] < qstart:
                    s = _load(year, rnd, session_name, laps=True, warn=progress, messages=True)
                    if s is not None:
                        gaps[column] = best_lap_gaps(s.laps)

            sprint = pd.DataFrame()
            if "Sprint" in names:
                sp = _load(year, rnd, "Sprint", laps=False, warn=progress)
                if sp is not None:
                    sprint = _results(sp)

            n = len(qres)
            is_sprint = bool(SPRINT_SESSIONS & set(names))
            for _, q_row in qres.iterrows():
                d = q_row["Abbreviation"]
                rr = race.loc[d] if d in race.index else None
                classified = bool(rr is not None and rr["classified"])
                sp_row = sprint.loc[d] if (not sprint.empty and d in sprint.index) else None
                sprint_ok = bool(sp_row is not None and sp_row["classified"])
                sprint_grid = float(sp_row["GridPosition"]) if sp_row is not None else float("nan")
                if sprint_grid == 0:
                    sprint_grid = float(n)
                row = {
                    "year": year,
                    "round": rnd,
                    "meeting_key": year * 100 + rnd,
                    "event": str(event.get("EventName", "")),
                    "driver": d,
                    "team": q_row["TeamName"],
                    "quali_pos": int(q_row["Position"]),
                    "quali_no_time": bool(q_row["quali_no_time"]),
                    "n_drivers": n,
                    "race_pos": float(rr["pos"]) if classified else float("nan"),
                    "race_classified": classified,
                    "race_dnf": bool(rr is not None and rr["dnf"]),
                    "grid_pos": grid_slots.get(d, float("nan")),
                    "pit_lane_start": d in pit_lane,
                    "is_sprint": is_sprint,
                    "sprint_classified": sprint_ok,
                    "sprint_pos": float(sp_row["pos"]) if sprint_ok else float("nan"),
                    "sprint_grid_pos": sprint_grid,
                }
                for column in ("fp1", "fp2", "fp3", "sq"):
                    row[f"gap_{column}"] = gaps.get(column, pd.Series(dtype=float)).get(d, float("nan"))
                rows.append(row)
            progress(f"{year} round {rnd} done")
    if skipped:
        progress(f"\nSkipped (data missing or failed to load): {', '.join(skipped)}")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2022, date.today().year + 1)))
    parser.add_argument("--cache", default=str(HERE / "fastf1_cache"))
    parser.add_argument("--out", default=str(HERE / "weekends.csv"))
    args = parser.parse_args()

    Path(args.cache).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(args.cache)
    fastf1.logger.set_log_level("WARNING")
    start = time.time()
    frame = build_weekends(args.years)
    if Path(args.out).exists():
        print(f"(overwriting {args.out}; use --out to keep an existing file)")
    frame.to_csv(args.out, index=False)
    weekends = frame.groupby(["year", "round"]).ngroups if not frame.empty else 0
    print(f"\nWrote {len(frame)} driver-weekends ({weekends} weekends) to {args.out} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()