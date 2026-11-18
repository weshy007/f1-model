"""Download F1 weekend data from OpenF1 and build weekends.csv (one row per driver per weekend).

Free, no API key. Limits: 3 requests/s and 30/min, so the first run takes ~20 minutes for
2023-2026; every finished response is cached in ./cache and re-runs are fast.

    python fetch_openf1.py                 # 2023 .. current year
    python fetch_openf1.py --years 2025 2026
    python fetch_openf1.py --wait 90        # during a race weekend: retry while OpenF1 is locked
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE_URL = os.environ.get("OPENF1_BASE_URL", "https://api.openf1.org/v1")
HERE = Path(__file__).resolve().parent

# sessions that happen BEFORE Qualifying and show car/driver pace -> short column name
PACE_SESSIONS = {
    "Practice 1": "fp1",
    "Practice 2": "fp2",
    "Practice 3": "fp3",
    "Sprint Qualifying": "sq",
    "Sprint Shootout": "sq",  # the 2023 name
}
UNCACHED = {"sessions"}  # change as the season goes on


LIVE_LOCK_HELP = (
    "OpenF1 denied access (401). It blocks the API while a live F1 session is running "
    "(a race weekend is on). Options: retry after the session ends; run with --wait 90 to keep "
    "retrying; set OPENF1_TOKEN to an OAuth2 access token if you have one; or use fetch_fastf1.py, "
    "which is not affected."
)


class Client:
    """Tiny OpenF1 client: throttled, retrying, with an on-disk cache."""

    def __init__(
        self,
        cache_dir: Path = HERE / "cache",
        sleep: float = 2.2,
        base_url: str | None = None,
        wait_minutes: float = 0,
        poll_seconds: float = 60,
        token: str | None = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep = sleep
        self.base_url = base_url or BASE_URL
        self.network_calls = 0
        self.poll_seconds = poll_seconds
        self.wait_until = time.monotonic() + wait_minutes * 60  # window during which a 401 is retried
        token = token if token is not None else os.environ.get("OPENF1_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def get(self, endpoint: str, **params) -> list[dict]:
        key = hashlib.sha1(f"{self.base_url}/{endpoint}?{sorted(params.items())}".encode()).hexdigest()
        cache_file = self.cache_dir / f"{endpoint}_{key[:16]}.json"
        if endpoint not in UNCACHED and cache_file.exists():
            return json.loads(cache_file.read_text())

        last_error: object = None
        attempt = 0
        while attempt < 6:
            if self.sleep:
                time.sleep(self.sleep)
            self.network_calls += 1
            try:
                response = requests.get(f"{self.base_url}/{endpoint}", params=params, headers=self.headers, timeout=90)
            except requests.RequestException as error:
                last_error = error
                attempt += 1
                time.sleep(5 * attempt)
                continue
            if response.status_code == 401:  # live-session lock: wait it out if asked to, else explain
                if time.monotonic() < self.wait_until:
                    print(f"  OpenF1 is locked during the live session; checking again in {self.poll_seconds:.0f}s ...")
                    time.sleep(self.poll_seconds)
                    continue
                raise RuntimeError(LIVE_LOCK_HELP)
            if response.status_code == 429:  # rate limited: wait as told, then retry
                time.sleep(float(response.headers.get("Retry-After", 20)))
                attempt += 1
                continue
            if response.status_code == 404 and "No results" in response.text:
                return []  # OpenF1 answers "no data" with a 404; not cached, it may appear later
            if response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                attempt += 1
                time.sleep(5 * attempt)
                continue
            response.raise_for_status()
            data = response.json()
            if data and endpoint not in UNCACHED:  # never cache emptiness (future sessions)
                cache_file.write_text(json.dumps(data))
            return data
        raise RuntimeError(f"OpenF1 request failed for {endpoint} {params}: {last_error}")


def best_lap_gaps(laps: pd.DataFrame) -> pd.Series:
    """Each driver's best flying lap as % slower than the session's best (0 = fastest)."""
    if laps.empty or "lap_duration" not in laps:
        return pd.Series(dtype=float)
    d = laps.copy()
    d["lap_duration"] = pd.to_numeric(d["lap_duration"], errors="coerce")
    if "is_pit_out_lap" in d:
        d = d[~d["is_pit_out_lap"].fillna(False).astype(bool)]
    d = d[d["lap_duration"].notna() & (d["lap_duration"] > 0)]
    if d.empty:
        return pd.Series(dtype=float)
    best = d.groupby("driver_number")["lap_duration"].min()
    return (best / best.min() - 1) * 100


def _positions(records: list[dict]) -> pd.Series:
    """driver_number -> numeric position from a session_result / starting_grid response."""
    frame = pd.DataFrame(records)
    if frame.empty or "position" not in frame:
        return pd.Series(dtype=float)
    frame["position"] = pd.to_numeric(frame["position"], errors="coerce")
    return frame.dropna(subset=["position"]).drop_duplicates("driver_number").set_index("driver_number")["position"]


def build_weekends(client: Client, years: list[int], progress=print) -> pd.DataFrame:
    rows: list[dict] = []
    for year in years:
        sessions = pd.DataFrame(client.get("sessions", year=year))
        if sessions.empty:
            progress(f"{year}: no sessions")
            continue
        sessions["date_start"] = pd.to_datetime(sessions["date_start"], utc=True, format="ISO8601")
        if "is_cancelled" in sessions:
            sessions = sessions[~sessions["is_cancelled"].fillna(False).astype(bool)]
        meetings = sorted(sessions.groupby("meeting_key"), key=lambda kv: kv[1]["date_start"].min())

        rnd = 0
        for meeting_key, grp in meetings:
            by_name = grp.drop_duplicates("session_name").set_index("session_name")
            if not {"Qualifying", "Race"} <= set(by_name.index):
                continue  # testing, or incomplete weekend
            qkey, rkey = int(by_name.loc["Qualifying", "session_key"]), int(by_name.loc["Race", "session_key"])
            qres = pd.DataFrame(client.get("session_result", session_key=qkey))
            rres = pd.DataFrame(client.get("session_result", session_key=rkey))
            if qres.empty or rres.empty:
                continue  # not run yet
            qres["position"] = pd.to_numeric(qres["position"], errors="coerce")
            qres = qres.dropna(subset=["position"])
            drivers = pd.DataFrame(client.get("drivers", session_key=qkey)).drop_duplicates("driver_number")
            info = drivers.set_index("driver_number")[["name_acronym", "team_name"]]

            gaps: dict[str, pd.Series] = {}
            qstart = by_name.loc["Qualifying", "date_start"]
            for session_name, column in PACE_SESSIONS.items():
                # guard: only sessions that finished before Qualifying began (no look-ahead)
                if session_name in by_name.index and by_name.loc[session_name, "date_start"] < qstart:
                    laps = pd.DataFrame(client.get("laps", session_key=int(by_name.loc[session_name, "session_key"])))
                    gaps[column] = best_lap_gaps(laps)

            race_grid = _positions(client.get("starting_grid", session_key=rkey))
            sprint_res, sprint_grid = pd.DataFrame(), pd.Series(dtype=float)
            if "Sprint" in by_name.index:
                skey = int(by_name.loc["Sprint", "session_key"])
                sprint_res = pd.DataFrame(client.get("session_result", session_key=skey))
                if not sprint_res.empty:
                    sprint_grid = _positions(client.get("starting_grid", session_key=skey))
                    sprint_res = sprint_res.set_index("driver_number")

            rnd += 1
            race_session = by_name.loc["Race"]
            event_name = next((str(race_session[c]) for c in ("circuit_short_name", "location", "country_name") if c in race_session.index and pd.notna(race_session[c])), "")
            race = rres.set_index("driver_number")
            # Drivers who raced but have no qualifying classification (no time set, crashed in Q1...)
            # must not vanish: place them behind the classified drivers, in the order they started.
            extra = [n for n in race.index if n not in set(qres["driver_number"])]
            extra.sort(key=lambda n: race_grid.get(n, float("inf")))
            if extra:
                add = pd.DataFrame({"driver_number": extra, "position": range(len(qres) + 1, len(qres) + 1 + len(extra))})
                qres = pd.concat([qres, add], ignore_index=True)
                progress(f"  note: {len(extra)} driver(s) had no qualifying time; placed behind the classified drivers")
            qres["quali_no_time"] = qres["driver_number"].isin(extra)
            # Race grid: a driver with no grid slot (pit-lane start, or not listed) starts behind everyone who has one.
            grid_slots = {n: float(race_grid[n]) for n in race.index if n in race_grid.index}
            pit_lane = set()
            if grid_slots:  # only if the source gave a grid for this race at all
                pit_lane = {n for n in race.index if n not in grid_slots}
                for k, n in enumerate(sorted(pit_lane), start=1):
                    grid_slots[n] = max(grid_slots.values()) + 1
            for _, q in qres.iterrows():
                number = q["driver_number"]
                if number not in info.index:
                    continue
                r = race.loc[number] if number in race.index else None
                classified = bool(r is not None and not (r.get("dnf") or r.get("dns") or r.get("dsq")))
                row = {
                    "year": year,
                    "round": rnd,
                    "meeting_key": meeting_key,
                    "event": event_name,
                    "driver": info.loc[number, "name_acronym"],
                    "team": info.loc[number, "team_name"],
                    "quali_pos": int(q["position"]),
                    "quali_no_time": bool(q["quali_no_time"]),
                    "n_drivers": len(qres),
                    "race_pos": float(r["position"]) if classified else float("nan"),
                    "race_classified": classified,
                    "race_dnf": bool(r is not None and r.get("dnf")),
                    "grid_pos": grid_slots.get(number, float("nan")),
                    "pit_lane_start": number in pit_lane,
                    "is_sprint": "Sprint Qualifying" in by_name.index or "Sprint Shootout" in by_name.index,
                }
                sp = sprint_res.loc[number] if number in sprint_res.index else None
                sprint_ok = bool(sp is not None and not (sp.get("dnf") or sp.get("dns") or sp.get("dsq")))
                row["sprint_classified"] = sprint_ok
                row["sprint_pos"] = float(sp["position"]) if sprint_ok else float("nan")
                row["sprint_grid_pos"] = sprint_grid.get(number, float("nan"))
                for column in ("fp1", "fp2", "fp3", "sq"):
                    row[f"gap_{column}"] = gaps.get(column, pd.Series(dtype=float)).get(number, float("nan"))
                rows.append(row)
            progress(f"{year} round {rnd}: {by_name.loc['Race', 'session_key']} done ({client.network_calls} calls so far)")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2023, date.today().year + 1)))
    parser.add_argument("--sleep", type=float, default=2.2, help="seconds between requests (rate limit)")
    parser.add_argument("--wait", type=float, default=0, metavar="MINUTES", help="keep retrying for this long if OpenF1 is locked by a live session")
    parser.add_argument("--out", default=str(HERE / "weekends.csv"))
    args = parser.parse_args()

    frame = build_weekends(Client(sleep=args.sleep, wait_minutes=args.wait), args.years)
    frame.to_csv(args.out, index=False)
    weekends = frame.groupby(["year", "round"]).ngroups if not frame.empty else 0
    print(f"\nWrote {len(frame)} driver-weekends ({weekends} weekends) to {args.out}")


if __name__ == "__main__":
    main()