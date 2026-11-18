"""Self-test: runs the whole pipeline against a fake OpenF1 server (no internet needed).

It plants a known signal (practice pace reflects true car/driver speed) and a control with no
signal, and checks that theory_test finds the first and does not hallucinate the second.
It also checks there is no look-ahead, that sessions after Qualifying are ignored, and that
the cache works.

    python selftest.py
"""

from __future__ import annotations

import json
import tempfile
import types
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

import fetch_openf1 as fetch
import race_test as rt
import theory_test as tt

YEARS = (2023, 2024, 2025)
WEEKENDS = 12
SPRINT_WEEKENDS = {3, 8}
ODD_FP3_WEEKEND = 5  # Practice 3 scheduled AFTER qualifying: the fetcher must ignore it


class World:
    """Synthetic F1 seasons in the documented OpenF1 response formats."""

    def __init__(self, practice_signal: bool, volatile: bool = True, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.sessions, self.drivers, self.laps, self.results, self.grids = [], {}, {}, {}, {}
        skill = rng.normal(0, 0.35, 20)  # driver skill persists across seasons
        key = 1000
        for year in YEARS:
            team_strength = rng.normal(0, 1.0, 10)  # car strength RESETS every season
            # a testing meeting (no Qualifying) that must be skipped
            self.sessions.append(self._session(key := key + 1, 99, year, "Day 1", datetime(year, 2, 20, 9, tzinfo=timezone.utc)))
            for w in range(WEEKENDS + 1):  # the last weekend is "in the future": no results yet
                team_strength = team_strength + rng.normal(0, 0.15, 10)  # small drift
                if volatile:  # upgrades: some cars jump in speed between weekends, form cannot see it coming
                    jumped = rng.random(10) < 0.4  # deliberately strong: this checks the detector, not the real-world size
                    team_strength = team_strength + np.where(jumped, rng.normal(0, 1.2, 10), 0.0)
                perf = np.repeat(team_strength, 2) + skill
                day = datetime(year, 3, 1, tzinfo=timezone.utc) + timedelta(days=14 * w)
                meeting = year * 100 + w
                sprint = w in SPRINT_WEEKENDS
                plan = (
                    [("Practice 1", 0, 11), ("Sprint Qualifying", 0, 15), ("Sprint", 1, 11), ("Qualifying", 1, 15), ("Race", 2, 14)]
                    if sprint
                    else [("Practice 1", 0, 11), ("Practice 2", 0, 15), ("Practice 3", 1, 11), ("Qualifying", 1, 15), ("Race", 2, 14)]
                )
                if w == ODD_FP3_WEEKEND:
                    plan[2] = ("Practice 3", 2, 20)  # after qualifying
                keys = {}
                for name, d, hour in plan:
                    key += 1
                    keys[name] = key
                    self.sessions.append(self._session(key, meeting, year, name, day + timedelta(days=d, hours=hour)))
                self.drivers[keys["Qualifying"]] = [
                    {"driver_number": i + 1, "name_acronym": f"D{i:02d}", "team_name": f"Team{i // 2:02d}"} for i in range(20)
                ]
                if w == WEEKENDS:
                    continue  # future weekend: sessions exist, results/laps do not
                scale = 0.35 if practice_signal else 1.0
                for name in ("Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying"):
                    if name in keys:
                        p = perf + rng.normal(0, scale, 20) if practice_signal else rng.normal(0, 1.0, 20)
                        self.laps[keys[name]] = self._laps(rng, p)
                quali = perf + rng.normal(0, 0.5, 20)
                race = 0.5 * quali + 0.5 * perf + rng.normal(0, 0.8, 20)
                dnf = rng.random(20) < 0.08
                self.results[keys["Qualifying"]] = self._result(quali, np.zeros(20, bool))
                self.results[keys["Race"]] = self._result(race, dnf)
                order = list(np.argsort(-quali))  # race grid = qualifying order, with an occasional grid penalty
                if rng.random() < 0.3:
                    i = int(rng.integers(0, 15))
                    order.insert(i + 3, order.pop(i))
                self.grids[keys["Race"]] = [{"driver_number": int(d + 1), "position": pos + 1} for pos, d in enumerate(order)]
                if sprint:
                    sq = perf + rng.normal(0, 0.5, 20)
                    sprint_score = 0.6 * sq + 0.4 * perf + rng.normal(0, 0.8, 20)
                    self.results[keys["Sprint"]] = self._result(sprint_score, rng.random(20) < 0.04)
                    self.grids[keys["Sprint"]] = [{"driver_number": int(d + 1), "position": pos + 1} for pos, d in enumerate(np.argsort(-sq))]

    @staticmethod
    def _session(key, meeting, year, name, start):
        return {
            "session_key": key, "meeting_key": meeting, "year": year, "session_name": name,
            "session_type": name, "date_start": start.isoformat(), "is_cancelled": False,
            "location": f"City{meeting % 100}",
        }  # fmt: skip

    @staticmethod
    def _laps(rng, perf):
        rows = []
        for i, p in enumerate(perf):
            best = 90.0 * (1 - 0.004 * p)
            rows.append({"driver_number": i + 1, "lap_number": 1, "lap_duration": best * 1.25, "is_pit_out_lap": True})
            rows.append({"driver_number": i + 1, "lap_number": 2, "lap_duration": None, "is_pit_out_lap": False})
            rows.append({"driver_number": i + 1, "lap_number": 3, "lap_duration": best, "is_pit_out_lap": False})
            for lap in range(4, 8):
                rows.append({"driver_number": i + 1, "lap_number": lap, "lap_duration": best * (1 + rng.uniform(0.003, 0.04)), "is_pit_out_lap": False})
        return rows

    @staticmethod
    def _result(score, dnf):
        order = np.argsort(-np.where(dnf, -99, score))
        return [
            {"driver_number": int(i + 1), "position": pos + 1, "dnf": bool(dnf[i]), "dns": False, "dsq": False}
            for pos, i in enumerate(order)
        ]

    def query(self, endpoint, q):
        if endpoint == "sessions":
            return [s for s in self.sessions if s["year"] == int(q["year"])]
        key = int(q.get("session_key", 0))
        if endpoint == "drivers":
            return self.drivers.get(key, [])
        if endpoint == "laps":
            return self.laps.get(key, [])
        if endpoint == "starting_grid":
            return self.grids.get(key, [])
        if endpoint == "session_result":
            return self.results.get(key, [])
        return []


def serve(world: World):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if getattr(world, "locked_requests", 0) > 0:  # a live session is running: OpenF1 answers 401
                world.locked_requests -= 1
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"detail":"live session in progress"}')
                return
            url = urlparse(self.path)
            data = world.query(url.path.rsplit("/", 1)[-1], {k: v[0] for k, v in parse_qs(url.query).items()})
            body = json.dumps(data if data else {"detail": "No results found."}).encode()
            self.send_response(200 if data else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def build(practice_signal: bool, volatile: bool = True):
    world = World(practice_signal, volatile)
    server, url = serve(world)
    try:
        with tempfile.TemporaryDirectory() as cache:
            client = fetch.Client(cache_dir=Path(cache), sleep=0, base_url=url)
            frame = fetch.build_weekends(client, list(YEARS), progress=lambda *_: None)
            first_calls = client.network_calls
            before = client.network_calls
            again = fetch.build_weekends(client, list(YEARS), progress=lambda *_: None)
            second_calls = client.network_calls - before
    finally:
        server.shutdown()
    pd.testing.assert_frame_equal(frame, again)
    return frame, first_calls, second_calls


def fake_fastf1(world: World):
    """A stand-in for the fastf1 package, built from the same synthetic season (documented column names)."""
    by_year: dict[int, list[dict]] = {}
    for s in world.sessions:
        by_year.setdefault(s["year"], []).append(s)

    def meetings(year):
        grouped: dict[int, list[dict]] = {}
        for s in by_year[year]:
            grouped.setdefault(s["meeting_key"], []).append(s)
        real = [(k, v) for k, v in grouped.items() if any(x["session_name"] == "Qualifying" for x in v)]
        return sorted(real, key=lambda kv: min(x["date_start"] for x in kv[1]))

    def get_event_schedule(year, include_testing=False, **kwargs):
        rows = []
        for rnd, (_, sess) in enumerate(meetings(year), start=1):
            sess = sorted(sess, key=lambda x: x["date_start"])
            row = {"RoundNumber": rnd, "EventName": f"GP{rnd}", "EventFormat": "conventional"}
            for i, x in enumerate(sess[:5], start=1):
                row[f"Session{i}"] = x["session_name"]
                row[f"Session{i}DateUtc"] = pd.Timestamp(x["date_start"]).tz_convert("UTC").tz_localize(None)
            rows.append(row)
        return pd.DataFrame(rows)

    def get_session(year, rnd, name, **kwargs):
        _, sess = meetings(year)[rnd - 1]
        key = next(x["session_key"] for x in sess if x["session_name"] == name)
        qkey = next(x["session_key"] for x in sess if x["session_name"] == "Qualifying")
        drivers = {d["driver_number"]: d for d in world.drivers[qkey]}
        grid = {g["driver_number"]: g["position"] for g in world.grids.get(key, [])}
        results = pd.DataFrame(
            [
                {
                    "Abbreviation": drivers[r["driver_number"]]["name_acronym"],
                    "TeamName": drivers[r["driver_number"]]["team_name"],
                    "Position": float(r["position"]),
                    "ClassifiedPosition": "R" if r["dnf"] else str(r["position"]),
                    "GridPosition": float(grid.get(r["driver_number"], np.nan)),
                }
                for r in world.results.get(key, [])
            ],
            columns=["Abbreviation", "TeamName", "Position", "ClassifiedPosition", "GridPosition"],
        )
        laps = pd.DataFrame(world.laps.get(key, []))
        if not laps.empty:
            laps = pd.DataFrame(
                {
                    "Driver": laps["driver_number"].map(lambda n: drivers[n]["name_acronym"]),
                    "LapTime": pd.to_timedelta(laps["lap_duration"].astype(float), unit="s"),
                    "PitOutTime": laps["is_pit_out_lap"].map(lambda v: pd.Timedelta(seconds=1) if v else pd.NaT),
                    "PitInTime": pd.NaT,
                    "Deleted": False,
                }
            )
        return types.SimpleNamespace(results=results, laps=laps, load=lambda **kw: None)

    return types.SimpleNamespace(get_event_schedule=get_event_schedule, get_session=get_session)


def main_fastf1_checks() -> None:
    try:
        import fetch_fastf1 as ff
    except SystemExit:
        print("SKIP  FastF1 checks (pip install fastf1 to run them)")
        return
    world = World(practice_signal=True)
    server, url = serve(world)
    try:
        with tempfile.TemporaryDirectory() as cache:
            from_openf1 = fetch.build_weekends(fetch.Client(cache_dir=Path(cache), sleep=0, base_url=url), list(YEARS), progress=lambda *_: None)
    finally:
        server.shutdown()
    ff.fastf1 = fake_fastf1(world)
    from_fastf1 = ff.build_weekends(list(YEARS), progress=lambda *_: None, now=pd.Timestamp("2030-01-01"))
    cols = ["year", "round", "driver", "team", "quali_pos", "n_drivers", "race_pos", "race_classified", "race_dnf",
            "grid_pos", "is_sprint", "sprint_classified", "sprint_pos", "sprint_grid_pos", "gap_fp1", "gap_fp2", "gap_fp3", "gap_sq"]  # fmt: skip
    a = from_openf1[cols].sort_values(["year", "round", "driver"]).reset_index(drop=True)
    b = from_fastf1[cols].sort_values(["year", "round", "driver"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-9)
    check(from_fastf1["event"].str.startswith("GP").all(), "FastF1 backend records the event name")
    check(True, f"FastF1 backend produces the same weekends.csv as OpenF1 ({len(b)} driver-weekends, every column equal)")

    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "AAA", "BBB", "BBB"],
            "LapTime": pd.to_timedelta([80.0, 81.0, 81.5, 79.0], unit="s"),
            "PitOutTime": [pd.NaT, pd.NaT, pd.NaT, pd.NaT],
            "PitInTime": [pd.NaT, pd.NaT, pd.NaT, pd.NaT],
            "Deleted": [False, False, False, True],  # BBB's 79.0 s was deleted (track limits)
        }
    )
    g = ff.best_lap_gaps(laps)
    check(g["AAA"] == 0 and abs(g["BBB"] - (81.5 / 80 - 1) * 100) < 1e-9, "FastF1 best-lap gaps ignore deleted laps")


def main_lock_checks() -> None:
    world = World(practice_signal=True)
    world.locked_requests = 3  # OpenF1 is "in a live session" for the next 3 requests
    server, url = serve(world)
    try:
        with tempfile.TemporaryDirectory() as cache:
            try:
                fetch.Client(cache_dir=Path(cache), sleep=0, base_url=url).get("sessions", year=2023)
                refused = None
            except RuntimeError as error:
                refused = str(error)
            check(refused is not None and "401" in refused and "live" in refused and "fetch_fastf1" in refused, "a live-session 401 stops with a clear explanation and the alternatives")
            waiting = fetch.Client(cache_dir=Path(cache), sleep=0, base_url=url, wait_minutes=1, poll_seconds=0.01)
            check(len(waiting.get("sessions", year=2023)) > 0, "with --wait the client retries through the lock and then succeeds")
            token_client = fetch.Client(cache_dir=Path(cache), sleep=0, base_url=url, token="abc")
            check(token_client.headers == {"Authorization": "Bearer abc"}, "OPENF1_TOKEN is sent as a Bearer token")
    finally:
        server.shutdown()



def check(condition: bool, message: str) -> None:
    print(("PASS  " if condition else "FAIL  ") + message)
    if not condition:
        raise SystemExit(1)


def main() -> None:
    # ---- fetcher ----
    raw, first, second = build(practice_signal=True)
    weekends = raw.groupby(["year", "round"]).ngroups
    check(weekends == len(YEARS) * WEEKENDS, f"fetcher keeps {weekends} finished weekends, skipping testing and not-yet-run ones")
    check(raw["driver"].nunique() == 20 and raw["n_drivers"].eq(20).all(), "20 drivers per weekend, ids from the drivers endpoint")
    check(second < first / 5, f"cache works: {first} network calls first run, {second} on the second (only the always-fresh ones)")
    sprint = raw[raw["is_sprint"]]
    check(sprint["gap_fp2"].isna().all() and sprint["gap_sq"].notna().all(), "sprint weekends use Practice 1 + Sprint Qualifying, no FP2/FP3")
    odd = raw[(raw["year"] == YEARS[0]) & (raw["round"] == ODD_FP3_WEEKEND + 1)]
    check(odd["gap_fp3"].isna().all(), "a Practice 3 that starts after Qualifying is ignored (no look-ahead)")
    check(raw.loc[raw["race_classified"], "race_pos"].notna().all() and raw.loc[~raw["race_classified"], "race_pos"].isna().all(), "retired drivers have no race position")
    gaps = tt.add_features(raw)
    check(raw["gap_fp1"].min() == 0 and (raw["gap_fp1"].dropna() < 20).all(), "best-lap gaps start at 0% and ignore pit-out laps (+25%) and missing laps")

    # ---- parsing of records copied verbatim from the OpenF1 docs (extra array fields included) ----
    doc_laps = pd.DataFrame([
        {"date_start": "2023-09-16T13:59:07.606000+00:00", "driver_number": 63, "duration_sector_1": 26.966,
         "duration_sector_2": 38.657, "duration_sector_3": 26.12, "i1_speed": 307, "i2_speed": 277,
         "is_pit_out_lap": False, "lap_duration": 91.743, "lap_number": 8, "meeting_key": 1219,
         "segments_sector_1": [2049, 2049, 2049, 2051, 2049, 2051, 2049, 2049], "segments_sector_2": [2049] * 8,
         "segments_sector_3": [2048, 2048, 2048, 2048, 2048, 2064, 2064, 2064], "session_key": 9161, "st_speed": 298},
        {"driver_number": 1, "lap_duration": 90.5, "is_pit_out_lap": False, "lap_number": 3},
        {"driver_number": 1, "lap_duration": 80.0, "is_pit_out_lap": True, "lap_number": 1},
    ])  # fmt: skip
    g = fetch.best_lap_gaps(doc_laps)
    check(abs(g[63] - (91.743 / 90.5 - 1) * 100) < 1e-9 and g[1] == 0, "doc-format lap records (with segment arrays and a pit-out lap) parse correctly")

    # ---- A. cars change between weekends (upgrades) and practice shows it: must be found ----
    signal = tt.run(raw, min_train=100)
    text, info = tt.verdict(signal["per"])
    print(tt.report(signal))
    check(text.startswith("SUPPORTED") and info["mean"] > 0.05, f"A. volatile cars + informative practice: detected (gain {info['mean']:+.3f}, CI low {info['low']:+.3f})")

    table = tt.session_table(signal["df"], 100)
    check({"FP1", "FP2", "FP3", "SQ"} >= set(table["session"]) and len(table) >= 3, f"per-session table covers {sorted(table['session'])}")
    check((table["session_pace"] > table["form"]).all(), "A. every planted-signal session beats form on its own weekends")
    check(signal["per"][["top10_hit", "pole_hit"]].notna().all().all() and "top-10 hit" in tt.report(signal), "top-10 and pole hit rates are reported")

    # ---- B. cars barely change: form is already enough, so practice should add little ----
    stable_raw, *_ = build(practice_signal=True, volatile=False)
    stable = tt.run(stable_raw, min_train=100)
    text_s, info_s = tt.verdict(stable["per"])
    check(info_s["mean"] < info["mean"] and not text_s.startswith("SUPPORTED"), f"B. stable cars + informative practice: small gain, not 'supported' (gain {info_s['mean']:+.3f}, {text_s.split(':')[0]})")

    # ---- C. cars change but practice is pure noise: must NOT be reported as helpful ----
    control_raw, *_ = build(practice_signal=False, volatile=True)
    control = tt.run(control_raw, min_train=100)
    text_c, info_c = tt.verdict(control["per"])
    check(not text_c.startswith("SUPPORTED"), f"C. volatile cars + noise practice: not reported as helpful (gain {info_c['mean']:+.3f}, {text_c.split(':')[0]})")

    # ---- race and sprint targets ----
    check({"grid_pos", "race_dnf", "sprint_pos", "sprint_grid_pos"} <= set(raw.columns), "fetcher adds race grid, DNF flag and Sprint columns")
    check(raw.loc[raw["is_sprint"], "sprint_pos"].notna().any() and raw.loc[~raw["is_sprint"], "sprint_pos"].isna().all(), "Sprint results only on Sprint weekends")
    check((raw["grid_pos"] != raw["quali_pos"]).any(), "race grid differs from qualifying order where penalties apply")
    rsignal = rt.run(raw, min_train=100)
    print(rt.report(rsignal))
    rp = rsignal["race"]
    practice_gain = tt.paired_gap(rp, "B: form+practice", "A: form only")
    grid_gain = tt.paired_gap(rp, "C: grid+form+practice", "B: form+practice")
    check(practice_gain["mean"] > 0.02 and practice_gain["low"] > 0, f"race: practice adds value before qualifying when cars change ({practice_gain['mean']:+.3f})")
    check(grid_gain["mean"] > 0 and grid_gain["low"] > 0, f"race: knowing the grid adds further value ({grid_gain['mean']:+.3f})")
    check(not rsignal["sprint"].empty, f"sprint table produced ({rsignal['sprint']['t'].nunique()} weekends)")
    rcontrol = rt.run(control_raw, min_train=100)
    cg = tt.paired_gap(rcontrol["race"], "B: form+practice", "A: form only")
    check(cg["mean"] < 0.02, f"race control (noise practice): no real gain ({cg['mean']:+.3f})")

    # ---- replaying a past race (predict_race.py) ----
    import predict_race as pr

    check("event" in raw.columns and raw["event"].str.startswith("City").all(), "weekends.csv carries an event name")
    listing = pr.list_weekends(raw)
    check(len(listing) == len(YEARS) * WEEKENDS and {"year", "round", "event"} <= set(listing.columns), "--list shows every weekend")
    replay = pr.analyze(raw, min_train=100)
    meta, tbl = replay["meta"], replay["table"]
    check((meta["year"], meta["round"]) == (YEARS[-1], WEEKENDS), "default replays the most recent weekend")
    check(len(tbl) == 20 and all(sorted(tbl[f"pred_{k}"]) == list(range(1, 21)) for k in ("pre", "lock", "post", "grid")), "predicted positions are a clean 1..20 order at every stage")
    text = pr.render(replay)
    check(all(k in text for k in ("HOW GOOD WAS IT", "VERSUS OTHER WEEKENDS", "BIGGEST MISSES")) and "City" in text, "report has the comparison sections and the event name")
    tampered_race = raw.copy()
    own = (tampered_race["year"] == YEARS[-1]) & (tampered_race["round"] == WEEKENDS)
    tampered_race.loc[own, ["race_pos", "quali_pos"]] = [1.0, 1]  # rewrite the replayed race's own results
    replay2 = pr.analyze(tampered_race, min_train=100)
    pcols = ["pred_pre", "pred_lock", "pred_post", "pred_grid"]
    pd.testing.assert_frame_equal(replay["table"].set_index("driver")[pcols].sort_index(), replay2["table"].set_index("driver")[pcols].sort_index())
    check(not replay["table"]["actual"].equals(replay2["table"]["actual"]), "rewriting the replayed race's own result does not change its predictions (only the 'actual' column)")
    picked = pr.analyze(raw, YEARS[1], 6, min_train=100)
    check((picked["meta"]["year"], picked["meta"]["round"]) == (YEARS[1], 6), "an explicit --year/--round is replayed")
    for (y, r), expected in [((1999, 1), "No weekend"), ((YEARS[0], 1), "too early")]:
        try:
            pr.analyze(raw, y, r, min_train=100)
            message = ""
        except ValueError as error:
            message = str(error)
        check(expected in message, f"replaying {y} round {r} gives a clear message ('{expected}')")
    sprint_replay = pr.analyze(raw, target="sprint", min_train=100)
    check(sprint_replay["meta"]["target"] == "sprint" and sprint_replay["table"]["actual"].notna().any() and "SPRINT" in pr.render(sprint_replay), "the most recent Sprint can be replayed")

    # ---- no look-ahead: rewriting the final weekends must not change anything earlier ----
    feats = tt.RIDGE_FEATURES
    cut = raw[["year", "round"]].drop_duplicates().iloc[-5:]
    tampered = raw.copy()
    late = tampered.set_index(["year", "round"]).index.isin(list(map(tuple, cut.to_numpy())))
    tampered.loc[late, "quali_pos"] = tampered.loc[late, "n_drivers"] + 1 - tampered.loc[late, "quali_pos"]
    tampered.loc[late, ["gap_fp1", "gap_fp2", "gap_fp3", "gap_sq"]] = 3.0
    a, b = tt.add_features(raw), tt.add_features(tampered)
    last_t = a["t"].max() - 5
    early = a["t"] <= last_t
    np.testing.assert_allclose(a.loc[early, feats].to_numpy(), b.loc[early, feats].to_numpy(), equal_nan=True)
    pa, pb = tt.walk_forward_ridge(a, feats, 100), tt.walk_forward_ridge(b, feats, 100)
    np.testing.assert_allclose(pa[early].to_numpy(), pb[early].to_numpy(), equal_nan=True)
    tampered_race = raw.copy()
    tampered_race.loc[late, ["race_pos", "grid_pos", "sprint_pos"]] = 1.0
    ra, rb = rt.add_race_features(raw), rt.add_race_features(tampered_race)
    race_cols = rt.FORM  # features built from earlier results must not see the rewritten future
    np.testing.assert_allclose(ra.loc[early, race_cols].to_numpy(), rb.loc[early, race_cols].to_numpy(), equal_nan=True)
    wa = tt.walk_forward_ridge(ra, rt.FORM + rt.PRACTICE + rt.GRID, 100, target="r_pct")
    wb = tt.walk_forward_ridge(rb, rt.FORM + rt.PRACTICE + rt.GRID, 100, target="r_pct")
    np.testing.assert_allclose(wa[early].to_numpy(), wb[early].to_numpy(), equal_nan=True)
    check(True, "features and walk-forward predictions for earlier weekends are unchanged when the future is rewritten")

    main_lock_checks()
    main_fastf1_checks()

    print("\nALL SELF-TESTS PASSED")
    del gaps


if __name__ == "__main__":
    main()