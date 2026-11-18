"""Replay a past race: predict it using only what was known BEFORE it, then compare with what happened.

The models are fitted only on earlier weekends and use only information available at each moment:

  pre   (A) before practice          recent form of drivers and teams
  lock  (B) after practice, pre-quali  form + practice pace      <- the F1 Fantasy lineup lock
  post  (C) after qualifying           grid + form + practice pace
  grid      the plain starting grid (the benchmark to beat)

    python predict_race.py                      # the most recent race in weekends.csv
    python predict_race.py --list               # which weekends can be replayed
    python predict_race.py --year 2026 --round 12
    python predict_race.py --sprint             # the most recent Sprint instead of the race
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import race_test as rt

STAGES = {"pre": "A: form only", "lock": "B: form+practice", "post": "C: grid+form+practice"}
STAGE_TEXT = {
    "pre": "A  form only (before practice)",
    "lock": "B  form + practice (before qualifying)",
    "post": "C  grid + form + practice (after qualifying)",
    "grid": "   plain starting grid (benchmark)",
}


def _columns(target: str) -> dict:
    if target == "sprint":
        return {"pos": "sprint_pos", "cls": "sprint_classified", "pct": "s_pct", "grid": "sprint_grid_pos"}
    return {"pos": "race_pos", "cls": "race_classified", "pct": "r_pct", "grid": "grid_pos"}


def list_weekends(raw: pd.DataFrame) -> pd.DataFrame:
    cols = ["year", "round"] + (["event"] if "event" in raw.columns else [])
    out = raw.drop_duplicates(["year", "round"])[cols].sort_values(["year", "round"]).reset_index(drop=True)
    if "is_sprint" in raw.columns:
        out["sprint"] = raw.groupby(["year", "round"])["is_sprint"].first().reindex(pd.MultiIndex.from_frame(out[["year", "round"]])).to_numpy()
    return out


def _score(rank: pd.Series, g: pd.DataFrame, cols: dict) -> dict:
    """How one predicted order did against the real result (drivers who finished)."""
    ok = g[g[cols["cls"]].astype(bool) & g[cols["pos"]].notna()]
    actual = ok[cols["pos"]]
    predicted = rank.loc[ok.index]
    top = lambda s, k: set(s.index[s <= k])  # noqa: E731
    actual_rank = actual.rank(method="first")
    return {
        "order": stats.spearmanr(predicted, actual)[0],
        "places_off": float((predicted - actual).abs().mean()),
        "within2": float(((predicted - actual).abs() <= 2).mean()),
        "winner_pred": g.loc[rank.idxmin(), "driver"],
        "winner_ok": bool(rank.idxmin() == actual.idxmin()),
        "podium": len(top(rank, 3) & top(actual_rank, 3)),
        "top10": len(top(rank, 10) & top(actual_rank, 10)),
    }


def analyze(raw: pd.DataFrame, year: int | None = None, rnd: int | None = None, target: str = "race",
            stage: str = "lock", min_train: int = 150) -> dict:  # fmt: skip
    cols = _columns(target)
    result = rt.run(raw, min_train)
    df = result["df"]
    preds = dict(result["preds"] if target == "race" else result["sprint_preds"])
    if not preds:
        raise ValueError("This data has no Sprint weekends." if target == "sprint" else "No predictions could be made.")
    labels = list(STAGES.values()) + ["C: grid only"]
    ready = [t for t in sorted(df["t"].unique()) if all(not preds[k].loc[df["t"] == t].isna().any() for k in labels)]
    if target == "sprint":
        ready = [t for t in ready if df.loc[df["t"] == t, "sprint_weekend"].any()]

    if year is None:
        if not ready:
            raise ValueError(f"Not enough earlier weekends to train on yet (needs about {min_train} driver-weekends).")
        t = ready[-1]
    else:
        match = df[(df["year"] == year) & (df["round"] == rnd)]
        if match.empty:
            raise ValueError(f"No weekend {year} round {rnd} in the data. Use --list to see what is available.")
        t = int(match["t"].iloc[0])
        if t not in ready:
            raise ValueError(
                f"{year} round {rnd} cannot be replayed: it is too early to have {min_train} driver-weekends of earlier "
                "history to train on" + (", or it has no Sprint." if target == "sprint" else ".")
            )

    g = df[df["t"] == t].copy()
    ranks = {key: preds[label].loc[g.index].rank(method="first").astype(int) for key, label in STAGES.items()}
    ranks["grid"] = preds["C: grid only"].loc[g.index].rank(method="first").astype(int)

    table = pd.DataFrame(
        {
            "driver": g["driver"], "team": g["team"],
            "actual": g[cols["pos"]].where(g[cols["cls"]].astype(bool)),
            "grid": g[cols["grid"]].fillna(g["quali_pos"]),
            **{f"pred_{k}": v for k, v in ranks.items()},
        }
    )  # fmt: skip
    table["error"] = table[f"pred_{stage}"] - table["actual"]
    table = table.sort_values(["actual", "pred_lock"], na_position="last").reset_index(drop=True)

    scores = {k: _score(v, g, cols) for k, v in ranks.items()}
    # context: how did this weekend rank among all weekends that can be scored?
    everything = rt.evaluate_order(df, preds, cols["pos"], cols["pct"])
    context = {}
    for key, label in {**STAGES, "grid": "C: grid only"}.items():
        values = everything[everything["predictor"] == label]["spearman"]
        context[key] = {"mean": float(values.mean()), "percentile": float((values < scores[key]["order"]).mean()), "n": len(values)}

    event = str(g["event"].iloc[0]) if "event" in g.columns and pd.notna(g["event"].iloc[0]) else ""
    return {
        "table": table, "scores": scores, "context": context,
        "meta": {"year": int(g["year"].iloc[0]), "round": int(g["round"].iloc[0]), "event": event, "target": target,
                 "stage": stage, "finishers": int(table["actual"].notna().sum())},
    }  # fmt: skip


def render(out: dict) -> str:
    m, table, scores, context = out["meta"], out["table"], out["scores"], out["context"]
    name = f" ({m['event']})" if m["event"] else ""
    lines = [
        f"{m['target'].upper()} {m['year']} round {m['round']}{name}: predicted from information available BEFORE the event",
        f"Error column uses stage '{m['stage']}': {STAGE_TEXT[m['stage']].strip()}. Error = predicted minus actual position: +4 means it expected the driver to finish 4 places worse than they did.",
        "",
        f"{'actual':>6} {'driver':<7}{'team':<22}{'grid':>5} | {'pre':>4}{'lock':>5}{'post':>5} | {'error':>6}",
    ]
    for _, r in table.iterrows():
        actual = "DNF" if pd.isna(r["actual"]) else f"{int(r['actual'])}"
        error = "" if pd.isna(r["error"]) else f"{int(r['error']):+d}"
        lines.append(f"{actual:>6} {r['driver']:<7}{str(r['team'])[:20]:<22}{int(r['grid']):>5} | {int(r['pred_pre']):>4}{int(r['pred_lock']):>5}{int(r['pred_post']):>5} | {error:>6}")

    lines += ["", f"HOW GOOD WAS IT?  ({m['finishers']} drivers finished; retirements are not scored)",
              f"{'prediction':<46}{'order':>6}{'off by':>8}{'±2':>5}{'podium':>8}{'top-10':>8}  winner"]  # fmt: skip
    for key in ("pre", "lock", "post", "grid"):
        s = scores[key]
        lines.append(f"{STAGE_TEXT[key]:<46}{s['order']:>6.2f}{s['places_off']:>8.1f}{s['within2']:>5.0%}{s['podium']:>6}/3{s['top10']:>6}/10  {s['winner_pred']} {'ok' if s['winner_ok'] else 'missed'}")  # fmt: skip
    lines += ["", f"VERSUS OTHER WEEKENDS (order = rank correlation, 1.0 is perfect; {context['lock']['n']} weekends scored)"]
    for key in ("pre", "lock", "post", "grid"):
        c = context[key]
        lines.append(f"{STAGE_TEXT[key]:<46}this {scores[key]['order']:.2f} vs average {c['mean']:.2f}  (better than {c['percentile']:.0%} of weekends)")

    misses = table.dropna(subset=["error"]).reindex(table.dropna(subset=["error"])["error"].abs().sort_values(ascending=False).index).head(3)
    lines += ["", f"BIGGEST MISSES (stage '{m['stage']}'): " + "; ".join(f"{r['driver']} predicted {int(r['pred_' + m['stage']])}, finished {int(r['actual'])}" for _, r in misses.iterrows())]
    retired = table[table["actual"].isna()]
    if len(retired):
        lines.append("DID NOT FINISH: " + ", ".join(f"{r['driver']} (predicted {int(r['pred_' + m['stage']])})" for _, r in retired.iterrows()) + "  [retirements are the main thing no pre-event model can see]")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "weekends.csv"))
    parser.add_argument("--year", type=int)
    parser.add_argument("--round", type=int, dest="rnd")
    parser.add_argument("--sprint", action="store_true", help="replay the Sprint instead of the race")
    parser.add_argument("--stage", choices=list(STAGES), default="lock", help="which prediction the error column uses")
    parser.add_argument("--min-train", type=int, default=150)
    parser.add_argument("--list", action="store_true", help="show the weekends in the data and exit")
    parser.add_argument("--save", action="store_true", help="also write the table to prediction_<year>_r<round>.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    if args.list:
        print(list_weekends(raw).to_string(index=False))
        return
    if (args.year is None) != (args.rnd is None):
        parser.error("give both --year and --round, or neither (= the most recent weekend)")
    out = analyze(raw, args.year, args.rnd, "sprint" if args.sprint else "race", args.stage, args.min_train)
    print(render(out))
    if args.save:
        path = Path(args.data).with_name(f"prediction_{out['meta']['year']}_r{out['meta']['round']}{'_sprint' if args.sprint else ''}.csv")
        out["table"].to_csv(path, index=False)
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
