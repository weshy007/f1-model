"""Command line: ``f1-mvp fetch | list | dataset | train | backtest | predict``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from f1_mvp import data, dataset, tracking, training
from f1_mvp.features import build_features
from f1_mvp.model import MODEL_KINDS, PodiumModel, actual_podium, backtest, by_season, grid_podium, summarize


def _load(args) -> pd.DataFrame:
    raw = data.load_weekends(Path(args.data_dir))
    if raw.empty:
        sys.exit(f"No data in {args.data_dir}. Run: f1-mvp fetch")
    return build_features(raw)


def cmd_fetch(args) -> None:
    data.setup_fastf1(Path(args.cache_dir))
    if not data.has_f1_credentials():
        print(
            "Note: F1_USERNAME / F1_PASSWORD are not set, so practice lap timing cannot be downloaded\n"
            "(F1's timing archive needs a free F1 account). Results, qualifying and Sprint data still load.\n"
        )
    written = data.update(Path(args.data_dir), args.years, refresh=args.refresh)
    print(f"\n{len(written)} weekend(s) updated in {args.data_dir}/weekends")


def cmd_list(args) -> None:
    raw = data.load_weekends(Path(args.data_dir))
    if raw.empty:
        sys.exit(f"No data in {args.data_dir}. Run: f1-mvp fetch")
    pace_cols = [f"{s}_best" for s in data.SESSION_KEYS]
    summary = raw.groupby(["year", "round", "event"], sort=True).agg(
        sprint=("is_sprint", "any"), race_done=("race_done", "any"),
        lap_timing=(pace_cols[0], lambda s: bool(raw.loc[s.index, pace_cols].notna().any().any())),
    )  # fmt: skip
    print(summary.reset_index().to_string(index=False))


def _split_config(args) -> dataset.SplitConfig:
    return dataset.SplitConfig(train_until=args.train_until, validation=args.validation, test=args.test)


def _build_dataset(args) -> pd.DataFrame:
    raw = data.load_weekends(Path(args.data_dir))
    if raw.empty:
        sys.exit(f"No data in {args.data_dir}. Run: f1-mvp fetch")
    return dataset.build_dataset(raw, _split_config(args))


def cmd_dataset(args) -> None:
    ds = _build_dataset(args)
    out = Path(args.out)
    path = dataset.save(ds, _split_config(args), out)
    card = json.loads((out / "dataset_card.json").read_text())
    print(f"Wrote {path} ({len(ds)} rows) and {out / 'dataset_card.json'}\n")
    print(f"{'split':<11}{'races':>6}{'rows':>7}  {'seasons':<20}{'podium rate':>12}{'practice missing':>18}")
    for name, info in card["splits"].items():
        seasons = ", ".join(map(str, info["seasons"]))
        print(f"{name:<11}{info['races']:>6}{info['rows']:>7}  {seasons:<20}{info['podium_rate']:>12.3f}{info['missing_rate']['practice_rank']:>18.0%}")


def cmd_train(args) -> None:
    ds = _build_dataset(args)
    out = Path(args.out)
    dataset_path = dataset.save(ds, _split_config(args), Path(args.dataset_out))
    card = json.loads((dataset_path.parent / "dataset_card.json").read_text())
    result = training.run(ds, n_boot=args.bootstrap, seed=args.seed)
    print(training.format_report(result))
    artifact = training.save(result, out, card)
    print(f"\nSaved {artifact} and {out / 'report.json'}")


def cmd_backtest(args) -> None:
    df = _load(args)
    results = backtest(df, args.model, args.min_train)
    if args.from_year:
        results = results[results["year"] >= args.from_year]
    if results.empty:
        sys.exit(f"Not enough finished weekends: need more than {args.min_train}.")
    print(f"Walk-forward backtest, {len(results)} races ({args.model}; each race predicted from earlier races only)\n")
    print(summarize(results).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nmean Brier score of P(podium): {results['brier'].mean():.4f}")
    print("\nBy season:")
    print(by_season(results).to_string(float_format=lambda v: f"{v:.2f}"))
    if args.verbose:
        cols = ["year", "round", "event", "predicted", "actual", "model_podium_hits", "grid_podium_hits"]
        print("\n" + results[cols].to_string(index=False))
    if args.save:
        results.to_csv(args.save, index=False)
        print(f"\nSaved per-race results to {args.save}")


def cmd_predict(args) -> None:
    if args.update:
        data.setup_fastf1(Path(args.cache_dir))
        data.update(Path(args.data_dir), [args.year or date.today().year])
    df = _load(args)
    if args.year is None:
        t = int(df["t"].max())
    else:
        match = df[(df["year"] == args.year) & (df["round"] == args.round)]
        if match.empty:
            sys.exit(f"{args.year} round {args.round} is not in the data. Run: f1-mvp fetch --years {args.year}")
        t = int(match["t"].iloc[0])
    weekend = df[df["t"] == t]
    first = weekend.iloc[0]
    model, source, config = None, "", None
    artifact = Path(args.model_path)
    if artifact.exists() and not args.fresh:
        saved, meta = training.load(artifact)
        cutoff = (meta["trained_through"]["year"], meta["trained_through"]["round"])
        if (int(first["year"]), int(first["round"])) > cutoff:  # only races the saved model never saw
            model, source = saved, f"saved model {artifact} ({meta['candidate']['name']}, trained through {cutoff[0]} round {cutoff[1]})"
        else:  # the saved model saw this race: refit its configuration on the earlier races only
            config = (PodiumModel(saved.kind, dict(saved.params), list(saved.features), saved.normalize), meta["candidate"]["name"])
    if model is None:
        train = df[(df["t"] < t) & df["race_done"]]
        if train["t"].nunique() < args.min_train:
            sys.exit(f"Only {train['t'].nunique()} earlier finished weekends to learn from; need {args.min_train}.")
        model, name = config or (PodiumModel(args.model), args.model)
        model.fit(train)
        source = f"{name} fitted on the {model.n_train_weekends} races before this one"
    ranked = model.predict(weekend)
    kind = "Sprint weekend" if first["is_sprint"] else "conventional weekend"
    print(f"{int(first['year'])} round {int(first['round'])} {first['event']} ({kind})")
    print(f"Model: {source}\n")
    print("Predicted podium:")
    for _, r in ranked.dropna(subset=["predicted"]).iterrows():
        print(f"  P{int(r['predicted'])}  {r['driver']:<4} {r['team']:<22} podium {r['p_podium']:>5.1%}   win {r['p_win']:>5.1%}   (qualified P{int(r['quali_pos'])})")
    print("\nNext most likely:")
    for _, r in ranked[ranked["predicted"].isna()].head(3).iterrows():
        print(f"      {r['driver']:<4} {r['team']:<22} podium {r['p_podium']:>5.1%}")
    print(f"\nStarting-grid podium (baseline): {'-'.join(grid_podium(weekend))}")
    if bool(weekend["race_done"].any()):
        print(f"Actual podium:                   {'-'.join(actual_podium(weekend))}")
    if args.save:
        cols = ["driver", "team", "quali_pos", "p_podium", "p_win", "predicted", "race_pos"]
        ranked[cols].to_csv(args.save, index=False)
        print(f"\nSaved to {args.save}")


def cmd_track(args) -> None:
    if args.update:
        data.setup_fastf1(Path(args.cache_dir))
        data.update(Path(args.data_dir), [date.today().year], progress=lambda m: None)
    artifact = Path(args.model_path)
    if not artifact.exists():
        sys.exit(f"No saved model at {artifact}. Run: f1-mvp train")
    model, meta = training.load(artifact)
    df = _load(args)
    ledger_path = Path(args.ledger)
    for year, rnd, event in tracking.record(df, model, meta, tracking.file_sha256(artifact), ledger_path):
        print(f"Recorded the prediction for {year} round {rnd} {event} before the race.\n")
    print(tracking.report(df, tracking.read_ledger(ledger_path)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="f1-mvp", description="Predict the Formula 1 race podium from the weekend's sessions.")
    parser.add_argument("--data-dir", default="data", help="where downloaded weekends are stored (default: ./data)")
    parser.add_argument("--cache-dir", default="fastf1_cache", help="FastF1 HTTP cache (default: ./fastf1_cache)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download weekends with FastF1")
    p.add_argument("--years", type=int, nargs="+", default=list(range(2022, date.today().year + 1)))
    p.add_argument("--refresh", action="store_true", help="re-download weekends that are already stored")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("list", help="show the stored weekends")
    p.set_defaults(func=cmd_list)

    for name, func, text in (("dataset", cmd_dataset, "build the typed training dataset with its splits"),
                             ("train", cmd_train, "select, evaluate and save the podium model")):  # fmt: skip
        p = sub.add_parser(name, help=text)
        p.add_argument("--train-until", type=int, default=2024, help="last training season (default 2024)")
        p.add_argument("--validation", type=int, default=2025, help="validation season (default 2025)")
        p.add_argument("--test", type=int, default=2026, help="test season (default 2026)")
        p.set_defaults(func=func)
    sub.choices["dataset"].add_argument("--out", default="data/processed", help="output folder (default data/processed)")
    tr = sub.choices["train"]
    tr.add_argument("--out", default="models", help="where to save the model and report (default ./models)")
    tr.add_argument("--dataset-out", default="data/processed", help="where to save the dataset used")
    tr.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for test intervals")
    tr.add_argument("--seed", type=int, default=0)

    for name, func, text in (("backtest", cmd_backtest, "score the model on past races"), ("predict", cmd_predict, "predict a race's podium")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--model", choices=MODEL_KINDS, default="logreg")
        p.add_argument("--min-train", type=int, default=10, help="earlier finished weekends needed to train")
        p.add_argument("--save", help="write the results to this CSV file")
        p.set_defaults(func=func)
    sub.choices["backtest"].add_argument("-v", "--verbose", action="store_true", help="list every race")
    sub.choices["backtest"].add_argument("--from-year", type=int, help="score only races from this season on (training still uses all earlier races)")
    pred = sub.choices["predict"]
    pred.add_argument("--year", type=int, help="season (default: the latest stored weekend)")
    pred.add_argument("--round", type=int, help="round number")
    pred.add_argument("--update", action="store_true", help="download the latest sessions of --year first")
    pred.add_argument("--model-path", default="models/podium_model.joblib", help="saved model from 'f1-mvp train'")
    pred.add_argument("--fresh", action="store_true", help="ignore the saved model; fit on the races before this one")

    p = sub.add_parser("track", help="record predictions before races and score them after")
    p.add_argument("--update", action="store_true", help="download this season's latest sessions first")
    p.add_argument("--model-path", default="models/podium_model.joblib", help="saved model from 'f1-mvp train'")
    p.add_argument("--ledger", default="models/ledger.csv", help="append-only record of predictions")
    p.set_defaults(func=cmd_track)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    data.load_env()  # F1 account credentials, if kept in ./.env
    if args.command == "predict" and (args.year is None) != (args.round is None):
        parser.error("give both --year and --round, or neither (= the latest stored weekend)")
    args.func(args)
