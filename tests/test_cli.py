from __future__ import annotations

import pytest

from f1_mvp.cli import main
from tests.conftest import synthetic_world, write_world


def test_list(data_dir, capsys):
    main(["--data-dir", str(data_dir), "list"])
    out = capsys.readouterr().out
    assert "GP 0" in out and "lap_timing" in out


def test_backtest(data_dir, tmp_path, capsys):
    save = tmp_path / "bt.csv"
    main(["--data-dir", str(data_dir), "backtest", "--save", str(save), "-v"])
    out = capsys.readouterr().out
    assert "podium drivers right" in out and "starting grid" in out
    assert save.exists()


def test_predict_latest_and_specific_round(data_dir, capsys):
    main(["--data-dir", str(data_dir), "predict"])
    out = capsys.readouterr().out
    assert "Predicted podium" in out and "P1" in out and "Actual podium" in out
    main(["--data-dir", str(data_dir), "predict", "--year", "2023", "--round", "5", "--model", "gbm"])
    assert "2023 round 5" in capsys.readouterr().out


def test_predict_pending_race(tmp_path, capsys):
    write_world(synthetic_world(n_weekends=15, pending_last=True), tmp_path)
    main(["--data-dir", str(tmp_path), "predict"])
    out = capsys.readouterr().out
    assert "Predicted podium" in out and "Actual podium" not in out


def test_predict_errors(data_dir, tmp_path):
    with pytest.raises(SystemExit):
        main(["--data-dir", str(tmp_path / "nothing"), "predict"])
    with pytest.raises(SystemExit):
        main(["--data-dir", str(data_dir), "predict", "--year", "2022", "--round", "2"])  # too few earlier races
    with pytest.raises(SystemExit):
        main(["--data-dir", str(data_dir), "predict", "--year", "2022"])


def test_backtest_by_season_and_from_year(data_dir, capsys):
    main(["--data-dir", str(data_dir), "backtest", "--from-year", "2023"])
    out = capsys.readouterr().out
    assert "By season" in out
    season_table = out.split("By season:")[1]
    assert "2023" in season_table and "2022" not in season_table
