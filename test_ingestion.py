"""
Unit tests for fpl_predictor.data.ingestion.DataIngestion.

Run with:  pytest tests/test_ingestion.py -v

These tests build small synthetic CSVs in a pytest `tmp_path` fixture
rather than touching real season data, so they run in CI without any
FPL data present.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fpl_predictor.config import DataConfig
from fpl_predictor.data.ingestion import DataIngestion, DataIngestionError


def _write_csv_with_index(path: Path, rows: list[dict]) -> None:
    """
    Mimic the real FPL exports: every raw file (previous_seasons.csv and
    every GW{n}.csv) carries a leading unnamed index column. This is why
    the notebook reads both `previous_seasons.csv` and whichever file is
    the *current target* gameweek with `index_col=0`, while a gameweek
    file used as *historical* training data is instead read with the
    pandas default (`index_col=None`) and then column-aligned to
    `reference_columns` -- which naturally drops that stray index column.
    See `DataIngestion.load_completed_gameweeks`.
    """
    pd.DataFrame(rows).to_csv(path, index=True)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Build a minimal, realistic-shaped raw data directory."""
    historical_rows = [
        {"name": "Alice", "position": "MID", "team": "TeamA", "kickoff_time": "2023-08-01T15:00:00Z", "total_points": 6},
        {"name": "Bob", "position": "DEF", "team": "TeamB", "kickoff_time": "2023-08-01T15:00:00Z", "total_points": 2},
    ]
    gw1_rows = [
        {"name": "Carla", "position": "FWD", "team": "TeamC", "kickoff_time": "2023-08-08T15:00:00Z", "total_points": 9},
    ]
    gw2_rows = [
        {"name": "Dan", "position": "GK", "team": "TeamD", "kickoff_time": "2023-08-15T15:00:00Z", "total_points": 3},
    ]

    _write_csv_with_index(tmp_path / "previous_seasons.csv", historical_rows)
    _write_csv_with_index(tmp_path / "GW1.csv", gw1_rows)
    _write_csv_with_index(tmp_path / "GW2.csv", gw2_rows)
    return tmp_path


@pytest.fixture
def ingestion(data_dir: Path) -> DataIngestion:
    config = DataConfig(data_dir=data_dir)
    return DataIngestion(config)


def test_load_historical_seasons_reads_expected_rows(ingestion: DataIngestion) -> None:
    df = ingestion.load_historical_seasons()
    assert len(df) == 2
    assert set(df["name"]) == {"Alice", "Bob"}


def test_load_gameweek_snapshot_reads_single_file(ingestion: DataIngestion) -> None:
    df = ingestion.load_gameweek_snapshot(2, index_col=None)
    assert len(df) == 1
    assert df.iloc[0]["name"] == "Dan"


def test_load_gameweek_snapshot_rejects_invalid_week(ingestion: DataIngestion) -> None:
    with pytest.raises(ValueError):
        ingestion.load_gameweek_snapshot(0)


def test_missing_file_raises_data_ingestion_error(ingestion: DataIngestion) -> None:
    with pytest.raises(DataIngestionError):
        ingestion.load_gameweek_snapshot(99, index_col=None)


def test_missing_data_dir_raises_on_construction(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does-not-exist"
    with pytest.raises(DataIngestionError):
        DataIngestion(DataConfig(data_dir=missing_dir))


def test_build_training_and_prediction_sets_combines_history_and_completed_gameweeks(
    ingestion: DataIngestion,
) -> None:
    training_data, prediction_target = ingestion.build_training_and_prediction_sets(
        target_gameweek=2
    )

    # training set = previous_seasons (2 rows) + GW1 (1 row) = 3 rows
    assert len(training_data) == 3
    assert set(training_data["name"]) == {"Alice", "Bob", "Carla"}

    # prediction target = GW2 only, aligned to the training schema
    assert len(prediction_target) == 1
    assert list(prediction_target.columns) == list(training_data.columns)
    assert prediction_target.iloc[0]["name"] == "Dan"


def test_build_training_and_prediction_sets_gameweek_one_has_no_completed_weeks(
    ingestion: DataIngestion,
) -> None:
    training_data, _ = ingestion.build_training_and_prediction_sets(target_gameweek=1)
    # only historical seasons -- no gameweeks are "completed" before GW1
    assert len(training_data) == 2
