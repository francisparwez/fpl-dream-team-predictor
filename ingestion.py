"""
Raw data ingestion for the FPL dream-team pipeline.

Refactor notes (source: notebook cells under "ACCESSING GOOGLE DRIVE..."
through "DATA FOR CURRENT GAMEWEEK WE WANT TO PREDICT ON")
--------------------------------------------------------------------------
Original notebook logic being replaced by this module::

    path = "/content/drive/MyDrive/.../data"
    training_data = pd.read_csv(f"{path}/previous_seasons.csv", index_col=0)

    gameweek = 2
    old_gameweek_cleaned = []
    for i in range(1, gameweek):
        old_gameweek_cleaned.append(pd.read_csv(f"{path}/GW{i}.csv"))
    old_gameweeks = pd.concat(old_gameweek_cleaned)[training_data.columns]
    training_data = pd.concat([training_data, old_gameweeks])

    testing_data = pd.read_csv(f"{path}/GW{gameweek}.csv", index_col=0)

Three problems with the original version motivate this refactor:

1. **Environment coupling.** `drive.mount(...)` and a hardcoded
   `/content/drive/...` path only work inside the author's own Google
   Colab session. `DataIngestion` instead takes a plain local directory
   (`DataConfig.data_dir`) -- syncing that directory from Drive, S3, or
   anywhere else is an environment-setup concern that lives outside this
   class, not inside it.
2. **No error handling.** A missing or misnamed CSV in the original code
   raises a raw, unhelpful `FileNotFoundError` deep inside pandas. This
   module validates paths up front and raises a project-specific
   `DataIngestionError` with an actionable message.
3. **Not testable.** The original cells can only be run once, at import
   time, against real Drive-mounted files. Every method below is a pure
   function of its arguments plus `self._config`, so it can be exercised
   in `tests/test_ingestion.py` against small temp-directory fixtures
   instead of real season data.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

from fpl_predictor.config import DataConfig
from fpl_predictor.logger import get_logger

logger = get_logger(__name__)


class DataIngestionError(Exception):
    """Raised when a required raw FPL data file is missing or unreadable."""


class DataIngestion:
    """
    Loads raw Fantasy Premier League CSV exports and assembles the
    training / prediction-target dataframes consumed by the rest of the
    pipeline (preprocessing, feature engineering, modeling).

    Parameters
    ----------
    config: `DataConfig` describing where the raw CSVs live and how they
        are named. See `configs/config.yaml`.

    Examples
    --------
    >>> from fpl_predictor.config import DataConfig
    >>> ingestion = DataIngestion(DataConfig(data_dir="./data"))
    >>> training_data, prediction_target = ingestion.build_training_and_prediction_sets(
    ...     target_gameweek=2
    ... )
    """

    def __init__(self, config: DataConfig) -> None:
        self._config = config
        self._validate_data_dir()

    def _validate_data_dir(self) -> None:
        if not self._config.data_dir.is_dir():
            raise DataIngestionError(
                f"Configured data directory does not exist: {self._config.data_dir}"
            )

    def _read_csv(self, filename: str, index_col: Optional[int] = 0) -> pd.DataFrame:
        """Read a single raw CSV, with a clear error if it's missing."""
        file_path = self._config.data_dir / filename
        if not file_path.is_file():
            raise DataIngestionError(f"Expected raw data file not found: {file_path}")

        logger.info("Reading raw file: %s", file_path)
        df = pd.read_csv(file_path, index_col=index_col)
        logger.info(
            "Loaded '%s': %d rows x %d columns", file_path.name, len(df), df.shape[1]
        )
        return df

    def load_historical_seasons(self) -> pd.DataFrame:
        """
        Load the aggregated prior-seasons player-performance export
        (equivalent to the notebook's `training_data = pd.read_csv(...
        previous_seasons.csv ...)`).
        """
        return self._read_csv(self._config.historical_seasons_filename)

    def load_gameweek_snapshot(
        self, gameweek: int, index_col: Optional[int] = 0
    ) -> pd.DataFrame:
        """
        Load a single gameweek's CSV export (e.g. `GW3.csv`).

        Parameters
        ----------
        gameweek: 1-indexed gameweek number.
        index_col: passed straight through to `pandas.read_csv`. The
            original notebook used `index_col=0` when reading the
            *target* gameweek but no `index_col` argument at all when
            reading *completed* gameweeks folded into training -- both
            call sites are preserved via this parameter (see
            `load_completed_gameweeks` below, which calls this with the
            pandas default).
        """
        if gameweek < 1:
            raise ValueError(f"gameweek must be >= 1, got {gameweek}")
        filename = self._config.gameweek_filename_pattern.format(week=gameweek)
        return self._read_csv(filename, index_col=index_col)

    def load_completed_gameweeks(
        self, up_to_gameweek: int, reference_columns: pd.Index
    ) -> pd.DataFrame:
        """
        Load and concatenate every completed gameweek's data
        (GW1 .. GW{up_to_gameweek - 1}), each aligned to
        `reference_columns` before concatenation.

        Equivalent to the notebook's::

            for i in range(1, gameweek):
                old_gameweek_cleaned.append(pd.read_csv(f"{path}/GW{i}.csv"))
            old_gameweeks = pd.concat(old_gameweek_cleaned)[training_data.columns]

        Parameters
        ----------
        up_to_gameweek: the gameweek currently being predicted for. Every
            gameweek strictly before this one is treated as "completed".
        reference_columns: column order/schema (typically
            `historical_seasons.columns`) that every gameweek frame is
            reindexed to before concatenation, so a column present in one
            week's export but absent in another raises a clear error
            instead of silently misaligning data.
        """
        if up_to_gameweek < 1:
            raise ValueError(f"up_to_gameweek must be >= 1, got {up_to_gameweek}")

        completed_frames: List[pd.DataFrame] = []
        for week in range(1, up_to_gameweek):
            frame = self.load_gameweek_snapshot(week, index_col=None)
            missing = set(reference_columns) - set(frame.columns)
            if missing:
                raise DataIngestionError(
                    f"GW{week} snapshot is missing expected column(s): {sorted(missing)}"
                )
            completed_frames.append(frame[reference_columns])

        if not completed_frames:
            logger.info(
                "No completed gameweeks before GW%d; returning an empty frame.",
                up_to_gameweek,
            )
            return pd.DataFrame(columns=reference_columns)

        combined = pd.concat(completed_frames, ignore_index=False)
        logger.info(
            "Combined %d completed gameweek file(s) into %d row(s).",
            len(completed_frames),
            len(combined),
        )
        return combined

    def build_training_and_prediction_sets(
        self, target_gameweek: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Assemble the full training dataframe (historical seasons + every
        completed gameweek before `target_gameweek`) and the prediction
        target dataframe (the `target_gameweek` snapshot itself, aligned
        to the training schema).

        This is the single entry point most callers should use; it
        mirrors the original notebook's end-to-end ingestion flow while
        adding validation and structured logging at each step.

        Returns
        -------
        (training_data, prediction_target): both dataframes share the
        same column schema (`historical_seasons.columns`).
        """
        historical = self.load_historical_seasons()
        completed_gameweeks = self.load_completed_gameweeks(
            target_gameweek, historical.columns
        )
        training_data = pd.concat([historical, completed_gameweeks])

        prediction_target = self.load_gameweek_snapshot(target_gameweek)
        prediction_target = prediction_target[training_data.columns]

        logger.info(
            "Assembled training_data=%d row(s), prediction_target(GW%d)=%d row(s)",
            len(training_data),
            target_gameweek,
            len(prediction_target),
        )
        return training_data, prediction_target
