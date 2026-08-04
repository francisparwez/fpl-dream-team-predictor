"""
Configuration management for the fpl_predictor pipeline.

Design notes
------------
The original notebook hardcoded every path and hyperparameter directly in
cell code (e.g. `path = "/content/drive/MyDrive/.../data"`,
`gameweek = 2`). That makes the notebook impossible to run outside the
author's own Google Drive, and impossible to unit test.

This module centralizes all of that into typed, validated configuration
objects that are loaded from a single YAML file (`configs/config.yaml`).
Every other module in the package receives its settings as an explicit
constructor argument -- nothing reaches into a global `path` variable or a
module-level constant.

`dataclasses` (stdlib) is used rather than a third-party validation
library such as pydantic to keep the dependency surface small for a
portfolio project; `AppConfig.from_yaml` performs the equivalent explicit
validation by hand. If the project grows (e.g. nested config across many
environments), swapping this module for pydantic `BaseModel`s is a
drop-in upgrade -- nothing outside this file needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

PathLike = Union[str, Path]


@dataclass(frozen=True)
class DataConfig:
    """Locations and filename conventions for the raw FPL CSV exports."""

    data_dir: Path
    historical_seasons_filename: str = "previous_seasons.csv"
    gameweek_filename_pattern: str = "GW{week}.csv"

    def __post_init__(self) -> None:
        # Normalize to an absolute Path regardless of what the YAML gave us
        # (relative path, "~", string, etc.) so downstream code never has
        # to think about path resolution.
        object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser().resolve())


@dataclass(frozen=True)
class LoggingConfig:
    """Controls for the shared application logger."""

    level: str = "INFO"
    log_file: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.log_file is not None:
            object.__setattr__(self, "log_file", Path(self.log_file))


@dataclass(frozen=True)
class AppConfig:
    """
    Root configuration object for the whole pipeline.

    Attributes
    ----------
    data:
        Raw-data location/filename settings (see `DataConfig`).
    target_gameweek:
        The gameweek the pipeline is currently predicting for. Equivalent
        to the notebook's hardcoded `gameweek = 2` variable.
    logging:
        Logger settings (see `LoggingConfig`).
    """

    data: DataConfig
    target_gameweek: int
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        if self.target_gameweek < 1:
            raise ValueError(
                f"target_gameweek must be a positive integer, got {self.target_gameweek}"
            )

    @classmethod
    def from_yaml(cls, path: PathLike) -> "AppConfig":
        """
        Build an `AppConfig` from a YAML file.

        Parameters
        ----------
        path: path to a YAML file shaped like `configs/config.yaml`.

        Raises
        ------
        FileNotFoundError: if `path` does not exist.
        KeyError: if a required top-level key (`data`, `target_gameweek`)
            is missing from the YAML document.
        """
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as fh:
            raw: Dict[str, Any] = yaml.safe_load(fh) or {}

        if "data" not in raw:
            raise KeyError(f"Missing required 'data' section in {config_path}")
        if "target_gameweek" not in raw:
            raise KeyError(f"Missing required 'target_gameweek' key in {config_path}")

        data_config = DataConfig(**raw["data"])
        logging_config = LoggingConfig(**raw.get("logging", {}))

        return cls(
            data=data_config,
            target_gameweek=raw["target_gameweek"],
            logging=logging_config,
        )
