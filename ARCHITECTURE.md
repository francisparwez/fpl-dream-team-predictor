# Architecture Blueprint — FPL Dream-Team Predictor

This document is the design rationale behind the OOP refactor of the
original research notebook. It maps every notebook cell to the class that
now owns that responsibility, and explains the engineering decisions
(config management, logging, error handling, testability) applied
throughout.

## 1. Why refactor at all

The original notebook is a single linear script: ~250 sequential cells
that mount Google Drive, load CSVs, clean columns, fit a CatBoost
classifier, fit an LightGBM regressor across 8 folds, and print a final
squad — all sharing one global namespace. That's normal for exploratory
research, but it has four problems for a portfolio/production context:

| Problem in the notebook | Consequence |
| --- | --- |
| Hardcoded `/content/drive/...` path | Only runs in the author's own Colab session |
| No functions/classes — everything is a top-level cell | Nothing is reusable or independently testable |
| `print()` / bare cell output for all diagnostics | No log levels, no way to ship logs, no file record |
| Hyperparameters and column lists inlined mid-script | Can't change a setting without editing code |
| Two full copies of the preprocessing logic (once for the minutes classifier, once for the points regressor) | Any preprocessing fix has to be made twice, and the two copies have already drifted slightly in the original |

The refactor below addresses each of these directly.

## 2. Target package layout

```
fpl-dream-team-predictor/
├── README.md                       # portfolio-facing overview (this repo's front door)
├── ARCHITECTURE.md                 # this file
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.yaml                 # all paths, filenames, hyperparameters
├── data/                           # raw FPL CSVs (git-ignored)
├── logs/                           # pipeline log output (git-ignored)
├── notebooks/
│   └── legacy_prototype.ipynb      # original research notebook, kept for provenance
├── src/
│   └── fpl_predictor/
│       ├── __init__.py
│       ├── config.py                        # AppConfig / DataConfig / LoggingConfig
│       ├── logger.py                         # get_logger()
│       ├── data/
│       │   ├── ingestion.py                  # DataIngestion            [Phase 1 — this delivery]
│       │   ├── preprocessing.py               # DataPreprocessor         [Phase 2]
│       │   └── feature_engineering.py         # FeatureEngineer          [Phase 3]
│       ├── models/
│       │   ├── minutes_classifier.py          # MinutesGateModel (CatBoost)  [Phase 4]
│       │   ├── points_regressor.py            # PointsRegressionModel (LightGBM + KFold) [Phase 5]
│       │   └── evaluator.py                   # ModelEvaluator            [Phase 6]
│       ├── optimization/
│       │   └── squad_selector.py               # SquadSelector             [Phase 7]
│       └── pipeline.py                          # FPLPipeline orchestrator + CLI entry point [Phase 8]
└── tests/
    ├── test_ingestion.py            # [Phase 1 — this delivery]
    ├── test_preprocessing.py        # [Phase 2]
    ├── test_feature_engineering.py  # [Phase 3]
    ├── test_minutes_classifier.py   # [Phase 4]
    ├── test_points_regressor.py     # [Phase 5]
    └── test_squad_selector.py       # [Phase 7]
```

## 3. Class-by-class responsibility map

Each class corresponds to one stage of the original notebook, isolated
behind a narrow, typed interface. All classes take their settings via
constructor injection (a `DataConfig`, `ModelConfig`, etc.) — none of them
reach into a module-level global.

### `DataIngestion` (`data/ingestion.py`) — delivered in Phase 1

Owns: mounting/locating raw CSVs and assembling `training_data` /
`prediction_target` frames.

Replaces notebook cells:
```python
path = "/content/drive/MyDrive/.../data"
training_data = pd.read_csv(f"{path}/previous_seasons.csv", index_col=0)
gameweek = 2
old_gameweek_cleaned = []
for i in range(1, gameweek):
    old_gameweek_cleaned.append(pd.read_csv(f"{path}/GW{i}.csv"))
old_gameweeks = pd.concat(old_gameweek_cleaned)[training_data.columns]
training_data = pd.concat([training_data, old_gameweeks])
testing_data = pd.read_csv(f"{path}/GW{gameweek}.csv", index_col=0)
```

Public methods: `load_historical_seasons()`, `load_gameweek_snapshot(gameweek)`,
`load_completed_gameweeks(up_to_gameweek, reference_columns)`,
`build_training_and_prediction_sets(target_gameweek)`.

### `DataPreprocessor` (`data/preprocessing.py`) — Phase 2

Owns: cleaning steps that must happen once, identically, before either
model sees the data.

Replaces notebook cells: `position` normalization (`GKP` → `GK`),
composite `name + kickoff_time` index construction + de-duplication,
`kickoff_time` → `day_of_week` / `month` / `hour` / `week` extraction,
dropping the `remove_columns` list, and the `minutes` → binary-label
`convert_minutes()` transform.

Public methods: `normalize_positions(df)`, `build_composite_index(df)`,
`extract_datetime_features(df)`, `drop_irrelevant_columns(df)`,
`encode_minutes_target(df)`, and a `run(df) -> pd.DataFrame` convenience
method that chains all of the above in the documented order.

### `FeatureEngineer` (`data/feature_engineering.py`) — Phase 3

Owns: turning cleaned data into model-ready numeric features.

Replaces notebook cells: the `pd.factorize()` categorical-encoding loop,
the `was_home` boolean → 0/1 mapping, and selection down to
`analysis_columns`.

Public methods: `encode_categoricals(train_df, test_df)`,
`encode_was_home(df)`, `select_model_columns(df)`. Because
`pd.factorize` is fit independently per call in the original notebook
(a latent bug — train and test can get different codes for the same
category if their categories don't line up), this class fits the
encoding on `train` and **applies** (not re-fits) the same mapping to
`test`, and is unit-tested specifically for that behavior.

### `MinutesGateModel` (`models/minutes_classifier.py`) — Phase 4

Owns: the CatBoostClassifier stage that predicts whether a player will
play >10 minutes (the notebook's Stage 1 filter).

Replaces notebook cells: `CatBoostClassifier({...})`, `.fit(...)`,
and the confusion-matrix / accuracy / F1 evaluation calls tied to this
specific model.

Public methods: `fit(X, y, eval_set)`, `predict(X)`,
`feature_importances() -> pd.DataFrame`.

### `PointsRegressionModel` (`models/points_regressor.py`) — Phase 5

Owns: the `LGBMRegressor` + 8-fold `KFold` stage that predicts
`total_points` for players who passed the minutes gate.

Replaces notebook cells: the `KFold(n_splits=8, ...)` loop, per-fold
`LGBMRegressor` fit/predict, and RMSE/MAE collection across folds.

Public methods: `fit_cross_validated(X, y, n_splits)`,
`predict(X) -> np.ndarray` (averaged across fold models),
`cv_scores() -> pd.DataFrame` (per-fold RMSE/MAE).

### `ModelEvaluator` (`models/evaluator.py`) — Phase 6

Owns: all scoring logic shared by both models, including the
per-position confusion-matrix/accuracy/F1 breakdown (GK / DEF / MID /
FWD) that the notebook repeats four times almost verbatim.

Public methods: `classification_report(y_true, y_pred) -> dict`,
`regression_report(y_true, y_pred) -> dict`,
`per_group_report(df, group_col, y_true_col, y_pred_col, kind) -> pd.DataFrame`
— this last one collapses the notebook's four copy-pasted
"GOALKEEPERS / DEFENDERS / MIDFIELDERS / FORWARDS" blocks into one
parameterized call.

### `SquadSelector` (`optimization/squad_selector.py`) — Phase 7

Owns: turning per-player predicted points into a valid 15-player squad
(2 GK, 5 DEF, 5 MID, 3 FWD).

Replaces notebook cells: the `mids = test[test["position"]=="MID"]...head(5)`
-style blocks and the final `pd.concat([gks, mids, defs, fwd])` assembly.

Public methods: `select_top_n_per_position(df, quotas) -> pd.DataFrame`,
with `quotas` defaulting to the standard FPL squad composition but
overridable — so the class isn't hardcoded to one specific rule set if
FPL's squad rules change.

### `FPLPipeline` (`pipeline.py`) — Phase 8

Owns: wiring the above stages together in order and exposing a single
CLI entry point (`python -m fpl_predictor.pipeline --config configs/config.yaml`),
replacing "run every cell top to bottom in Colab" with a scriptable,
loggable, single command.

## 4. Cross-cutting decisions

- **Configuration.** `AppConfig.from_yaml()` (see `config.py`) is the
  single source of truth for paths, filenames, and (from Phase 4 onward)
  model hyperparameters. Every class takes a config object in its
  constructor; nothing reads a global or a hardcoded literal.
- **Logging.** `logger.py` provides one `get_logger(__name__)` used by
  every module. Every `print()` / bare cell-output statement in the
  original becomes a `logger.info(...)` / `logger.warning(...)` call,
  which can be redirected to `logs/pipeline.log` (see `config.yaml`)
  without touching business logic.
- **Error handling.** Each stage defines its own narrow exception type
  (`DataIngestionError` in Phase 1; `PreprocessingError`,
  `FeatureEngineeringError`, etc. in later phases) so a caller — or a
  test — can catch a specific, meaningful failure instead of a bare
  pandas `KeyError` three layers down.
- **Type hints & docstrings.** Every public method is fully typed and
  documented, including an explicit mapping back to the notebook cell(s)
  it replaces, so a reviewer (or the author, months later) can audit the
  refactor against the original thesis methodology line by line.
- **Testability.** Every class takes plain constructor arguments and
  returns plain DataFrames/arrays — no hidden global state — so each one
  is tested in isolation against small synthetic fixtures
  (`tests/test_ingestion.py` is the Phase 1 example) rather than
  requiring the real multi-season FPL dataset to run CI.
