# FPL Dream-Team Predictor

A two-stage machine learning pipeline that predicts Fantasy Premier League (FPL) player performance and recommends an optimized 15-player squad for an upcoming gameweek. A CatBoost classifier first screens ~1000+ players down to those likely to play meaningful minutes (79.9% accuracy, 77.9% F1), then an 8-fold cross-validated LightGBM regressor scores the survivors on expected points (RMSE / MAE < 2.5 points), and a final optimizer assembles a rules-compliant squad (2 GK / 5 DEF / 5 MID / 3 FWD) from the top scorers.

> Originally developed as an MSc Data Science research project (University of Hertfordshire); this repository is an ongoing refactor of that research notebook into a tested, configurable, production-shaped codebase. See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the full design writeup and the [Roadmap](#project-progress--roadmap) below for what's landed so far.

## Key Contributions & Business Value

- **Two-stage filter-then-rank architecture.** Rather than regressing directly on noisy raw points, the pipeline first classifies *whether* a player will feature meaningfully (a highly imbalanced, high-signal sub-problem), then regresses *how well* only among players expected to play. This mirrors the candidate-generation → ranking pattern used in production recommender and search-ranking systems, and measurably reduces regression noise from players who barely feature.
- **Reproducible, leakage-aware evaluation.** 8-fold cross-validation on the points regressor, plus a held-out validation split for the classifier, gives an honest read on generalization rather than a single lucky train/test split — the original notebook's biggest methodological risk.
- **Position-aware evaluation.** Accuracy/F1 (classifier) and RMSE/MAE (regressor) are broken out per position (GK/DEF/MID/FWD), because a single blended metric can hide a model that's great at predicting defenders and poor at predicting forwards — exactly the kind of thing that would silently bias a recommended squad.
- **Rules-compliant squad optimization.** The final output isn't just "top 15 players by predicted points" — it enforces FPL's actual squad composition constraints (2 GK, 5 DEF, 5 MID, 3 FWD), so the recommendation is a squad a manager could actually submit.
- **Portfolio-grade engineering practices.** Typed, documented, dependency-injected classes; centralized YAML configuration; structured logging; and a synthetic-fixture unit test suite that runs in CI without needing real season data — demonstrating software engineering practices beyond the original notebook's exploratory-research scope.

## Production Tech Stack

| Layer | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Data handling | pandas, NumPy |
| Modeling | CatBoost (`CatBoostClassifier`), LightGBM (`LGBMRegressor`), scikit-learn (`KFold`, `train_test_split`, metrics) |
| Configuration | PyYAML-backed dataclasses (`AppConfig`) — no hardcoded paths or hyperparameters |
| Logging | Python `logging` (console + rotating file handler) |
| Testing | pytest, synthetic `tmp_path` fixtures |
| Source data | [Official Fantasy Premier League API](https://fantasy.premierleague.com/) |

## Data Pipeline Architecture

```
                     ┌───────────────────────┐
                     │    Raw FPL Exports     │
                     │ previous_seasons.csv   │
                     │      GW{n}.csv         │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │     DataIngestion       │   Phase 1 ✅
                     │ build_training_and_     │
                     │   prediction_sets()     │
                     └───────────┬────────────┘
                                 │ training_data, prediction_target
                     ┌───────────▼────────────┐
                     │   DataPreprocessor      │   Phase 2 ⏳
                     │ clean + datetime        │
                     │ features + de-dupe      │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │    FeatureEngineer      │   Phase 3 ⏳
                     │ encode categoricals     │
                     │ select model columns    │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │    MinutesGateModel     │   Phase 4 ⏳
                     │   (CatBoostClassifier)  │
                     │   P(plays > 10 min)     │
                     └───────────┬────────────┘
                                 │ players predicted to play
                     ┌───────────▼────────────┐
                     │  PointsRegressionModel  │   Phase 5 ⏳
                     │  (LGBMRegressor +       │
                     │   8-fold KFold CV)      │
                     │   → predicted points    │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │     ModelEvaluator      │   Phase 6 ⏳
                     │ accuracy / F1 / RMSE /  │
                     │  MAE, per-position      │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │     SquadSelector       │   Phase 7 ⏳
                     │  top-N per position →   │
                     │ 2 GK / 5 DEF / 5 MID /  │
                     │      3 FWD squad        │
                     └─────────────────────────┘
```

Full class-by-class responsibilities and the mapping back to the original
notebook cells are documented in [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Installation & Environment Setup

```bash
git clone https://github.com/<your-username>/fpl-dream-team-predictor.git
cd fpl-dream-team-predictor

# --- Option A: venv ---
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# --- Option B: conda ---
conda create -n fpl-predictor python=3.10 -y
conda activate fpl-predictor

pip install -r requirements.txt
pip install -e .                    # editable install once pyproject.toml/setup.cfg lands (Phase 8)
```

Copy your raw FPL exports (`previous_seasons.csv`, `GW1.csv`, `GW2.csv`, ...)
into `data/` (git-ignored — never committed), and adjust
`configs/config.yaml` if your directory layout or target gameweek differs:

```yaml
data:
  data_dir: "./data"
  historical_seasons_filename: "previous_seasons.csv"
  gameweek_filename_pattern: "GW{week}.csv"
logging:
  level: "INFO"
  log_file: "./logs/pipeline.log"
target_gameweek: 2
```

## Usage

**Currently available (Phase 1 — data ingestion):**

```python
from fpl_predictor.config import AppConfig
from fpl_predictor.data.ingestion import DataIngestion

config = AppConfig.from_yaml("configs/config.yaml")
ingestion = DataIngestion(config.data)

training_data, prediction_target = ingestion.build_training_and_prediction_sets(
    target_gameweek=config.target_gameweek
)
print(training_data.shape, prediction_target.shape)
```

**Run the test suite:**

```bash
pytest tests/ -v
```

**Coming in later phases** (see roadmap below) — once Phase 8 lands, the
full pipeline will run end-to-end via:

```bash
python -m fpl_predictor.pipeline --config configs/config.yaml
```

## Model Performance (from the original research)

| Model | Metric | Result |
| --- | --- | --- |
| CatBoostClassifier (minutes gate) | Accuracy | 79.9% |
| CatBoostClassifier (minutes gate) | F1 Score | 77.9% |
| LGBMRegressor (points, 8-fold CV) | RMSE | < 2.5 points |
| LGBMRegressor (points, 8-fold CV) | MAE | < 2.5 points |

*(These are the original research results carried over from the thesis
methodology; the refactor's Phase 4–6 test suite will re-validate them
against the OOP implementation as those branches land.)*

## Project Progress & Roadmap

Development happens on short-lived feature branches, one pipeline stage
per branch, each merged to `main` behind its own test suite.

- [x] `feature/pipeline-data-ingestion` — Config management (`AppConfig`), structured logging, and `DataIngestion` (raw CSV loading + training/prediction-set assembly). Unit-tested against synthetic fixtures.
- [ ] `feature/pipeline-preprocessing` — `DataPreprocessor`: position normalization, composite index + de-dup, datetime feature extraction, `minutes` → binary target encoding.
- [ ] `feature/pipeline-feature-engineering` — `FeatureEngineer`: categorical encoding fit-on-train/apply-on-test, `was_home` binarization, model column selection.
- [ ] `feature/model-minutes-classifier` — `MinutesGateModel` wrapping `CatBoostClassifier`, with config-driven hyperparameters.
- [ ] `feature/model-points-regressor` — `PointsRegressionModel` wrapping `LGBMRegressor` + 8-fold `KFold` cross-validation.
- [ ] `feature/model-evaluation` — `ModelEvaluator`: classification/regression reports, per-position breakdowns.
- [ ] `feature/squad-optimizer` — `SquadSelector`: top-N-per-position selection under FPL squad-composition constraints.
- [ ] `feature/pipeline-orchestration-cli` — `FPLPipeline` end-to-end orchestrator + CLI entry point (`python -m fpl_predictor.pipeline`).
- [ ] `test/ci-pipeline-integration` — GitHub Actions workflow running `pytest` + linting on every pull request.

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the full design rationale
behind each stage.

## License

MIT — see `LICENSE`.
