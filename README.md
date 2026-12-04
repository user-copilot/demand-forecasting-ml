# Demand Forecasting for a $20M Manufacturer

A complete, reproducible machine learning portfolio project demonstrating end-to-end **aggregate monthly revenue forecasting** for a synthetic $20M manufacturing business using Python and scikit-learn.

> **Important**: This is a **portfolio demonstration project**. All data is **synthetic** and generated from code. No real client data is used. The business scenario, parameters, and generated values are entirely artificial. The project forecasts **aggregate monthly revenue** — it does **not** perform SKU-level demand forecasting.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Synthetic Business Scenario](#synthetic-business-scenario)
3. [Data Generation Methodology](#data-generation-methodology)
4. [Model Architecture](#model-architecture)
5. [Scenario Forecasting](#scenario-forecasting)
6. [Six Business Outputs](#six-business-outputs)
7. [Validation & Testing](#validation--testing)
8. [Reproducibility](#reproducibility)
9. [Project Structure](#project-structure)
10. [Quick Start](#quick-start)
11. [Development Commands](#development-commands)
12. [Key Technical Decisions](#key-technical-decisions)
13. [Methodological Transparency](#methodological-transparency)
14. [Attribution](#attribution)
15. [License](#license)

---

## Project Overview

This project builds a demand forecasting pipeline for a **synthetic** $20M manufacturing business using monthly data from **January 2019 through December 2027 (108 months total)**. It demonstrates production-oriented ML practices including:

- **Synthetic data generation** with realistic patterns: piecewise trend (4 phases), explicit zero-sum seasonality, Ukrainian calendar (pre-war/wartime), ROAS-based marketing, natural outliers (~2% at 3σ dynamic)
- **Data preprocessing** handling duplicates, missing values, and outliers
- **Exploratory Data Analysis** with comprehensive visualizations
- **Feature engineering** including YoY changes, marketing budget, promotion calendar, and working days
- **Gradient Boosting Regressor** as the primary model (300 estimators, max_depth=4, learning_rate=0.05)
- **Time-series validation** using expanding window backtesting (not rolling-origin)
- **14-month recursive forecasting** (November 2026 – December 2027)
- **Macro-adjusted scenario analysis** with 3 factors × 2 outputs, quarterly tuple keys, monthly overrides with precedence, ±20% cap
- **Conformal prediction**: declared in configuration (`ForecastConfig.conformal_alpha=0.1`) but **NOT implemented** in `forecasting/predict.py`

### Key Metrics

| Metric | Value |
|--------|-------|
| Historical months | 94 (Jan 2019 – Oct 2026) |
| Forecast months | 14 (Nov 2026 – Dec 2027) |
| Total generated months | 108 |
| GB model: n_estimators | 300 |
| GB model: max_depth | 4 |
| GB model: learning_rate | 0.05 |
| GB model: subsample | 0.8 |
| Test suite | 337 tests, all passing (latest full run) |
| Code coverage | 83% overall (scenarios: 93–100%) |

---

## Synthetic Business Scenario

A hypothetical manufacturer with approximately **$20 million in annual sales (≈$1.67M/month average)**. The synthetic data represents monthly aggregate revenue influenced by:

- **Piecewise trend (4 phases)**: Growth (2019–2022) → Decline/War (2022–2024) → Recovery (2024–2026) → Forecast (2026–2027)
- **Explicit 12-month seasonal profile**: zero-sum, non-sinusoidal, calibrated to Ukrainian market patterns
- **Promotional campaigns**: deterministic calendar, 15% multiplicative lift on trend
- **Marketing budget**: piecewise trajectory with ROAS=2.0, deterministic with no noise
- **Working days**: Ukrainian calendar with pre-war (holidays excluded) vs wartime (holidays = working days) regimes
- **Noise**: dynamic σ per month, ~2% natural outliers at 3σ (separate from artificial quality defects)

---

## Data Generation Methodology

### Period & Observations

| Parameter | Value |
|-----------|-------|
| Historical period | January 2019 – October 2026 |
| Forecast period | November 2026 – December 2027 |
| Frequency | Monthly (month-start, `MS` frequency) |
| Total observations | 108 monthly records |
| Reference date (t=0) | January 2022 |

### Additive Model (6 Components)

```
total_revenue = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Component | Implementation | Key Parameters |
|-----------|---------------|----------------|
| **Trend** | Piecewise linear, 4 phases, continuity enforced at boundaries | Phase 1: +5,000/mo (2019-01 → 2022-01)<br>Phase 2: -17,500/mo (2022-02 → 2024-09)<br>Phase 3: +16,000/mo (2024-10 → 2026-10)<br>Phase 4: +5,000/mo (2026-11 → 2027-12) |
| **Seasonality** | Explicit 12-month profile, zero-sum, annual repeat verified | Not sinusoidal; 12 explicit monthly factors |
| **Promotions** | Deterministic calendar, 15% lift on trend | Fixed months (Mar, Jun, Sep, Nov); no timing variation |
| **Marketing** | Piecewise budget trajectory, ROAS-based effect | Effect = budget × efficiency (deterministic) |
| **Working Days** | Ukrainian calendar with regime switch | Pre-war (≤2022-02): holidays excluded<br>Wartime (≥2022-03): holidays = working days |
| **Noise** | Normal(0, σ_dynamic), ~2% natural outliers at 3σ | σ varies by month; outliers flagged in `is_natural_outlier` |

### Artificial Data Quality Issues (Optional, Separate Dataset)

A separate "dirty" dataset can be generated with controlled issues (seed = 43, distinct from generation seed 42):

1. **2 duplicate rows** (exact copies of random existing rows)
2. **3 missing `marketing_budget` values** (set to `NaN` at random indices)
3. **1 revenue anomaly** (±$150,000 added to original value at random index)

> The clean dataset is **always preserved unchanged**. Quality issues are only added to a copy when explicitly requested. The artificial anomaly is **distinct from natural outliers** (which are generated at seed 142 = 42 + 100 as part of the stochastic process).

---

## Model Architecture

### Primary Model: Gradient Boosting Regressor

```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=3,
    subsample=0.8,
    random_state=42
)
```

- **No `n_jobs`**: `GradientBoostingRegressor` does not support parallel training
- **No `colsample_bytree`**: not a parameter of sklearn's GBR
- Trained on 94 historical months with 34 engineered features
- Recursive multi-step forecasting for 14-month horizon

### Baseline Models (Legacy, for Comparison)

- `NaiveForecaster` — last observed value
- `SeasonalNaiveForecaster` — same month previous year
- `RidgeForecaster` — Ridge regression with cross-validated alpha

### Feature Engineering (34 Features)

- Lag features (1, 2, 3, 6, 12 months)
- Rolling statistics (3, 6, 12-month windows)
- Year-over-year changes
- Month-of-year, quarter, season indicators
- Promotion flags and marketing budget
- Working days and holiday indicators
- Trend and seasonality decomposition residuals

---

## Scenario Forecasting

### Architecture Highlights

| Feature | Implementation |
|---------|----------------|
| **Recursive forecasting** | Independent history copy per scenario (no leakage) |
| **GB Reference** | Separate recursive run with `adjustment_fn=None` |
| **Base scenario = GB Reference** | Verified: max difference < 1e-10 (actual: 0.00e+00) |
| **Quarterly keys** | Tuple `(year, quarter)` — enables Q4 2026 ≠ Q4 2027 independence |
| **Monthly overrides** | `YYYY-MM` keys take precedence over quarterly scores |
| **Impact matrix** | 3 factors × 2 outputs (Market Demand, Marketing Effectiveness) |
| **Cap enforcement** | ±20% on total adjustment per month |

### Macro Factors (3) → Outputs (2)

| Factor | Market Demand | Marketing Effectiveness |
|--------|---------------|------------------------|
| Military Situation | **+0.8** | **0.0** |
| Tax Policy | **+0.5** | **0.0** |
| Economic Recovery Funding | **+0.8** | **0.0** |

> **Note**: Marketing Effectiveness coefficients are **all zeros** in the approved impact matrix. The `marketing_effectiveness` output is driven solely by manual overrides in scenario configs (Optimistic: +0.03, Pessimistic: -0.03).

### Sensitivity Configuration (Shared Across All 3 Scenarios)

| Parameter | Value | Note |
|-----------|-------|------|
| `demand_sensitivity` | 0.55 | Shared — **not scenario-specific** |
| `marketing_sensitivity` | 0.30 | Shared — **not scenario-specific** |
| `interaction_k` | 0.25 | Shared — **not scenario-specific** |
| `promo_sensitivity` | 0.25 | Shared — **not scenario-specific** |

> **Discrepancy from original specification**: The initial design specified scenario-specific sensitivity values (Optimistic: 0.80/0.45/0.40/0.40, Base: 0.55/0.30/0.25/0.25, Pessimistic: 0.20/0.10/0.10/0.10). The executable notebook pipeline creates **one shared `SensitivityConfig`** (demand_sensitivity=0.55, marketing_sensitivity=0.30, interaction_k=0.25, promo_sensitivity=0.25) and passes it to all three scenarios. The scenario-specific factory functions in `config.py` (`create_optimistic_scenario`, etc.) exist but are **not called** by the current notebook pipeline; their values are not active settings.

### Scenario Definitions

| Parameter | Optimistic | Base | Pessimistic |
|-----------|------------|------|-------------|
| Promo budget deviation | +15% | 0% | -15% |
| Promo intensity | 3 | 0 | -3 |
| Market demand override | +0.05 | None | -0.05 |
| Marketing effectiveness override | +0.03 | 0.0 | -0.03 |
| Macro quarterly scores | User-defined (default: {}) | User-defined (default: {}) | User-defined (default: {}) |

---

## Six Business Outputs

The `04_forecasting_scenarios.ipynb` notebook produces six business-ready outputs:

| # | Output | Format | Description |
|---|--------|--------|-------------|
| **1** | **Monthly Forecast Table** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[GB Reference, Optimistic, Base, Pessimistic] |
| **2** | **Quarterly & Annual Comparisons** | Two `pd.DataFrame`s | Quarterly: 5 rows (Q4 2026 partial + Q1–Q4 2027)<br>Annual: 2 rows (2026 Nov–Dec, 2027 full) |
| **3** | **Historical + Forecast Chart** | Matplotlib Figure | Actual `total_revenue` (94 historical months) + 4 scenario lines (14 forecast months) |
| **4** | **Scenario Comparison Chart** | Matplotlib Figure | 4 lines over 14-month horizon only (GB Ref, Opt, Base, Pes) |
| **5** | **Factor Contribution Tables** | `dict[str, pd.DataFrame]` | Per-scenario monthly decomposition: demand, marketing, interaction, promo budget, promo intensity, macro market demand, macro marketing effectiveness |
| **6** | **Dynamic Business Interpretation** | Markdown | Auto-generated text: key drivers, cap bindings, scenario deltas, Q4 2026 vs 2027 independence note |

All tables use `display(df)` for rich Jupyter rendering. Verification cell asserts Base/GB equivalence `< 1e-10`.

---

## Validation & Testing

### Test Suite

- **337 tests collected and passing** in the latest full test run (exit code 0)
- Counts below are the current pytest collection counts by test file.

| Test File | Tests | Module Covered |
|-----------|-------|----------------|
| `test_data_generation.py` | 82 | `data/generate.py` |
| `test_eda.py` | 38 | `eda/*` |
| `test_forecasting_predict.py` | 10 | `data/features.py`, `forecasting/predict.py`, GB/Ridge recursive methods |
| `test_scenarios_config.py` | 99 | `scenarios/config.py` |
| `test_scenarios_factors.py` | 34 | `scenarios/factors.py` |
| `test_scenarios_adjustments.py` | 44 | `scenarios/adjustments.py` |
| `test_scenarios_forecast.py` | 30 | `scenarios/forecast.py` |

### Key Invariants Verified

| Invariant | Test | Status |
|-----------|------|--------|
| Base scenario = GB Reference (< 1e-10) | `TestBaseEquivalenceToGB` | ✅ 0.00e+00 |
| Q4 2026 and Q4 2027 independent | `TestQ4YearQuarterIndependence` | ✅ |
| Cap enforcement ±20% | `TestMonthByMonthAdjustmentApplication` | ✅ |
| Independent recursive histories | `TestIndependentRecursiveHistories` | ✅ |
| Monthly override precedence | `TestCalculateMacroImpact` | ✅ |
| Promo decomposition exact | `TestCalculatePromoEffect` | ✅ |
| -100% budget deviation allowed | `TestMinus100PercentBudget` | ✅ |

### Validation Methodology

- **Expanding window backtesting** (not rolling-origin)
- Metrics: MAE, RMSE, WAPE, MASE
- Conformal prediction: **declared in config, NOT implemented**

---

## Reproducibility

| Element | Value |
|---------|-------|
| Python version | 3.13.7 (pinned in `.python-version`) |
| Package manager | uv (locked in `uv.lock`) |
| Data generation seed | **42** (trend noise, seasonality, marketing); **142** (natural outliers: `cfg.random_seed + 100`) |
| Quality issues seed | **43** (artificial defects: duplicates, missing values, anomaly — separate from generation) |
| Model random_state | 42 (GBRegressor, Ridge CV, train/test splits) |
| Dependencies | Exact versions locked in `uv.lock` |

> **Seed separation**: Generation uses seed 42 for all natural stochasticity. Artificial quality defects use seed 43 on a **copy** of the clean data. The clean dataset is never modified.

---

## Project Structure

```
demand_forecasting_ml/
├── data/
│   ├── raw/                 # Generated synthetic data (gitignored)
│   └── processed/           # Cleaned features (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_modeling.ipynb               # Model training and comparison
│   ├── 03_backtesting.ipynb            # Expanding window validation (no separate file; implemented in `02_modeling.ipynb` & `src/demand_forecast/validation/backtest.py`)
│   ├── 04_forecasting_scenarios.ipynb  # Phase 5.4 — 6 business outputs (MAIN)
│   └── 04_forecasting_scenarios_executed.ipynb  # Pre-executed with outputs
├── src/
│   └── demand_forecast/
│       ├── __init__.py
│       ├── config.py                 # 486 lines: all dataclass configs
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generate.py           # 647 lines: synthetic data (Phase 2)
│       │   └── features.py           # 318 lines: feature engineering
│       ├── eda/                      # 7 modules (Phase 3)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baselines.py          # Naive, SeasonalNaive (legacy)
│       │   ├── ridge.py              # RidgeForecaster (legacy)
│       │   └── gb.py                 # 147 lines: GBForecaster (primary)
│       ├── validation/
│       │   ├── __init__.py
│       │   └── backtest.py           # 437 lines: expanding window (legacy)
│       ├── forecasting/
│       │   ├── __init__.py
│       │   └── predict.py            # 245 lines: final forecast (conformal declared, not implemented)
│       └── scenarios/                # Phase 5 — портфоліо-демо (production-oriented практики, не розгорнута система)
│           ├── __init__.py
│           ├── config.py             # 486 lines: ScenarioConfig, MacroConfig, etc.
│           ├── factors.py            # 169 lines: macro factor calculations
│           ├── adjustments.py        # 337 lines: demand/marketing/promo effects
│           └── forecast.py           # 423 lines: recursive forecasting
├── tests/                            # 337 tests total
│   ├── test_data_generation.py
│   ├── test_eda.py
│   ├── test_forecasting_predict.py
│   ├── test_scenarios_config.py
│   ├── test_scenarios_factors.py
│   ├── test_scenarios_adjustments.py
│   └── test_scenarios_forecast.py
├── reports/figures/                  # Generated plots (gitignored)
├── .github/workflows/ci.yml          # Lint + test + typecheck
├── pyproject.toml                    # Project config, dependencies, tooling
├── uv.lock                           # Locked dependencies
├── run_pipeline.py                   # SKELETON ONLY (TODO comments, not a working CLI)
├── Makefile                          # Common commands
└── README.md                         # This file
```

> **Note**: `run_pipeline.py` is a **skeleton with TODO comments** — not a working CLI entry point. Expanding window validation is implemented in `02_modeling.ipynb` and `src/demand_forecast/validation/backtest.py`; there is no separate `03_backtesting.ipynb` file.

---

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Installation

```bash
# Clone and enter the project
git clone <repository-url>
cd demand_forecasting_ml

# Create virtual environment and install dependencies
uv sync --all-extras

# Or with pip:
# python -m venv .venv
# source .venv/bin/activate
# pip install -e ".[dev]"

# Register Jupyter kernel
uv run python -m ipykernel install --user --name=demand-forecast --display-name="Demand Forecast"
```

### Run Notebooks

```bash
# Open Jupyter Lab
uv run jupyter lab
```

Key notebook: **`notebooks/04_forecasting_scenarios.ipynb`** — executes the full Phase 5.4 pipeline and produces all 6 business outputs.

### Generate Synthetic Data

```bash
# Generate clean data only
uv run python -m demand_forecast.data.generate

# Generate both clean and dirty datasets
uv run python -c "
from demand_forecast.data.generate import generate_and_save_data
from demand_forecast.config import config
from pathlib import Path
generate_and_save_data(Path(config.paths.data_raw), include_quality_issues=True)
"
```

---

## Development Commands

```bash
# Run all tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src/demand_forecast

# Run linting
uv run ruff check .
uv run ruff format .

# Run type checking (Phase 5 clean; legacy has known issues)
uv run mypy src/demand_forecast/scenarios
uv run mypy src/demand_forecast/data/generate.py
uv run mypy src/demand_forecast/models/gb.py

# Run specific test modules
uv run pytest tests/test_forecasting_predict.py -v
uv run pytest tests/test_scenarios_forecast.py -v
uv run pytest tests/test_data_generation.py -v
```

---

## Key Technical Decisions

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Python | 3.13.7 | Modern, pinned for reproducibility |
| Package manager | uv | Fast, reliable locking via `uv.lock` |
| ML library | scikit-learn (built-in GBR) | No external ML deps; transparent, auditable |
| Primary model | GradientBoostingRegressor | Strong baseline for tabular time-series |
| GB hyperparameters | 300 / 4 / 0.05 / 0.8 | Balanced bias-variance; verified on synthetic data |
| Validation | Expanding window | Appropriate for single-series forecasting |
| Uncertainty quantification | Conformal prediction (config only) | Declared in `ForecastConfig`; NOT implemented |
| Configuration | Python dataclasses (frozen) | Type-safe, IDE-friendly, validated in `__post_init__` |
| Scenario architecture | Independent recursive histories | Prevents leakage; enables per-scenario counterfactuals |
| Quarterly keys | Tuple `(year, quarter)` | Enables Q4 2026 ≠ Q4 2027 independence |
| Monthly override precedence | Explicit in `MacroConfig.get_factor_score()` | Business requirement: monthly precision over quarterly |
| Cap on adjustments | ±20% per month | Prevents runaway scenario divergence |

---

## Methodological Transparency

### What This Project IS

- A **portfolio demonstration** of production-oriented ML engineering practices
- A **synthetic end-to-end pipeline** with known ground truth for validation
- A **scenario analysis tool** for business decision support (what-if exploration)
- **Tested, type-checked, and linted** (Phase 5 scenario modules: 0 mypy/ruff errors; coverage: config.py 57%, adjustments.py 86%, factors.py 95%, forecast.py 100%)

### What This Project is NOT

- **Not SKU-level forecasting** — forecasts aggregate monthly revenue only
- **Not production-ready** — synthetic data, expert assumptions, no causal claims
- **Not a causal model** — macro factors are **expert-specified coefficients**, not estimated from data
- **Not a statistical confidence interval** — scenario range (Optimistic–Pessimistic) is a **planning envelope**, not a probabilistic prediction interval
- **Not conformal prediction** — declared in config, not implemented in code

### Explicit Assumptions

1. **Synthetic data**: All patterns (trend, seasonality, promo, marketing, calendar) are **expert-specified**, not learned from real data
2. **Additive decomposition**: Components sum linearly — no interactions in ground truth
3. **Macro impact matrix**: Coefficients are **subjective expert inputs** (e.g., Military Situation → Market Demand = +0.8)
4. **Marketing effectiveness = 0** in impact matrix; driven only by manual scenario overrides
5. **Sensitivity parameters**: Shared across scenarios (implementation) vs scenario-specific (original spec) — documented discrepancy
6. **Natural outliers**: ~2% at 3σ dynamic — exact count not verified (depends on random draw at seed 42; test validates range 0–5)
7. **No retraining**: Model trained once on 94-month historical; 14-month forecast uses recursive features only

---

## Attribution

| Role | Agent |
|------|-------|
| **Project Owner** | Igor DS |
| **Coordinator / Architect** | ChatGPT |
| **Primary Executor** | Claude Code CLI |
| **Reserve Reviewer** | Codex CLI |

No fictional author names are used.

---

## License

License metadata: MIT (`pyproject.toml`).
No separate `LICENSE` file is included.

---

---

# Прогнозування попиту для виробника на $20M

Повний, відтворюваний портфоліо-проект машинного навчання, що демонструє комплексне **прогнозування сукупної місячної виручки** для синтетичного виробничого бізнесу на $20M з використанням Python та scikit-learn.

> **Важливо**: Це **портфоліо-демонстраційний проєкт**. Усі дані **синтетичні** і згенеровані кодом. Жодних реальних клієнтських даних не використовується. Бізнес-сценарій, параметри та згенеровані значення повністю штучні. Проєкт прогнозує **сукупну місячну виручку** — він **НЕ** виконує SKU-level прогнозування попиту.

---

## Зміст

1. [Огляд проєкту](#огляд-проєкту)
2. [Синтетичний бізнес-сценарій](#синтетичний-бізнес-сценарій)
3. [Методологія генерації даних](#методологія-генерації-даних)
4. [Архітектура моделі](#архітектура-моделі)
5. [Сценарне прогнозування](#сценарне-прогнозування)
6. [Шість бізнес-виводів](#шість-бізнес-виводів)
7. [Валідація та тестування](#валідація-та-тестування)
8. [Відтворюваність](#відтворюваність)
9. [Структура проєкту](#структура-проєкту)
10. [Швидкий старт](#швидкий-старт)
11. [Команди розробки](#команди-розробки)
12. [Ключові технічні рішення](#ключові-технічні-рішення)
13. [Методологічна прозорість](#методологічна-прозорість)
14. [Авторство](#авторство)
15. [Ліцензія](#ліцензія-1)

---

## Огляд проєкту

Цей проєкт будує конвеєр прогнозування попиту для **синтетичного** виробничого бізнесу на $20M з використанням місячних даних з **січня 2019 по грудень 2027 (108 місяців усього)**. Він демонструє практики ML, орієнтовані на продакшн:

- **Генерація синтетичних даних** з реалістичними патернами: кусково-лінійний тренд (4 фази), експліцитна zero-sum сезонність, український календар (передвійний/військовий час), ROAS-базовий маркетинг, природні викиди (~2% за 3σ динамічно)
- **Попередня обробка даних** з обробкою дублікатів, пропущених значень та викидів
- **Розвідковий аналіз даних (EDA)** з комплексними візуалізаціями
- **Фीचер-інженерінг** включаючи YoY зміни, маркетинговий бюджет, промо-календар та робочі дні
- **Gradient Boosting Regressor** як основна модель (300 естіматорів, max_depth=4, learning_rate=0.05)
- **Валідація часових рядів** за розширюваним вікном (expanding window, не rolling-origin)
- **14-місячне рекурсивне прогнозування** (листопад 2026 – грудень 2027)
- **Макро-скоррегований сценарний аналіз** з 3 факторами × 2 виходами, quarterly tuple keys, місячними оверрайдами з пріоритетом, ±20% cap
- **Conformal prediction**: оголошений у конфігурації (`ForecastConfig.conformal_alpha=0.1`) але **НЕ реалізований** у `forecasting/predict.py`

### Ключові метрики

| Метрика | Значення |
|---------|----------|
| Історичні місяці | 94 (січ 2019 – жовт 2026) |
| Прогнозні місяці | 14 (лист 2026 – груд 2027) |
| Всього згенеровано місяців | 108 |
| GB модель: n_estimators | 300 |
| GB модель: max_depth | 4 |
| GB модель: learning_rate | 0.05 |
| GB модель: subsample | 0.8 |
| Тестовий набір | 337 тестів, всі проходять (останній повний запуск) |
| Покриття коду | 83% загалом (scenarios: 93–100%) |

---

## Синтетичний бізнес-сценарій

Гіпотетичний виробник із приблизно **$20 млн річної виручки (≈$1.67M/місяць середньо)**. Синтетичні дані представляють місячну сукупну виручку, що формується під впливом:

- **Кусково-лінійний тренд (4 фази)**: Зростання (2019–2022) → Спад/Війна (2022–2024) → Відновлення (2024–2026) → Прогноз (2026–2027)
- **Експліцитний 12-місячний сезонний профіль**: zero-sum, несинусоїдальний, калібрований під українські ринкові патерни
- **Промо-кампанії**: детермінований календар, 15% мультиплікативний підйом на тренді
- **Маркетинговий бюджет**: кусково-лінійна траєкторія з ROAS=2.0, детермінована без шуму
- **Робочі дні**: український календар з перемиканням режимів: передвійний (святкові дні виключені) vs воєнний час (святкові = робочі дні)
- **Шум**: динамічне σ на місяць, ~2% природних викидів за 3σ (окремо від штучних дефектів якості)

---

## Методологія генерації даних

### Період та спостереження

| Параметр | Значення |
|----------|----------|
| Історичний період | Січень 2019 – Жовтень 2026 |
| Прогнозний період | Листопад 2026 – Грудень 2027 |
| Частота | Місячна (month-start, `MS` frequency) |
| Всього спостережень | 108 місячних записів |
| Референс дата (t=0) | Січень 2022 |

### Адитивна модель (6 компонентів)

```
total_revenue = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Компонент | Реалізація | Ключові параметри |
|-----------|------------|-------------------|
| **Тренд** | Piecewise linear, 4 фази, неперервність на границях | Фаза 1: +5,000/міс (2019-01 → 2022-01)<br>Фаза 2: -17,500/міс (2022-02 → 2024-09)<br>Фаза 3: +16,000/міс (2024-10 → 2026-10)<br>Фаза 4: +5,000/міс (2026-11 → 2027-12) |
| **Сезонність** | Експліцитний 12-місячний профіль, zero-sum, перевірена річна повторюваність | Не синусоїда; 12 експліцитних місячних факторів |
| **Промо** | Детермінований календар, 15% lift на тренді | Фіксовані місяці (Бер, Чер, Вер, Лис); без варіації таймінгу |
| **Маркетинг** | Piecewise траєкторія бюджету, ROAS-базовий ефект | Ефект = budget × efficiency (детерміновано) |
| **Робочі дні** | Український календар з перемиканням режимів | Передвійний (≤2022-02): святкові виключені<br>Військовий (≥2022-03): святкові = робочі дні |
| **Шум** | Normal(0, σ_dynamic), ~2% природних викидів за 3σ | σ змінюється по місяцях; викиди позначені в `is_natural_outlier` |

### Штучні дефекти якості даних (Опціонально, Окремий датасет)

Може бути згенерований окремий "брудний" датасет з контрольованими проблемами (seed = 43, відмінний від генерації seed 42):

1. **2 дубльовані рядки** (точні копії випадкових існуючих рядків)
2. **3 пропущені значення `marketing_budget`** (встановлені в `NaN` у випадкових індексах)
3. **1 аномалія виручки** (±$150,000 додано до оригінального значення у випадковому індексі)

> Чистий датасет **завжди зберігається незмінним**. Проблеми якості додаються лише до копії при явному запиті. Штучна аномалія **окремо від природних викидів** (які генеруються за seed 42 як частина стохастичного процесу).

---

## Архітектура моделі

### Основна модель: Gradient Boosting Regressor

```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=3,
    subsample=0.8,
    random_state=42
)
```

- **Немає `n_jobs`**: `GradientBoostingRegressor` не підтримує паралельне навчання
- **Немає `colsample_bytree`**: не є параметром sklearn GBR
- Навчена на 94 історичних місяцях з 34 инженерованими фічями
- Рекурсивне багатофазове прогнозування на 14-місяцій горизонті

### Базові моделі (Legacy, для порівняння)

- `NaiveForecaster` — останнє спостережене значення
- `SeasonalNaiveForecaster` — той самий місяць минулого року
- `RidgeForecaster` — Ridge регресія з cross-validated alpha

### Фічер-інженерінг (34 ознаки)

- Lag features (1, 2, 3, 6, 12 місяців)
- Rolling статистики (3, 6, 12-місячні вікна)
- Річні зміни (Year-over-year)
- Індикатори місяця року, кварталу, сезону
- Промо-прапорці та маркетинговий бюджет
- Робочі дні та індикатори святкових днів
- Резидуали декомпозиції тренду та сезонності

---

## Сценарне прогнозування

### Архітектурні виділення

| Риса | Реалізація |
|------|------------|
| **Рекурсивне прогнозування** | Незалежна копія історії на сценарій (без витоків) |
| **GB Reference** | Окремий рекурсивний прогон з `adjustment_fn=None` |
| **Base scene = GB Reference** | Перевірено: max різниця < 1e-10 (фактично: 0.00e+00) |
| **Quarterly ключі** | Tuple `(year, quarter)` — дозволяє Q4 2026 ≠ Q4 2027 незалежність |
| **Місячні оверрайди** | Ключі `YYYY-MM` мають пріоритет над quarterly scores |
| **Імпакт-матриця** | 3 фактори × 2 виходи (Market Demand, Marketing Effectiveness) |
| **Cap enforcement** | ±20% на загальну коректировку на місяць |

### Макро-фактори (3) → Виходи (2)

| Фактор | Market Demand | Marketing Effectiveness |
|--------|---------------|------------------------|
| Military Situation | **+0.8** | **0.0** |
| Tax Policy | **+0.5** | **0.0** |
| Economic Recovery Funding | **+0.8** | **0.0** |

> **Примітка**: Коефіцієнти Marketing Effectiveness — **всі нулі** у затвердженій impact matrix. Вихід `marketing_effectiveness` формується виключно ручними оверрайдами в конфігах сценаріїв (Optimistic: +0.03, Pessimistic: -0.03).

### Конфігурація чутливості (Shared Across All 3 Scenarios)

| Параметр | Значення | Примітка |
|----------|----------|----------|
| `demand_sensitivity` | 0.55 | Shared — **НЕ scene-specific** |
| `marketing_sensitivity` | 0.30 | Shared — **НЕ scene-specific** |
| `interaction_k` | 0.25 | Shared — **НЕ scene-specific** |
| `promo_sensitivity` | 0.25 | Shared — **НЕ scene-specific** |

> **Розбіжність з оригінальною специфікацією**: Початковий дизайн передбачав scene-specific sensitivity (Optimistic: 0.80/0.45/0.40/0.40, Base: 0.55/0.30/0.25/0.25, Pessimistic: 0.20/0.10/0.10/0.10). Виконуваний ноутбук створює **один спільний `SensitivityConfig`** (demand_sensitivity=0.55, marketing_sensitivity=0.30, interaction_k=0.25, promo_sensitivity=0.25) і передає його у всі три сценарії. Фабричні функції у `config.py` (`create_optimistic_scenario` тощо) існують, але **не викликаються** поточним конвеєром ноутбука; їх значення не є активними налаштуваннями.

### Визначення сценаріїв

| Параметр | Optimistic | Base | Pessimistic |
|----------|------------|------|-------------|
| Promo budget deviation | +15% | 0% | -15% |
| Promo intensity | 3 | 0 | -3 |
| Market demand override | +0.05 | None | -0.05 |
| Marketing effectiveness override | +0.03 | 0.0 | -0.03 |
| Macro quarterly scores | Користувач (дефолт: {}) | Користувач (дефолт: {}) | Користувач (дефолт: {}) |

---

## Шість бізнес-виводів

Ноутбук `04_forecasting_scenarios.ipynb` генерує шість бізнес-готовних виводів:

| # | Вивід | Формат | Опис |
|---|-------|--------|------|
| **1** | **Monthly Forecast Table** | `pd.DataFrame` 14×4 | Index="YYYY-MM", columns=[GB Reference, Optimistic, Base, Pessimistic] |
| **2** | **Quarterly & Annual Comparisons** | Два `pd.DataFrame` | Quarterly: 5 рядків (Q4 2026 partial + Q1–Q4 2027)<br>Annual: 2 рядки (2026 лис-груд, 2027 повний) |
| **3** | **Historical + Forecast Chart** | Matplotlib Figure | Actual `total_revenue` (94 історичних місяці) + 4 сценарні лінії (14 прогнозних місяців) |
| **4** | **Scenario Comparison Chart** | Matplotlib Figure | 4 лінії на 14-місячній горизонті (GB Ref, Opt, Base, Pes) |
| **5** | **Factor Contribution Tables** | `dict[str, pd.DataFrame]` | Розбивка по сценарах/місяцях: demand, marketing, interaction, promo budget, promo intensity, macro market demand, macro marketing effectiveness |
| **6** | **Dynamic Business Interpretation** | Markdown | Автогенерований текст: ключові драйвери, спрацювання капів, дельти сценаріїв, нотатка про незалежність Q4 2026 vs 2027 |

Усі таблиці використовують `display(df)` для багатого Jupyter-рендерингу. Верифікаційна клітинка перевіряє Base/GB equivalence `< 1e-10`.

---

## Валідація та тестування

### Тестовий набір

- **337 тестів зібрано та успішно пройдено** в останньому повному запуску (exit code 0)
- Нижче наведено актуальну кількість тестів за результатами збору pytest для кожного файлу.

| Файл тестів | Тестів | Покриваний модуль |
|-------------|--------|-------------------|
| `test_data_generation.py` | 82 | `data/generate.py` |
| `test_eda.py` | 38 | `eda/*` |
| `test_forecasting_predict.py` | 10 | `data/features.py`, `forecasting/predict.py`, рекурсивні методи GB/Ridge |
| `test_scenarios_config.py` | 99 | `scenarios/config.py` |
| `test_scenarios_factors.py` | 34 | `scenarios/factors.py` |
| `test_scenarios_adjustments.py` | 44 | `scenarios/adjustments.py` |
| `test_scenarios_forecast.py` | 30 | `scenarios/forecast.py` |

### Ключові інваріанти, перевірені тестами

| Інваріант | Тест | Статус |
|-----------|------|--------|
| Base scene = GB Reference (< 1e-10) | `TestBaseEquivalenceToGB` | ✅ 0.00e+00 |
| Q4 2026 і Q4 2027 незалежні | `TestQ4YearQuarterIndependence` | ✅ |
| Cap enforcement ±20% | `TestMonthByMonthAdjustmentApplication` | ✅ |
| Незалежні рекурсивні історії | `TestIndependentRecursiveHistories` | ✅ |
| Пріоритет місячних оверрайдів | `TestCalculateMacroImpact` | ✅ |
| Точна промо-декомпозиція | `TestCalculatePromoEffect` | ✅ |
| -100% budget deviation allowed | `TestMinus100PercentBudget` | ✅ |

### Методологія валідації

- **Expanding window backtesting** (не rolling-origin)
- Метрики: MAE, RMSE, WAPE, MASE
- Conformal prediction: **оголошений у конфігурації, НЕ реалізований у коді**

---

## Відтворюваність

| Елемент | Значення |
|---------|----------|
| Python версія | 3.13.7 (pinned у `.python-version`) |
| Менеджер пакетів | uv (locked у `uv.lock`) |
| Seed генерації даних | **42** (тренд-шум, сезонність, маркетинг); **142** (природні викиди: `cfg.random_seed + 100`) |
| Seed дефектів якості | **43** (штучні дефекти: дублікати, пропуски, аномалія — окремо від генерації) |
| Model random_state | 42 (GBRegressor, Ridge CV, train/test splits) |
| Залежності | Точні версії зафіксовані у `uv.lock` |

> **Розділення seed'ів**: Генерація використовує seed 42 для всієї природної стохастичності. Штучні дефекти якості використовують seed 43 на **копії** чистих даних. Чистий датасет ніколи не модифікується.

---

## Структура проєкту

```
demand_forecasting_ml/
├── data/
│   ├── raw/                 # Згенеровані синтетичні дані (gitignored)
│   └── processed/           # Очищені фічі (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_modeling.ipynb               # Model training and comparison
│   ├── 03_backtesting.ipynb            # Перевірка з розширюваним навчальним вікном реалізована в `02_modeling.ipynb` та `src/demand_forecast/validation/backtest.py`
│   ├── 04_forecasting_scenarios.ipynb  # Phase 5.4 — 6 бізнес-виводів (ГОЛОВНИЙ)
│   └── 04_forecasting_scenarios_executed.ipynb  # Предвиконаний з виводами
├── src/
│   └── demand_forecast/
│       ├── __init__.py
│       ├── config.py                 # 486 рядків: всі dataclass конфіги
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generate.py           # 647 рядків: синтетичні дані (Phase 2)
│       │   └── features.py           # 318 рядків: фічер-інженерінг
│       ├── eda/                      # 7 модулів (Phase 3)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baselines.py          # Naive, SeasonalNaive (legacy)
│       │   ├── ridge.py              # RidgeForecaster (legacy)
│       │   └── gb.py                 # 147 рядків: GBForecaster (primary)
│       ├── validation/
│       │   ├── __init__.py
│       │   └── backtest.py           # 437 рядків: expanding window (legacy)
│       ├── forecasting/
│       │   ├── __init__.py
│       │   └── predict.py            # 245 рядків: final forecast (conformal declared, not implemented)
│       └── scenarios/                # Phase 5 — портфоліо-демо (production-oriented практики, не розгорнута система)
│           ├── __init__.py
│           ├── config.py             # 486 рядків: ScenarioConfig, MacroConfig, etc.
│           ├── factors.py            # 169 рядків: розрахунки макро-факторів
│           ├── adjustments.py        # 337 рядків: demand/marketing/promo ефекти
│           └── forecast.py           # 423 рядки: рекурсивне прогнозування
├── tests/                            # 337 тестів усього
│   ├── test_data_generation.py
│   ├── test_eda.py
│   ├── test_forecasting_predict.py
│   ├── test_scenarios_config.py
│   ├── test_scenarios_factors.py
│   ├── test_scenarios_adjustments.py
│   └── test_scenarios_forecast.py
├── reports/figures/                  # Згенеровані графіки (gitignored)
├── .github/workflows/ci.yml          # Lint + test + typecheck
├── pyproject.toml                    # Project config, dependencies, tooling
├── uv.lock                           # Locked dependencies
├── run_pipeline.py                   # ТІЛЬКИ СКЕЛЕТОН (TODO comments, не робочий CLI)
├── Makefile                          # Поширені команди
└── README.md                         # Цей файл
```

> **Примітка**: `run_pipeline.py` — **лише скелетон з TODO коментарями** — не робочий CLI entry point. Expanding window валідація реалізована у `02_modeling.ipynb` та `src/demand_forecast/validation/backtest.py`; окремого файлу `03_backtesting.ipynb` не існує.

---

## Швидкий старт

### Передумови

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (рекомендовано) або pip

### Встановлення

```bash
# Клонування та вхід у проєкт
git clone <repository-url>
cd demand_forecasting_ml

# Створення venv та встановлення залежностей
uv sync --all-extras

# Або з pip:
# python -m venv .venv
# source .venv/bin/activate
# pip install -e ".[dev]"

# Реєстрація Jupyter kernel
uv run python -m ipykernel install --user --name=demand-forecast --display-name="Demand Forecast"
```

### Запуск ноутбуків

```bash
# Відкрити Jupyter Lab
uv run jupyter lab
```

Ключовий ноутбук: **`notebooks/04_forecasting_scenarios.ipynb`** — виконує повний Phase 5.4 конвеєр і генерує всі 6 бізнес-виводів.

### Генерація синтетичних даних

```bash
# Генерація тільки чистих даних
uv run python -m demand_forecast.data.generate

# Генерація чистих та брудних датасетів
uv run python -c "
from demand_forecast.data.generate import generate_and_save_data
from demand_forecast.config import config
from pathlib import Path
generate_and_save_data(Path(config.paths.data_raw), include_quality_issues=True)
"
```

---

## Команди розробки

```bash
# Запуск всіх тестів
uv run pytest

# Тести з покриттям
uv run pytest --cov=src/demand_forecast

# Лінтинг
uv run ruff check .
uv run ruff format .

# Type checking (Phase 5 чисті; legacy мають відомі проблеми)
uv run mypy src/demand_forecast/scenarios
uv run mypy src/demand_forecast/data/generate.py
uv run mypy src/demand_forecast/models/gb.py

# Запуск конкретних тестових модулів
uv run pytest tests/test_forecasting_predict.py -v
uv run pytest tests/test_scenarios_forecast.py -v
uv run pytest tests/test_data_generation.py -v
```

---

## Ключові технічні рішення

| Аспект | Вибір | Обґрунтування |
|--------|-------|---------------|
| Python | 3.13.7 | Сучасний, pinned для відтворюваності |
| Package manager | uv | Швидкий, надійний locking через `uv.lock` |
| ML бібліотека | scikit-learn (built-in GBR) | Без зовнішніх ML залежностей; прозорий, аудитований |
| Основна модель | GradientBoostingRegressor | Сильна базова лінія для табличних часових рядів |
| GB гіперпараметри | 300 / 4 / 0.05 / 0.8 | Збалансований bias-variance; перевірено на синтетичних даних |
| Валідація | Expanding window | Придатний для single-series forecasting |
| Uncertainty quantification | Conformal prediction (тільки config) | Оголошений у `ForecastConfig`; НЕ реалізований |
| Конфігурація | Python dataclasses (frozen) | Type-safe, IDE-friendly, валідовані в `__post_init__` |
| Scene архітектура | Незалежні рекурсивні історії | Запобігає leakage; дозволяє per-scene counterfactuals |
| Quarterly ключі | Tuple `(year, quarter)` | Дозволяє Q4 2026 ≠ Q4 2027 незалежність |
| Monthly override precedence | Експліцитно в `MacroConfig.get_factor_score()` | Бізнес-вимога: місячна точність над quarterly |
| Cap на коректировках | ±20% на місяць | Запобігає runaway scene divergence |

---

## Методологічна прозорість

### Що цей проєкт Є

- **Портфоліо-демонстрація** практик ML engineering, орієнтованих на продакшн
- **Синтетичний end-to-end конвеєр** з відомою ground truth для валідації
- **Інструмент сценарного аналізу** для підтримки бізнес-рішень (what-if exploration)
- **Протестований, типізований, лінтований** (Phase 5 модулі сценаріїв: 0 mypy/ruff помилок; покриття: config.py 57%, adjustments.py 86%, factors.py 95%, forecast.py 100%)

### Що цей проєкт НЕ є

- **Не SKU-level прогнозування** — прогнозує лише сукупну місячну виручку
- **Не production-ready** — синтетичні дані, експертні припущення, немає причинно-наслідкових тверджень
- **Не причинно-наслідкова модель** — макро-фактори це **експертно задані коефіцієнти**, не оцінені з даних
- **Не статистичний довірчий інтервал** — сценарний діапазон (Optimistic–Pessimistic) це **планова оболонка**, не прогнозівальний довірчий інтервал
- **Не conformal prediction** — оголошений у конфігурації, не реалізований у коді

### Експліцитні припущення

1. **Синтетичні дані**: Всі патерни (тренд, сезонність, промо, маркетинг, календар) — **експертно задані**, не вивчені з реальних даних
2. **Адитивна декомпозиція**: Компоненти сумуються лінійно — немає взаємодій у ground truth
3. **Macro impact matrix**: Коефіцієнти — **суб'єктивні експертні вводи** (напр., Military Situation → Market Demand = +0.8)
4. **Marketing effectiveness = 0** у impact matrix; формується лише ручними scene overrides
5. **Sensitivity параметри**: Shared між сценаріями (реалізація) vs scene-specific (оригінальна спека) — задокументована розбіжність
6. **Природні викиди**: ~2% за 3σ динамічно — точна кількість НЕ перевірена (залежить від random draw за seed 42; тест перевіряє діапазон 0–5)
7. **Немає ретренування**: Модель навчена один раз на 94-місячній історії; 14-місячний прогноз використовує лише рекурсивні фічі

---

## Авторство

| Роль | Агент |
|------|-------|
| **Project Owner** | Igor DS |
| **Coordinator / Architect** | ChatGPT |
| **Primary Executor** | Claude Code CLI |
| **Reserve Reviewer** | Codex CLI |

Вигаданих імен авторів не використовується.

---

## Ліцензія

Метадані ліцензії: MIT (`pyproject.toml`).
Окремий файл `LICENSE` у репозиторії відсутній.

---