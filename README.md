# Demand Forecasting for a $20M Manufacturer

A complete, reproducible machine learning portfolio project demonstrating end-to-end demand forecasting using Python and scikit-learn.

## Project Overview

This project builds a demand forecasting pipeline for a **synthetic** $20M manufacturing business using monthly data from 2022–2025. It demonstrates production-ready ML practices including:

- **Synthetic data generation** with realistic patterns (seasonality, trend, promotions, marketing effects)
- **Data preprocessing** handling duplicates, missing values, and outliers
- **Exploratory Data Analysis** with comprehensive visualizations
- **Feature engineering** including YoY changes, marketing budget, promotion calendar, and working days
- **Multiple modeling approaches**: baseline, Ridge Regression, GradientBoostingRegressor, ensemble
- **Time-series validation** using rolling-origin backtesting
- **12-month forecasting** with conformal prediction uncertainty intervals
- **What-if scenario analysis** for business decision support

> **Important**: This is a **portfolio demonstration project**. All data is **synthetic** and generated from code. No real client data is used. The business scenario, parameters, and generated values are entirely artificial.

## Synthetic Business Scenario

A hypothetical manufacturer with approximately $20 million in annual sales (≈$1.67M/month average). The synthetic data represents monthly sales demand influenced by:

- **Underlying growth trend** (market expansion, new customers)
- **Annual seasonality** (summer peak, holiday peak)
- **Promotional campaigns** (quarterly + Black Friday)
- **Marketing budget** (digital/traditional advertising spend)
- **Working day variation** (more business days = more sales)
- **Random noise** (unexplained month-to-month variation)

## Data Generation Methodology

### Period & Observations
- **Historical period**: January 2022 through December 2025
- **Frequency**: Monthly (month-start, `MS` frequency)
- **Total observations**: 48 monthly records (4 years × 12 months)
- **Date range**: 2022-01-01 to 2025-12-01

### Sales Components (Additive Model)

Sales are generated as the sum of six independent components:

```
sales = trend + seasonal + promo_effect + marketing_effect + working_day_effect + noise
```

| Component | Formula | Parameters |
|-----------|---------|------------|
| **Trend** | `base_demand + trend_per_month × t` | base_demand = $1,600,000<br>trend_per_month = $5,000 |
| **Seasonality** | `amplitude × sin(2π × (month-1)/12 - π/2)` | amplitude = $200,000<br>period = 12 months |
| **Promotion** | `trend × lift_pct × indicator` | lift_pct = 15%<br>months: Mar, Jun, Sep, Nov |
| **Marketing** | `marketing_budget × response_coefficient` | response_coefficient = 0.3 |
| **Working Days** | `trend × elasticity × (wd - avg_wd)/avg_wd` | elasticity = 2% |
| **Noise** | `Normal(0, σ)` | σ = $50,000 |

### Promotion Calendar
- **Fixed months**: March, June, September, November (indices 3, 6, 9, 11)
- **Effect**: 15% multiplicative lift on the trend component during promo months
- **No random variation** in promotion timing (deterministic calendar)

### Marketing Budget
- **Base**: $100,000/month (January 2022)
- **Trend**: +$2,000/month linear growth
- **Noise**: Gaussian noise with σ = 5% of base (~$5,000)
- **Floor**: Minimum $1,000/month
- **Effect on sales**: `marketing_budget × 0.3` (additive linear response)

> **Note on terminology**: The parameter `marketing_response_coefficient = 0.3` is an **additive linear response coefficient** (dollars of sales per dollar of marketing), not a percentage elasticity (%Δsales / %Δmarketing). $1 of marketing spend generates $0.30 of additional sales.

### Working Days
- Calculated per month as Monday–Friday business days
- Range: 20–23 days per month
- Effect: 2% of trend per working day deviation from annual average

### Random Noise
- Independent Gaussian noise per month: `Normal(0, $50,000)`
- Ensures sales are not a deterministic function of inputs
- Sales floor: 10% of base demand ($160,000)

### Artificial Data Quality Issues (Optional)

A separate "dirty" dataset can be generated with controlled issues:
1. **1 duplicate row** (exact copy of a random existing row)
2. **2 missing `marketing_budget` values** (set to `NaN` at random indices)
3. **1 sales outlier** (±$150,000 = 3× noise σ, added to original value at random index)

> The clean dataset is **always preserved unchanged**. Quality issues are only added to a copy when explicitly requested.

### Reproducibility
- **Fixed random seed**: 42 (configurable in `config.py`)
- **All random operations** use NumPy's seeded RNG
- **Separate seed** for quality issues (seed + 1)
- **Dependencies locked** in `uv.lock`
- **Python version pinned** in `.python-version`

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

### Running the Pipeline

```bash
# Run full pipeline (generates data, trains models, produces forecasts)
uv run python run_pipeline.py

# Or run individual steps:
uv run python -m demand_forecast.data.generate
uv run python -m demand_forecast.models.baseline
uv run python -m demand_forecast.validation.backtest
uv run python -m demand_forecast.forecasting.predict
```

### Generate Synthetic Data

```bash
# Generate clean data only
uv run python -m demand_forecast.data.generate

# Generate both clean and dirty datasets
uv run python -c "from demand_forecast.data.generate import generate_and_save_data; from demand_forecast.config import config; from pathlib import Path; generate_and_save_data(Path(config.paths.data_raw), include_quality_issues=True)"
```

### Notebooks

Open Jupyter Lab to explore the analysis notebooks:

```bash
uv run jupyter lab
```

Notebooks:
1. `notebooks/01_eda.ipynb` - Exploratory Data Analysis
2. `notebooks/02_modeling.ipynb` - Model training and comparison
3. `notebooks/03_backtesting.ipynb` - Rolling-origin validation
4. `notebooks/04_forecasting_scenarios.ipynb` - Forecasts and what-if analysis

## Project Structure

```
demand_forecasting_ml/
├── data/
│   ├── raw/                 # Generated synthetic data (gitignored)
│   └── processed/           # Cleaned features (gitignored)
├── notebooks/               # Analysis notebooks
├── src/
│   └── demand_forecast/     # Main package
│       ├── config.py        # Configuration dataclasses
│       ├── data/            # Data generation & preprocessing
│       ├── models/          # Model implementations
│       ├── validation/      # Time-series backtesting
│       ├── forecasting/     # Forecasting & scenarios
│       └── utils/           # Metrics, plotting helpers
├── tests/                   # Unit tests
├── reports/figures/         # Generated plots (gitignored)
├── .github/workflows/       # CI/CD
├── pyproject.toml           # Project config & dependencies
├── uv.lock                  # Locked dependencies
├── run_pipeline.py          # End-to-end script
└── Makefile                 # Common commands
```

## Key Technical Decisions

| Aspect | Choice |
|--------|--------|
| Python | 3.13.7 |
| Package manager | uv |
| ML library | scikit-learn (built-in GradientBoostingRegressor) |
| Uncertainty quantification | Conformal Prediction |
| Configuration | Python dataclasses |
| Validation | Rolling-origin backtesting |
| CI/CD | GitHub Actions (lint + test) |

## Development

```bash
# Run tests
uv run pytest

# Run linting
uv run ruff check .
uv run ruff format .

# Run type checking (optional)
uv run mypy src/

# Run with coverage
uv run pytest --cov=src/demand_forecast
```

## Reproducibility

- All random seeds are fixed in `src/demand_forecast/config.py`
- Dependencies locked in `uv.lock`
- Python version pinned in `.python-version`
- Synthetic data generation is deterministic

## License

MIT License - see LICENSE file for details.

---

*This is a portfolio demonstration project. All data is synthetic. No real client data is used.*