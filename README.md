# Demand Forecasting for a $20M Manufacturer

A complete, reproducible machine learning portfolio project demonstrating end-to-end demand forecasting using Python and scikit-learn.

## Project Overview

This project builds a demand forecasting pipeline for a synthetic $20M manufacturing business using monthly data from 2022–2025. It demonstrates production-ready ML practices including:

- **Synthetic data generation** with realistic patterns (seasonality, trend, promotions, marketing effects)
- **Data preprocessing** handling duplicates, missing values, and outliers
- **Exploratory Data Analysis** with comprehensive visualizations
- **Feature engineering** including YoY changes, marketing budget, promotion calendar, and working days
- **Multiple modeling approaches**: baseline, Ridge Regression, GradientBoostingRegressor, ensemble
- **Time-series validation** using rolling-origin backtesting
- **12-month forecasting** with conformal prediction uncertainty intervals
- **What-if scenario analysis** for business decision support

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

## Data Generation

All data is **synthetic and reproducible** using fixed random seeds. The generator creates monthly demand data with:

- Seasonal patterns (annual, quarterly)
- Long-term trend
- Promotion effects
- Marketing budget impact
- Working day adjustments
- Realistic noise and outliers

## Reproducibility

- All random seeds are fixed in `src/demand_forecast/config.py`
- Dependencies locked in `uv.lock`
- Python version pinned in `.python-version`
- Synthetic data generation is deterministic

## License

MIT License - see LICENSE file for details.

---

*This is a portfolio demonstration project. All data is synthetic. No real client data is used.*