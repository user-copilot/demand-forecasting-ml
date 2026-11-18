"""
Configuration dataclasses for the Demand Forecasting project.

All settings use fixed random seeds for full reproducibility.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class DataConfig:
    """Configuration for synthetic data generation."""
    # Date range
    start_date: str = "2022-01-01"
    end_date: str = "2025-12-31"
    freq: str = "MS"  # Month start frequency

    # Base demand parameters
    base_demand: float = 1_600_000  # ~$20M/year / 12 months
    trend_per_month: float = 5_000  # Monthly growth

    # Seasonality
    seasonal_amplitude: float = 200_000
    seasonal_period: int = 12

    # Promotion effects
    promo_months: List[int] = field(default_factory=lambda: [3, 6, 9, 11])  # Mar, Jun, Sep, Nov
    promo_lift_pct: float = 0.15  # 15% lift during promotions

    # Marketing budget
    base_marketing: float = 100_000
    marketing_trend: float = 2_000
    marketing_elasticity: float = 0.3  # Demand response to marketing

    # Working days effect
    working_day_elasticity: float = 0.02

    # Noise and outliers
    noise_std: float = 50_000
    outlier_prob: float = 0.02
    outlier_magnitude: float = 3.0  # Multiplier for outliers

    # Data quality issues (for preprocessing demo)
    duplicate_prob: float = 0.01
    missing_prob: float = 0.02

    # Reproducibility
    random_seed: int = 42


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature engineering."""
    # Lag features
    lags: List[int] = field(default_factory=lambda: [1, 2, 3, 6, 12])

    # Rolling window features
    rolling_windows: List[int] = field(default_factory=lambda: [3, 6, 12])
    rolling_functions: List[str] = field(default_factory=lambda: ["mean", "std", "min", "max"])

    # Date features
    date_features: List[str] = field(default_factory=lambda: [
        "month", "quarter", "year", "is_quarter_end", "is_year_end",
        "days_in_month", "working_days"
    ])

    # Year-over-year features
    yoy_lags: List[int] = field(default_factory=lambda: [12])

    # Promotion features
    promo_features: List[str] = field(default_factory=lambda: [
        "is_promo_month", "promo_lag_1", "promo_lag_2", "promo_lead_1"
    ])

    # Marketing features
    marketing_features: List[str] = field(default_factory=lambda: [
        "marketing_spend", "marketing_lag_1", "marketing_rolling_3_mean"
    ])


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for model training."""
    # Random state for all models
    random_state: int = 42

    # Ridge Regression
    ridge_alphas: List[float] = field(default_factory=lambda: [0.1, 1.0, 10.0, 100.0])

    # Gradient Boosting
    gb_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "subsample": 0.8,
        "random_state": 42,
    })

    # Ensemble weights (will be optimized)
    ensemble_weights: Optional[List[float]] = None


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for time-series validation."""
    # Rolling-origin backtesting
    n_splits: int = 5
    test_size: int = 12  # 12 months per test fold
    gap: int = 0  # No gap between train and test
    initial_train_size: Optional[int] = None  # Auto: use all available before first test

    # Metrics
    metrics: List[str] = field(default_factory=lambda: ["mae", "rmse", "mape", "smape"])


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for forecasting and uncertainty."""
    # Forecast horizon
    horizon_months: int = 12

    # Conformal prediction
    conformal_alpha: float = 0.1  # 90% prediction intervals
    conformal_method: str = "split"  # "split" or "cv+"

    # Future assumptions (what-if scenarios)
    future_marketing_growth: float = 0.02  # 2% monthly marketing growth
    future_promo_schedule: List[int] = field(default_factory=lambda: [1, 4, 7, 10])  # Jan, Apr, Jul, Oct

    # Scenario definitions
    scenarios: dict = field(default_factory=lambda: {
        "baseline": {"marketing_multiplier": 1.0, "promo_multiplier": 1.0},
        "high_marketing": {"marketing_multiplier": 1.5, "promo_multiplier": 1.0},
        "high_promo": {"marketing_multiplier": 1.0, "promo_multiplier": 1.5},
        "conservative": {"marketing_multiplier": 0.8, "promo_multiplier": 0.8},
    })


@dataclass(frozen=True)
class PathConfig:
    """Configuration for file paths."""
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent)
    data_raw: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent / "data" / "raw")
    data_processed: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent / "data" / "processed")
    reports: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent / "reports")
    figures: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent / "reports" / "figures")
    models: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent.parent / "models")

    def __post_init__(self):
        # Ensure directories exist
        for path in [self.data_raw, self.data_processed, self.reports, self.figures, self.models]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    """Main configuration aggregator."""
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Global settings
    random_seed: int = 42
    target_column: str = "demand"
    date_column: str = "date"


# Global config instance
config = Config()