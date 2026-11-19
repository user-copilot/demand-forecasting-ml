"""
Configuration dataclasses for the Demand Forecasting project.

All settings use fixed random seeds for full reproducibility.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """Configuration for synthetic data generation."""

    # ============================================================
    # DATE RANGES (APPROVED)
    # ============================================================
    # Historical: January 2019 – October 2026 (94 months)
    # Forecast:   November 2026 – December 2027 (14 months)
    # Reference:  January 2022 = t=0
    # Total generated: 108 months (Jan 2019 – Dec 2027)
    # ============================================================
    historical_start_date: str = "2019-01-01"
    historical_end_date: str = "2026-10-01"
    forecast_start_date: str = "2026-11-01"
    forecast_end_date: str = "2027-12-01"
    reference_date: str = "2022-01-01"  # t=0 anchor

    # Legacy compatibility
    start_date: str = "2019-01-01"
    end_date: str = "2027-12-01"
    freq: str = "MS"

    # ============================================================
    # BASE REVENUE AT REFERENCE (t=0, Jan 2022)
    # ============================================================
    base_revenue_at_reference: float = 1_600_000

    # ============================================================
    # PIECEWISE TREND — EXACT APPROVED BOUNDARIES & SLOPES
    # ============================================================
    # Phase 1: Growth     Jan 2019 – Jan 2022  (37 months)  slope = +5,000
    # Phase 2: Decline    Feb 2022 – Sep 2024  (32 months)  slope = -17,500
    # Phase 3: Recovery   Oct 2024 – Oct 2026  (25 months)  slope = +16,000
    # Phase 4: Forecast   Nov 2026 – Dec 2027  (14 months)  slope = +5,000
    #
    # REQUIRED REFERENCE VALUES (for verification):
    # Jan 2019:  $1,420,000
    # Jan 2022:  $1,600,000  (t=0)
    # Sep 2024:  $1,040,000
    # Oct 2026:  $1,440,000
    # Dec 2027:  $1,510,000
    # ============================================================
    trend_phases: list[dict] = field(
        default_factory=lambda: [
            {"name": "growth", "start": "2019-01", "end": "2022-01", "slope": 5_000},
            {"name": "decline", "start": "2022-02", "end": "2024-09", "slope": -17_500},
            {"name": "recovery", "start": "2024-10", "end": "2026-10", "slope": 16_000},
            {"name": "forecast", "start": "2026-11", "end": "2027-12", "slope": 5_000},
        ]
    )

    # ============================================================
    # EXPLICIT SEASONAL PROFILE — APPROVED 12 VALUES (ZERO-SUM)
    # ============================================================
    # Sum = -100000 -100000 -50000 -25000 +0 +75000 +150000 +75000 +0 -50000 -125000 +150000 = 0
    # ============================================================
    seasonal_adjustments: dict[int, float] = field(
        default_factory=lambda: {
            1: -100_000,  # January
            2: -100_000,  # February
            3: -50_000,  # March
            4: -25_000,  # April
            5: 0,  # May
            6: 75_000,  # June
            7: 150_000,  # July
            8: 75_000,  # August
            9: 0,  # September
            10: -50_000,  # October
            11: -125_000,  # November
            12: 150_000,  # December
        }
    )

    # ============================================================
    # GROSS-MARGIN TRAJECTORY — MONTHLY PROFILE (REPEATS ANNUALLY)
    # ============================================================
    # Used for gross profit and ROMI calculations ONLY.
    # Does NOT enter revenue-generation formula.
    # ============================================================
    gross_margin_profile: dict[int, float] = field(
        default_factory=lambda: {
            1: 0.3500,  # January
            2: 0.3500,  # February
            3: 0.3600,  # March
            4: 0.3700,  # April
            5: 0.3800,  # May
            6: 0.3900,  # June
            7: 0.4000,  # July
            8: 0.3917,  # August
            9: 0.3833,  # September
            10: 0.3750,  # October
            11: 0.3667,  # November
            12: 0.3583,  # December
        }
    )

    # ============================================================
    # PROMOTION — APPROVED SCHEDULE
    # ============================================================
    promo_months: list[int] = field(default_factory=lambda: [3, 6, 9, 11])  # Mar, Jun, Sep, Nov
    promo_lift_pct: float = 0.15  # 15% of baseline trend

    # ============================================================
    # MARKETING BUDGET — DETERMINISTIC PIECEWISE (NO NOISE)
    # ============================================================
    # Approved piecewise trajectory with reference values.
    # NO random noise added.
    # ============================================================
    marketing_phases: list[dict] = field(
        default_factory=lambda: [
            {
                "name": "phase1",
                "start": "2019-01",
                "end": "2021-12",
                "base": 80_000,
                "trend": 1_500,
            },
            {
                "name": "phase2",
                "start": "2022-01",
                "end": "2022-09",
                "base": 120_000,
                "trend": -2_000,
            },
            {
                "name": "phase3",
                "start": "2022-10",
                "end": "2024-09",
                "base": 100_000,
                "trend": 1_000,
            },
            {
                "name": "phase4",
                "start": "2024-10",
                "end": "2026-10",
                "base": 130_000,
                "trend": 2_000,
            },
            {
                "name": "phase5",
                "start": "2026-11",
                "end": "2027-12",
                "base": 160_000,
                "trend": 2_500,
            },
        ]
    )

    # ROAS (Return on Ad Spend)
    base_roas: float = 2.0
    roas_scenarios: list[float] = field(default_factory=lambda: [1.8, 2.0, 2.2])

    # COGS ratio for ROMI (kept for reference; gross_margin_profile used instead)
    cogs_ratio: float = 0.6

    # ============================================================
    # UKRAINIAN CALENDAR — APPROVED RULES
    # ============================================================
    use_ukrainian_calendar: bool = True
    wartime_start: str = "2022-02-24"
    # Pre-war: Mon-Fri EXCLUDING official fixed + movable UA holidays
    # Wartime: Mon-Fri WITHOUT excluding holidays
    # NO curfew adjustment, NO weekend holiday transfer
    # Reference working days: 21.67
    reference_working_days: float = 21.67
    working_day_elasticity: float = 0.02

    # Official Ukrainian fixed holidays (pre-war exclusion)
    # Weekend treatment (MODELING ASSUMPTION):
    # A public holiday falling on Saturday or Sunday does not reduce the working-day count
    # and is not transferred to another weekday.
    # This is a modeling assumption, not a complete reconstruction of historical Ukrainian labor law.
    ukrainian_fixed_holidays: dict[int, list[int]] = field(
        default_factory=lambda: {
            1: [1, 7],  # New Year, Orthodox Christmas
            3: [8],  # International Women's Day
            5: [1, 9],  # Labor Day, Victory Day
            6: [28],  # Constitution Day
            7: [15],  # Statehood Day
            8: [24],  # Independence Day
            10: [14],  # Defenders Day
            12: [25],  # Catholic Christmas
        }
    )
    # Movable: Orthodox Easter, Pentecost (computed per year, pre-war exclusion)

    # ============================================================
    # NOISE & NATURAL OUTLIERS — APPROVED
    # ============================================================
    noise_std: float = 50_000
    outlier_prob: float = 0.02  # 2% independent monthly
    outlier_magnitude: float = 3.0  # ±3 × current month's noise_std (DYNAMIC)

    # ============================================================
    # ARTIFICIAL DATA-QUALITY DEFECTS — CORRUPTED DATASET ONLY
    # ============================================================
    # Clean data retains natural outliers only.
    # Corrupted dataset adds (deterministic selection documented in code):
    #   1. Two duplicate rows (exact copies at documented indices)
    #   2. Three missing marketing_budget values (documented indices)
    #   3. One injected anomalous total_revenue value (documented index, direction, magnitude)
    # ============================================================

    # Reproducibility
    random_seed: int = 42


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature engineering."""

    # Lag features
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6, 12])

    # Rolling window features
    rolling_windows: list[int] = field(default_factory=lambda: [3, 6, 12])
    rolling_functions: list[str] = field(default_factory=lambda: ["mean", "std", "min", "max"])

    # Date features
    date_features: list[str] = field(
        default_factory=lambda: [
            "month",
            "quarter",
            "year",
            "is_quarter_end",
            "is_year_end",
            "days_in_month",
            "working_days",
        ]
    )

    # Year-over-year features
    yoy_lags: list[int] = field(default_factory=lambda: [12])

    # Promotion features
    promo_features: list[str] = field(
        default_factory=lambda: ["is_promo_month", "promo_lag_1", "promo_lag_2", "promo_lead_1"]
    )

    # Marketing features
    marketing_features: list[str] = field(
        default_factory=lambda: ["marketing_spend", "marketing_lag_1", "marketing_rolling_3_mean"]
    )

    # Phase 2: Revenue/ROAS/ROMI features
    revenue_features: list[str] = field(
        default_factory=lambda: [
            "total_revenue",
            "gross_profit",
            "roas",
            "romi",
            "marketing_efficiency",
            "roas_lag_1",
            "roas_rolling_3_mean",
            "roas_yoy",
        ]
    )

    # Phase 2: Ukrainian calendar features
    calendar_features: list[str] = field(
        default_factory=lambda: ["working_days_ua", "is_wartime", "holiday_count"]
    )

    # Phase 2: Trend phase indicator
    trend_phase_features: list[str] = field(
        default_factory=lambda: ["trend_phase", "months_in_phase", "phase_progress"]
    )

    # Gross margin (for profit-based metrics)
    margin_features: list[str] = field(
        default_factory=lambda: ["gross_margin", "gross_profit", "profit_margin"]
    )


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for model training."""

    # Random state for all models
    random_state: int = 42

    # Ridge Regression
    ridge_alphas: list[float] = field(default_factory=lambda: [0.1, 1.0, 10.0, 100.0])

    # Gradient Boosting
    gb_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_samples_split": 5,
            "min_samples_leaf": 3,
            "subsample": 0.8,
            "random_state": 42,
        }
    )

    # Ensemble weights (will be optimized)
    ensemble_weights: list[float] | None = None


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for time-series validation."""

    # Rolling-origin backtesting
    n_splits: int = 5
    test_size: int = 12
    gap: int = 0
    initial_train_size: int = 48

    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse", "mape", "smape", "mase"])


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for forecasting and uncertainty."""

    # Forecast horizon
    horizon_months: int = 14  # Nov 2026 – Dec 2027

    # Conformal prediction
    conformal_alpha: float = 0.1  # 90% prediction intervals
    conformal_method: str = "split"  # "split" or "cv+"

    # Future assumptions (what-if scenarios)
    future_marketing_growth: float = 0.02
    future_promo_schedule: list[int] = field(default_factory=lambda: [3, 6, 9, 11])

    # Scenario definitions
    scenarios: dict = field(
        default_factory=lambda: {
            "baseline": {"marketing_multiplier": 1.0, "promo_multiplier": 1.0, "roas": 2.0},
            "high_marketing": {"marketing_multiplier": 1.5, "promo_multiplier": 1.0, "roas": 2.0},
            "high_promo": {"marketing_multiplier": 1.0, "promo_multiplier": 1.5, "roas": 2.0},
            "conservative": {"marketing_multiplier": 0.8, "promo_multiplier": 0.8, "roas": 2.0},
            "roas_low": {"marketing_multiplier": 1.0, "promo_multiplier": 1.0, "roas": 1.8},
            "roas_high": {"marketing_multiplier": 1.0, "promo_multiplier": 1.0, "roas": 2.2},
        }
    )


@dataclass(frozen=True)
class PathConfig:
    """Configuration for file paths."""

    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent)
    data_raw: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "data" / "raw"
    )
    data_processed: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "data" / "processed"
    )
    reports: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "reports")
    figures: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "reports" / "figures"
    )
    models: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "models")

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
    target_column: str = "total_revenue"
    date_column: str = "date"


# Global config instance
config = Config()
