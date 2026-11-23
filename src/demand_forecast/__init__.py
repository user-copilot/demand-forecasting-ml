"""
Demand Forecasting for a $20M Manufacturer - Portfolio Project

Phase 1: Project setup and configuration
Phase 2: Synthetic data generation
Phase 3: Exploratory Data Analysis (EDA)
Phase 4: Model training and validation
Phase 5: Backtesting and forecasting (planned)
"""

# Core configuration
from demand_forecast.config import (
    Config,
    DataConfig,
    FeatureConfig,
    ForecastConfig,
    ModelConfig,
    PathConfig,
    ValidationConfig,
    config,
)

# Data generation (Phase 2)
from demand_forecast.data.generate import (
    GenerationMetadata,
    calculate_gross_profit_and_romi,
    calculate_marketing_budget,
    calculate_marketing_effect,
    calculate_piecewise_trend,
    calculate_promo_effect,
    calculate_seasonal_component,
    calculate_ukrainian_working_days,
    calculate_working_day_effect,
    generate_and_save_data,
    generate_clean_data,
    generate_noise_with_natural_outliers,
    introduce_quality_issues,
)

# Feature engineering (Phase 4)
from demand_forecast.data.features import (
    FeatureSet,
    prepare_features,
    prepare_future_features,
    create_lagged_features,
    create_rolling_features,
    create_calendar_features,
    create_promotion_features,
    create_working_day_features,
    create_trend_phase_features,
)

# EDA (Phase 3)
from demand_forecast.eda import (
    anomaly_impact_analysis,
    artificial_defect_audit,
    column_dtypes_summary,
    component_decomposition,
    data_quality_conclusions,
    dataset_shape_summary,
    # Correlation
    descriptive_correlations,
    driver_availability_classification,
    duplicate_audit,
    eda_summary_report,
    # Conclusions
    feature_candidates,
    gross_margin_profile_analysis,
    historical_forecast_split_summary,
    lag_correlation_analysis,
    # Overview
    load_datasets,
    # Drivers
    marketing_budget_trajectory,
    missing_value_audit,
    modeling_readiness_assessment,
    monthly_averages_with_counts,
    # Seasonality
    monthly_seasonal_profile,
    # Quality
    natural_outlier_summary,
    natural_vs_artificial_separation,
    predictive_feature_correlations,
    promotion_effect_summary,
    revenue_by_year,
    # Revenue
    revenue_descriptive_stats,
    seasonal_component_validation,
    seasonal_deviation_analysis,
    trend_phase_summary,
    variable_availability_table,
    working_day_regime_comparison,
)

# Models (Phase 4)
from demand_forecast.models import (
    NaiveForecaster,
    SeasonalNaiveForecaster,
    RidgeForecaster,
    GBForecaster,
)

# Validation (Phase 4)
from demand_forecast.validation import (
    ModelValidationResults,
    HorizonResults,
    ValidationWindow,
    calculate_metrics,
    run_walkforward_validation,
    evaluate_on_final_test,
)

# Forecasting (Phase 4)
from demand_forecast.forecasting import (
    ForecastResult,
    run_final_forecast,
    format_forecast_output,
    train_on_full_history,
    generate_monthly_forecast,
    aggregate_quarterly,
    aggregate_annual,
)

__version__ = "0.1.0"

__all__ = [
    # Config
    "Config",
    "DataConfig",
    "FeatureConfig",
    "ModelConfig",
    "ValidationConfig",
    "ForecastConfig",
    "PathConfig",
    "config",
    # Data generation
    "generate_clean_data",
    "introduce_quality_issues",
    "generate_and_save_data",
    "GenerationMetadata",
    "calculate_piecewise_trend",
    "calculate_seasonal_component",
    "calculate_promo_effect",
    "calculate_marketing_budget",
    "calculate_marketing_effect",
    "calculate_ukrainian_working_days",
    "calculate_working_day_effect",
    "generate_noise_with_natural_outliers",
    "calculate_gross_profit_and_romi",
    # Feature engineering
    "FeatureSet",
    "prepare_features",
    "prepare_future_features",
    "create_lagged_features",
    "create_rolling_features",
    "create_calendar_features",
    "create_promotion_features",
    "create_working_day_features",
    "create_trend_phase_features",
    # EDA
    "load_datasets",
    "dataset_shape_summary",
    "column_dtypes_summary",
    "missing_value_audit",
    "duplicate_audit",
    "historical_forecast_split_summary",
    "revenue_descriptive_stats",
    "component_decomposition",
    "trend_phase_summary",
    "revenue_by_year",
    "monthly_seasonal_profile",
    "seasonal_component_validation",
    "monthly_averages_with_counts",
    "seasonal_deviation_analysis",
    "marketing_budget_trajectory",
    "promotion_effect_summary",
    "working_day_regime_comparison",
    "gross_margin_profile_analysis",
    "driver_availability_classification",
    "natural_outlier_summary",
    "artificial_defect_audit",
    "anomaly_impact_analysis",
    "natural_vs_artificial_separation",
    "descriptive_correlations",
    "predictive_feature_correlations",
    "variable_availability_table",
    "lag_correlation_analysis",
    "feature_candidates",
    "data_quality_conclusions",
    "modeling_readiness_assessment",
    "eda_summary_report",
    # Models
    "NaiveForecaster",
    "SeasonalNaiveForecaster",
    "RidgeForecaster",
    "GBForecaster",
    # Validation
    "ModelValidationResults",
    "HorizonResults",
    "ValidationWindow",
    "calculate_metrics",
    "run_walkforward_validation",
    "evaluate_on_final_test",
    # Forecasting
    "ForecastResult",
    "run_final_forecast",
    "format_forecast_output",
    "train_on_full_history",
    "generate_monthly_forecast",
    "aggregate_quarterly",
    "aggregate_annual",
]
