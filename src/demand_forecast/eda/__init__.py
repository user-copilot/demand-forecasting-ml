"""
EDA (Exploratory Data Analysis) module for Demand Forecasting project.

Provides analytical functions for the 7-section EDA:
1. Dataset Overview
2. Revenue Analysis
3. Seasonality Analysis
4. Business Drivers Analysis
5. Data Quality Analysis
6. Correlation Analysis
7. EDA Conclusions
"""

from demand_forecast.eda.conclusions import (
    data_quality_conclusions,
    eda_summary_report,
    feature_candidates,
    modeling_readiness_assessment,
)
from demand_forecast.eda.correlation import (
    descriptive_correlations,
    lag_correlation_analysis,
    predictive_feature_correlations,
    variable_availability_table,
)
from demand_forecast.eda.drivers import (
    driver_availability_classification,
    gross_margin_profile_analysis,
    marketing_budget_trajectory,
    promotion_effect_summary,
    working_day_regime_comparison,
)
from demand_forecast.eda.overview import (
    column_dtypes_summary,
    dataset_shape_summary,
    duplicate_audit,
    historical_forecast_split_summary,
    load_datasets,
    missing_value_audit,
)
from demand_forecast.eda.quality import (
    anomaly_impact_analysis,
    artificial_defect_audit,
    natural_outlier_summary,
    natural_vs_artificial_separation,
)
from demand_forecast.eda.revenue import (
    component_decomposition,
    revenue_by_year,
    revenue_descriptive_stats,
    trend_phase_summary,
)
from demand_forecast.eda.seasonality import (
    monthly_averages_with_counts,
    monthly_seasonal_profile,
    seasonal_component_validation,
    seasonal_deviation_analysis,
)

__all__ = [
    # overview
    "load_datasets",
    "dataset_shape_summary",
    "column_dtypes_summary",
    "missing_value_audit",
    "duplicate_audit",
    "historical_forecast_split_summary",
    # revenue
    "revenue_descriptive_stats",
    "component_decomposition",
    "trend_phase_summary",
    "revenue_by_year",
    # seasonality
    "monthly_seasonal_profile",
    "seasonal_component_validation",
    "monthly_averages_with_counts",
    "seasonal_deviation_analysis",
    # drivers
    "marketing_budget_trajectory",
    "promotion_effect_summary",
    "working_day_regime_comparison",
    "gross_margin_profile_analysis",
    "driver_availability_classification",
    # quality
    "natural_outlier_summary",
    "artificial_defect_audit",
    "anomaly_impact_analysis",
    "natural_vs_artificial_separation",
    # correlation
    "descriptive_correlations",
    "predictive_feature_correlations",
    "variable_availability_table",
    "lag_correlation_analysis",
    # conclusions
    "feature_candidates",
    "data_quality_conclusions",
    "modeling_readiness_assessment",
    "eda_summary_report",
]
