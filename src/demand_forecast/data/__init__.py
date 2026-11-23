"""
Data package for demand forecasting.

Exports data generation and feature engineering functionality.
"""

from demand_forecast.data.generate import (
    generate_clean_data,
    generate_and_save_data,
    GenerationMetadata,
)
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

__all__ = [
    "generate_clean_data",
    "generate_and_save_data",
    "GenerationMetadata",
    "FeatureSet",
    "prepare_features",
    "prepare_future_features",
    "create_lagged_features",
    "create_rolling_features",
    "create_calendar_features",
    "create_promotion_features",
    "create_working_day_features",
    "create_trend_phase_features",
]