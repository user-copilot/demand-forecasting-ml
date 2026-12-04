"""
Data package for demand forecasting.

Exports data generation and feature engineering functionality.
"""

from demand_forecast.data.features import (
    FeatureSet,
    create_calendar_features,
    create_lagged_features,
    create_promotion_features,
    create_rolling_features,
    create_trend_phase_features,
    create_working_day_features,
    prepare_features,
    prepare_future_features,
)
from demand_forecast.data.generate import (
    GenerationMetadata,
    generate_and_save_data,
    generate_clean_data,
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
