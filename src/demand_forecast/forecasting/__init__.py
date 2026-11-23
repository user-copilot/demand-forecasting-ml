"""
Forecasting package for demand forecasting.

Exports final forecasting functionality.
"""

from demand_forecast.forecasting.predict import (
    ForecastResult,
    run_final_forecast,
    format_forecast_output,
    train_on_full_history,
    generate_monthly_forecast,
    aggregate_quarterly,
    aggregate_annual,
)

__all__ = [
    "ForecastResult",
    "run_final_forecast",
    "format_forecast_output",
    "train_on_full_history",
    "generate_monthly_forecast",
    "aggregate_quarterly",
    "aggregate_annual",
]