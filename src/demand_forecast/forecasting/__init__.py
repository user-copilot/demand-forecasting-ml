"""
Forecasting package for demand forecasting.

Exports final forecasting functionality.
"""

from demand_forecast.forecasting.predict import (
    ForecastResult,
    aggregate_annual,
    aggregate_quarterly,
    format_forecast_output,
    generate_monthly_forecast,
    run_final_forecast,
    train_on_full_history,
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
