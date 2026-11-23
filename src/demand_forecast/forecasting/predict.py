"""
Final forecasting module for generating 14-month forecasts.

Trains selected model on all 94 historical observations and produces
monthly, quarterly, and annual forecasts.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import FeatureSet, prepare_features, prepare_future_features


@dataclass(frozen=True)
class ForecastResult:
    """Container for forecast results."""

    model_name: str
    monthly_forecast: pd.DataFrame
    quarterly_forecast: pd.DataFrame
    annual_forecast: pd.DataFrame


def train_on_full_history(
    df_historical: pd.DataFrame,
    model_factory: Callable,
    target_col: str = "total_revenue",
) -> tuple:
    """
    Train model on all 94 historical observations.

    Args:
        df_historical: All historical data (94 months)
        model_factory: Callable returning fresh model instance
        target_col: Target column name

    Returns:
        Tuple of (fitted_model, feature_names)
    """
    features = prepare_features(df_historical, target_col)
    model = model_factory()
    model.fit(features.X, features.y)
    return model, features.feature_names


def generate_monthly_forecast(
    model,
    df_historical: pd.DataFrame,
    df_future: pd.DataFrame,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> pd.DataFrame:
    """
    Generate monthly forecasts for the future period.

    Uses recursive prediction for multi-step horizons since lagged
    features require previously predicted values.

    Args:
        model: Fitted model
        df_historical: Historical data (94 months)
        df_future: Future scenario data (14 months with deterministic components)
        feature_names: Feature names from training
        horizon: Forecast horizon (months)
        target_col: Target column name

    Returns:
        DataFrame with monthly forecasts.
    """
    # Prepare features for future period
    # Need to handle lagged features recursively
    max_lag = max(config.features.lags) if config.features.lags else 12

    # Combine historical tail with future for feature computation
    tail = df_historical.tail(max_lag).copy()
    combined = pd.concat([tail, df_future], ignore_index=True)

    # We'll build predictions iteratively
    predictions = []
    current_history = df_historical[target_col].copy()

    for i in range(horizon):
        # Prepare features for step i using current history
        step_data = pd.concat(
            [df_historical.iloc[-(max_lag):], df_future.iloc[i:i+1]],
            ignore_index=True
        )

        # For lag features, we need to inject our previous predictions
        # Create a temporary series with history + predictions so far
        temp_target = current_history.copy()
        if predictions:
            temp_target = pd.concat([
                temp_target,
                pd.Series(predictions, index=range(len(temp_target), len(temp_target) + len(predictions)))
            ])

        # Replace the future portion's target with our predictions for feature computation
        step_features = prepare_features(
            pd.concat([df_historical, df_future.iloc[:i+1]], ignore_index=True),
            target_col
        )

        # Get features for the next prediction step
        X_next = step_features.X.iloc[-1:].reindex(columns=feature_names, fill_value=0)

        # Predict
        y_pred = model.predict(X_next)[0]
        predictions.append(y_pred)

        # Update current history for next iteration
        current_history = pd.concat([
            current_history,
            pd.Series([y_pred])
        ], ignore_index=True)

    # Create forecast DataFrame
    forecast_dates = df_future["date"].iloc[:horizon].values
    forecast_df = pd.DataFrame({
        "date": forecast_dates,
        "forecast": predictions,
    })

    return forecast_df


def generate_monthly_forecast_direct(
    model,
    df_historical: pd.DataFrame,
    df_future: pd.DataFrame,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> pd.DataFrame:
    """
    Generate monthly forecasts using direct prediction (all steps at once).

    Note: This assumes the model can predict all steps using features
    available at the forecast origin. For models using lagged target features,
    this requires recursive approach. This function is provided for models
    that don't use lagged target features.
    """
    # Prepare features for full future period
    future_features, future_dates = prepare_future_features(
        df_historical, df_future, target_col
    )

    # Ensure columns match training
    X_future = future_features.reindex(columns=feature_names, fill_value=0)

    # Predict all at once
    predictions = model.predict(X_future)

    forecast_df = pd.DataFrame({
        "date": future_dates.values[:horizon],
        "forecast": predictions[:horizon],
    })

    return forecast_df


def aggregate_quarterly(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts to quarterly."""
    df = monthly_forecast.copy()
    df["quarter"] = df["date"].dt.to_period("Q")
    quarterly = df.groupby("quarter")["forecast"].sum().reset_index()
    quarterly["quarter_str"] = quarterly["quarter"].astype(str)
    quarterly = quarterly[["quarter_str", "forecast"]].rename(
        columns={"quarter_str": "quarter", "forecast": "quarterly_forecast"}
    )
    return quarterly


def aggregate_annual(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts to annual."""
    df = monthly_forecast.copy()
    df["year"] = df["date"].dt.year
    annual = df.groupby("year")["forecast"].sum().reset_index()
    annual = annual.rename(columns={"year": "year", "forecast": "annual_forecast"})
    return annual


def run_final_forecast(
    df: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    target_col: str = "total_revenue",
) -> ForecastResult:
    """
    Run complete final forecasting pipeline.

    Args:
        df: Full dataset (108 months: 94 historical + 14 future)
        model_factory: Callable returning fresh model instance
        model_name: Name of the model
        target_col: Target column name

    Returns:
        ForecastResult with monthly, quarterly, annual forecasts.
    """
    # Split data
    historical = df[df["is_historical"] == 1].copy()
    future = df[df["is_forecast"] == 1].copy()

    # Train on all historical
    model, feature_names = train_on_full_history(historical, model_factory, target_col)

    # Generate monthly forecast (recursive for lagged features)
    monthly = generate_monthly_forecast(
        model, historical, future, feature_names, horizon=14, target_col=target_col
    )

    # Aggregate
    quarterly = aggregate_quarterly(monthly)
    annual = aggregate_annual(monthly)

    return ForecastResult(
        model_name=model_name,
        monthly_forecast=monthly,
        quarterly_forecast=quarterly,
        annual_forecast=annual,
    )


def format_forecast_output(forecast: ForecastResult) -> str:
    """Format forecast results for display."""
    lines = [
        f"=== {forecast.model_name} Final Forecast ===",
        "",
        "Monthly Forecast (Nov 2026 - Dec 2027):",
        forecast.monthly_forecast.to_string(index=False),
        "",
        "Quarterly Aggregates:",
        forecast.quarterly_forecast.to_string(index=False),
        "",
        "Annual Aggregates:",
        forecast.annual_forecast.to_string(index=False),
        "",
    ]
    return "\n".join(lines)