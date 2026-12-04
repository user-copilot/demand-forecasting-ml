"""
Baseline forecasting models.

Implements Naive and Seasonal Naive baselines for time series forecasting.
"""

from typing import Optional

import numpy as np
import pandas as pd

from demand_forecast.config import config


class NaiveForecaster:
    """
    Naive forecast: predicts the last observed value for all horizons.
    """

    def __init__(self):
        self.last_value: Optional[float] = None
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NaiveForecaster":
        """Store the last observed value."""
        self.last_value = float(y.iloc[-1])
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict constant value for all horizons."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return np.full(len(X), self.last_value)

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Recursive prediction for multi-step (same as direct for naive).
        """
        return np.full(horizon, self.last_value)


class SeasonalNaiveForecaster:
    """
    Seasonal Naive forecast: predicts the value from the same season last year.

    For monthly data with yearly seasonality, uses lag-12.
    """

    def __init__(self, seasonality: int = 12):
        self.seasonality = seasonality
        self.seasonal_values: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveForecaster":
        """Store the last seasonal cycle values."""
        if len(y) < self.seasonality:
            raise ValueError(f"Need at least {self.seasonality} observations for seasonal naive")
        self.seasonal_values = y.iloc[-self.seasonality:].values.astype(float)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict by cycling through the last seasonal values.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        horizon = len(X)
        # Cycle through seasonal values
        n_cycles = int(np.ceil(horizon / self.seasonality))
        predictions = np.tile(self.seasonal_values, n_cycles)[:horizon]
        return predictions

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Recursive prediction - same as direct for seasonal naive.
        """
        n_cycles = int(np.ceil(horizon / self.seasonality))
        predictions = np.tile(self.seasonal_values, n_cycles)[:horizon]
        return predictions


class LinearTrendForecaster:
    """
    Linear trend baseline: fits OLS on time index and extrapolates.

    Included for completeness but not in the 4-model spec.
    """

    def __init__(self):
        self.slope: Optional[float] = None
        self.intercept: Optional[float] = None
        self.is_fitted = False

    def fit(self, y: pd.Series) -> "LinearTrendForecaster":
        """Fit linear trend using OLS."""
        n = len(y)
        t = np.arange(n)
        # OLS: slope = cov(t,y)/var(t), intercept = mean(y) - slope*mean(t)
        t_mean = t.mean()
        y_mean = y.mean()
        self.slope = float(np.sum((t - t_mean) * (y - y_mean)) / np.sum((t - t_mean) ** 2))
        self.intercept = float(y_mean - self.slope * t_mean)
        self.is_fitted = True
        return self

    def predict(self, horizon: int, start_t: Optional[int] = None) -> np.ndarray:
        """Predict linear trend forward."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if start_t is None:
            # Continue from end of training
            start_t = len(np.arange(0))  # Will be overridden by caller
            # Actually we need the length of training data
            raise ValueError("start_t must be provided")

        t_future = np.arange(start_t, start_t + horizon)
        return self.intercept + self.slope * t_future