"""
Gradient Boosting Regressor model for demand forecasting.

Uses scikit-learn's GradientBoostingRegressor with configured parameters.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from demand_forecast.config import config
from demand_forecast.data.features import prepare_future_features


class GBForecaster:
    """
    Gradient Boosting Regressor for time series forecasting.

    Uses configured parameters from config. No internal scaling needed
    as tree-based models are scale-invariant.
    """

    def __init__(
        self,
        params: Optional[dict] = None,
        random_state: int = 42,
    ):
        """
        Initialize Gradient Boosting forecaster.

        Args:
            params: Model parameters. Defaults to config.
            random_state: Random state for reproducibility.
        """
        if params is None:
            params = config.models.gb_params.copy()
        else:
            params = params.copy()

        params.setdefault("random_state", random_state)

        self.params = params
        self.model: Optional[GradientBoostingRegressor] = None
        self.is_fitted = False
        self.feature_names: Optional[list[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBForecaster":
        """
        Fit the Gradient Boosting model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Self for chaining.
        """
        self.feature_names = list(X.columns)
        self.model = GradientBoostingRegressor(**self.params)
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix for prediction

        Returns:
            Predicted values.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Ensure columns match training
        if self.feature_names is not None:
            X = X.reindex(columns=self.feature_names, fill_value=0)

        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance from the fitted model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        importance = self.model.feature_importances_
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)

    def get_params(self) -> dict:
        """Get model parameters."""
        return self.params.copy()

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
    ) -> np.ndarray:
        """
        Recursively predict multiple steps ahead.

        Args:
            horizon: Number of steps to predict
            history_df: Historical data with target values, including
                       enough history for lagged/rolling features
            target_col: Target column name

        Returns:
            Array of predictions for each step.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        predictions = []
        current_history = history_df.copy()

        for _ in range(horizon):
            # Prepare features for next single step
            last_date = current_history["date"].max()
            next_date = last_date + pd.DateOffset(months=1)

            # Create a future row with deterministic components
            future_row = current_history.iloc[[-1]].copy()
            future_row["date"] = next_date
            future_row[target_col] = np.nan
            future_row["is_historical"] = 0
            future_row["is_forecast"] = 1

            # Prepare features for this single future step
            future_features, _ = prepare_future_features(
                current_history, future_row, target_col
            )

            # Predict next step
            next_pred = self.predict(future_features)
            predictions.append(next_pred[0])

            # Append prediction to history for next iteration
            new_row = future_row.copy()
            new_row[target_col] = next_pred[0]
            new_row["is_historical"] = 1
            current_history = pd.concat([current_history, new_row], ignore_index=True)

        return np.array(predictions)