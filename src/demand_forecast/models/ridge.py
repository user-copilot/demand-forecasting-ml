"""
Ridge Regression model with StandardScaler pipeline.

Implements Ridge regression for time series forecasting using scikit-learn Pipeline.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from demand_forecast.config import config
from demand_forecast.data.features import prepare_future_features


class RidgeForecaster:
    """
    Ridge Regression forecaster with built-in scaling and cross-validated alpha.

    Uses RidgeCV with internal CV for alpha selection, wrapped in a Pipeline
    with StandardScaler to ensure proper scaling within each validation fold.
    """

    def __init__(
        self,
        alphas: Optional[list[float]] = None,
        cv: int = 5,
        random_state: int = 42,
    ):
        """
        Initialize Ridge forecaster.

        Args:
            alphas: List of alpha values to try. Defaults to config.
            cv: Cross-validation folds for alpha selection.
            random_state: Random state for reproducibility.
        """
        if alphas is None:
            alphas = config.models.ridge_alphas

        self.alphas = alphas
        self.cv = cv
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.is_fitted = False
        self.feature_names: Optional[list[str]] = None

    def _create_pipeline(self) -> Pipeline:
        """Create the Ridge pipeline with StandardScaler."""
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ridge",
                    RidgeCV(
                        alphas=self.alphas,
                        cv=self.cv,
                        scoring="neg_mean_absolute_error",
                    ),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeForecaster":
        """
        Fit the Ridge model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Self for chaining.
        """
        self.feature_names = list(X.columns)
        self.pipeline = self._create_pipeline()
        self.pipeline.fit(X, y)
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

        return self.pipeline.predict(X)

    def get_best_alpha(self) -> float:
        """Get the best alpha selected by CV."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        return float(self.pipeline.named_steps["ridge"].alpha_)

    def get_coefficients(self) -> pd.Series:
        """Get model coefficients (on scaled features)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        coef = self.pipeline.named_steps["ridge"].coef_
        return pd.Series(coef, index=self.feature_names)

    def get_feature_importance(self) -> pd.Series:
        """Get absolute coefficient values as feature importance."""
        coef = self.get_coefficients()
        return coef.abs().sort_values(ascending=False)

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Recursively predict multiple steps using supplied future driver rows.

        Args:
            horizon: Number of steps to predict
            history_df: Historical data with target values
            target_col: Target column name
            future_df: Future rows containing known calendar and business drivers.
                       Target values are ignored and never used as features.

        Returns:
            Array of predictions for each step.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        if future_df is None:
            raise ValueError("future_df is required for recursive forecasting")
        if horizon < 1 or horizon > len(future_df):
            raise ValueError("Forecast horizon must fit within available future rows")

        predictions = []
        current_history = history_df.copy()

        for step in range(horizon):
            future_row = future_df.iloc[[step]].copy()
            future_row[target_col] = np.nan
            future_row["is_historical"] = 0
            future_row["is_forecast"] = 1

            future_features, _ = prepare_future_features(
                current_history, future_row, target_col
            )
            next_pred = float(self.predict(future_features)[0])
            predictions.append(next_pred)

            history_row = future_row.copy()
            history_row[target_col] = next_pred
            history_row["is_historical"] = 1
            history_row["is_forecast"] = 0
            current_history = pd.concat(
                [current_history, history_row], ignore_index=True
            )

        return np.array(predictions)