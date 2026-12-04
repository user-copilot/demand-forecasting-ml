"""
Walk-forward (expanding window) validation for time series forecasting.

Implements expanding-window validation with multiple forecast horizons.
For horizons > 1, uses recursive prediction to prevent leakage.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import FeatureSet, prepare_features, prepare_future_features


@dataclass(frozen=True)
class ValidationWindow:
    """Single validation window result."""

    window_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    horizon: int
    y_true: np.ndarray
    y_pred: np.ndarray


@dataclass(frozen=True)
class HorizonResults:
    """Aggregated results for a specific forecast horizon."""

    horizon: int
    windows: list[ValidationWindow]
    n_windows: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class ModelValidationResults:
    """Complete validation results for a model across all horizons."""

    model_name: str
    horizon_results: dict[int, HorizonResults]
    overall_metrics: dict[str, float]


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """
    Calculate evaluation metrics.

    Args:
        y_true: Actual values
        y_pred: Predicted values
        y_train: Training target values (needed for MASE)

    Returns:
        Dictionary with MAE, RMSE, WAPE, MASE.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Mask for valid (non-NaN) values
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if not mask.any():
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "mase": np.nan}

    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "mase": np.nan}

    # MAE
    mae = float(np.mean(np.abs(y_true - y_pred)))

    # RMSE
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # WAPE (Weighted Absolute Percentage Error)
    # Sum of absolute errors / Sum of actuals
    actual_sum = np.sum(np.abs(y_true))
    if actual_sum > 0:
        wape = float(np.sum(np.abs(y_true - y_pred)) / actual_sum)
    else:
        wape = np.nan

    # MASE (Mean Absolute Scaled Error)
    # Requires in-sample naive forecast errors for scaling
    if y_train is not None and len(y_train) > 1:
        # In-sample naive forecast (lag-1)
        naive_errors = np.abs(y_train[1:] - y_train[:-1])
        if len(naive_errors) > 0 and np.mean(naive_errors) > 0:
            mase = float(mae / np.mean(naive_errors))
        else:
            mase = np.nan
    else:
        mase = np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "mase": mase,
    }


def aggregate_metrics(window_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate metrics across validation windows (mean)."""
    if not window_metrics:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "mase": np.nan}

    keys = window_metrics[0].keys()
    aggregated = {}
    for key in keys:
        values = [m[key] for m in window_metrics if not np.isnan(m[key])]
        aggregated[key] = float(np.mean(values)) if values else np.nan
    return aggregated


def expanding_window_indices(
    n_total: int,
    initial_train: int,
    horizon: int,
    step: int = 1,
    gap: int = 0,
) -> list[tuple[int, int, int, int]]:
    """
    Generate expanding window indices.

    Args:
        n_total: Total number of observations
        initial_train: Initial training window size
        horizon: Forecast horizon
        step: Step between windows (1 for overlapping, horizon for non-overlapping)
        gap: Gap between train and test

    Returns:
        List of (train_start, train_end, test_start, test_end) tuples.
    """
    windows = []
    train_end = initial_train

    while train_end + gap + horizon <= n_total:
        train_start = 0  # Expanding window: always from start
        test_start = train_end + gap
        test_end = test_start + horizon

        windows.append((train_start, train_end, test_start, test_end))
        train_end += step

    return windows


def _get_max_history_needed() -> int:
    """Get maximum history needed for lagged/rolling features."""
    max_lag = max(config.features.lags) if config.features.lags else 12
    max_window = max(config.features.rolling_windows) if config.features.rolling_windows else 12
    return max(max_lag, max_window)


def _predict_recursive_at_origin(
    model,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    horizon: int,
    target_col: str = "total_revenue",
) -> np.ndarray:
    """
    Generate recursive predictions from a forecast origin.

    Uses the model's predict_recursive method if available,
    otherwise predicts directly from the supplied future driver rows.
    """
    if len(future_df) < horizon:
        raise ValueError("Forecast horizon exceeds available future rows")

    if hasattr(model, "predict_recursive"):
        return model.predict_recursive(horizon, history_df, target_col, future_df)
    else:
        # Fallback: direct prediction (not recursive)
        future_features, _ = prepare_future_features(
            history_df, future_df.iloc[:horizon].copy(), target_col
        )
        return model.predict(future_features)


def run_walkforward_validation(
    df: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    horizons: list[int] = None,
    initial_train: int = None,
    gap: int = 0,
    step: int = 1,
    target_col: str = "total_revenue",
) -> ModelValidationResults:
    """
    Run expanding-window walk-forward validation for multiple horizons.

    For horizon=1: direct one-step-ahead prediction at each origin.
    For horizon>1: recursive multi-step prediction at each origin,
    using only historical data available at that origin.

    Args:
        df: Full dataset (development period only, 82 months)
        model_factory: Callable that returns a fresh model instance
        model_name: Name of the model
        horizons: List of forecast horizons to evaluate
        initial_train: Initial training window size
        gap: Gap between train and test
        step: Step between windows
        target_col: Target column name

    Returns:
        ModelValidationResults with per-horizon and overall metrics.
    """
    if horizons is None:
        horizons = [1, 3, 12]
    if initial_train is None:
        initial_train = config.validation.initial_train_size

    # Development period size (Jan 2019 - Oct 2025 = 82 months)
    dev_size = 82

    horizon_results = {}

    for horizon in horizons:
        # For 3-month and 12-month horizons, use non-overlapping windows (step = horizon)
        # For 1-month horizon, use step = 1 (overlapping)
        if horizon > 1:
            window_step = horizon
        else:
            window_step = step

        windows = expanding_window_indices(
            n_total=dev_size,
            initial_train=initial_train,
            horizon=horizon,
            step=window_step,
            gap=gap,
        )

        validation_windows = []

        for window_id, (train_start, train_end, test_start, test_end) in enumerate(windows):
            # Training data (expanding window from start)
            train_df = df.iloc[train_start:train_end].copy()

            # Test data (actuals for evaluation)
            test_df = df.iloc[test_start:test_end].copy()
            y_true = test_df[target_col].values[:horizon]

            # Skip if not enough test data
            if len(y_true) < horizon:
                continue

            # Fit model on training data
            model = model_factory()
            features_train = prepare_features(train_df, target_col)
            model.fit(features_train.X, features_train.y)

            # Generate predictions
            if horizon == 1:
                # Direct one-step-ahead: prepare features for test period
                # Combine train tail with test for feature computation
                needed_history = _get_max_history_needed()
                combined = pd.concat([train_df.tail(needed_history), test_df], ignore_index=True)
                features_test = prepare_features(combined, target_col)
                X_test = features_test.X.iloc[needed_history:needed_history + 1]
                y_pred = model.predict(X_test)
            else:
                # Recursive multi-step: predict horizon steps from forecast origin
                # Use only training data as history
                y_pred = _predict_recursive_at_origin(
                    model, train_df, test_df, horizon, target_col
                )

            # Create validation window
            val_window = ValidationWindow(
                window_id=window_id,
                train_start=train_df["date"].iloc[0],
                train_end=train_df["date"].iloc[-1],
                test_start=test_df["date"].iloc[0],
                test_end=test_df["date"].iloc[horizon - 1],
                horizon=horizon,
                y_true=y_true,
                y_pred=y_pred,
            )
            validation_windows.append(val_window)

        # Calculate metrics for each window
        window_metrics = []
        for w in validation_windows:
            # Need training target for MASE - use the training data for this window
            train_df = df.iloc[windows[w.window_id][0]:windows[w.window_id][1]]
            metrics = calculate_metrics(w.y_true, w.y_pred, train_df[target_col].values)
            window_metrics.append(metrics)

        # Aggregate
        agg_metrics = aggregate_metrics(window_metrics)

        horizon_results[horizon] = HorizonResults(
            horizon=horizon,
            windows=validation_windows,
            n_windows=len(validation_windows),
            metrics=agg_metrics,
        )

    # Overall metrics (average across horizons)
    all_metrics = []
    for hr in horizon_results.values():
        all_metrics.append(hr.metrics)
    overall = aggregate_metrics(all_metrics)

    return ModelValidationResults(
        model_name=model_name,
        horizon_results=horizon_results,
        overall_metrics=overall,
    )


def evaluate_on_final_test(
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    model_factory: Callable,
    model_name: str,
    horizons: list[int] = None,
    target_col: str = "total_revenue",
) -> dict[int, dict[str, float]]:
    """
    Evaluate a model on the final independent test set.

    Evaluation design per specification:
    - 1-month horizon: rolling one-step-ahead, 12 predictions.
      Actual revenue from completed test month used as input for next month.
    - 3-month horizon: four consecutive non-overlapping 3-month windows.
      At each new origin, actual observations from previous test window used.
      Within each window, predictions are recursive.
    - 12-month horizon: one fixed-origin recursive forecast for entire 12 months.
      No actual test observations enter features during this forecast.

    Args:
        df_dev: Development data (82 months)
        df_test: Final test data (12 months)
        model_factory: Callable that returns a fresh model instance
        model_name: Name of the model
        horizons: List of horizons to evaluate
        target_col: Target column name

    Returns:
        Dictionary mapping horizon to metrics.
    """
    if horizons is None:
        horizons = [1, 3, 12]

    results = {}

    # Train on full development data
    model = model_factory()
    features_dev = prepare_features(df_dev, target_col)
    model.fit(features_dev.X, features_dev.y)

    for horizon in horizons:
        if horizon == 1:
            # 1-month horizon: rolling one-step-ahead
            # Use actual test observations as they become available
            y_pred = []
            y_true = []
            current_history = df_dev.copy()

            for i in range(len(df_test)):
                # Prepare features for next month
                test_row = df_test.iloc[[i]].copy()
                future_features, _ = prepare_future_features(
                    current_history, test_row, target_col
                )
                pred = model.predict(future_features)
                y_pred.append(pred[0])
                y_true.append(test_row[target_col].values[0])

                # Append actual to history for next iteration
                new_row = test_row.copy()
                new_row["is_historical"] = 1
                current_history = pd.concat([current_history, new_row], ignore_index=True)

            metrics = calculate_metrics(np.array(y_true), np.array(y_pred), df_dev[target_col].values)
            results[horizon] = metrics

        elif horizon == 3:
            # 3-month horizon: four non-overlapping windows
            y_pred_all = []
            y_true_all = []

            for window_idx in range(4):  # 4 windows of 3 months = 12 months
                window_start = window_idx * 3
                window_end = window_start + 3

                if window_end > len(df_test):
                    break

                # History for this origin: dev + all previous test windows
                if window_idx == 0:
                    history_df = df_dev.copy()
                else:
                    prev_test = df_test.iloc[:window_start].copy()
                    prev_test["is_historical"] = 1
                    history_df = pd.concat([df_dev, prev_test], ignore_index=True)

                # Recursive prediction for 3 steps
                future_window = df_test.iloc[window_start:window_end].copy()
                window_pred = _predict_recursive_at_origin(
                    model, history_df, future_window, 3, target_col
                )
                y_pred_all.extend(window_pred)

                # Actuals for this window
                window_true = df_test.iloc[window_start:window_end][target_col].values
                y_true_all.extend(window_true)

            metrics = calculate_metrics(np.array(y_true_all), np.array(y_pred_all), df_dev[target_col].values)
            results[horizon] = metrics

        elif horizon == 12:
            # 12-month horizon: single fixed-origin recursive forecast
            # No actual test observations used during forecast
            y_pred = _predict_recursive_at_origin(
                model, df_dev, df_test.iloc[:12].copy(), 12, target_col
            )
            y_true = df_test[target_col].values[:12]

            metrics = calculate_metrics(y_true, y_pred, df_dev[target_col].values)
            results[horizon] = metrics

    return results