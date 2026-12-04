"""
Section 6: Correlation Analysis

Analytical functions for descriptive correlations (tautological components),
predictive feature correlations, variable availability table, and lag analysis.
"""

import pandas as pd

from demand_forecast.config import DataConfig


def descriptive_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descriptive correlations of total_revenue with its constructed components.

    WARNING: These correlations are TAUTOLOGICAL by design.
    total_revenue = trend + seasonal + promo + marketing + wd_effect + noise
    Correlation with components is mathematically determined, not discovered.

    Use for verification only, not for feature selection.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with descriptive correlations (labeled as tautological)
    """
    hist = df[df["is_historical"] == 1].copy()

    components = [
        "trend_component",
        "seasonal_component",
        "promo_component",
        "marketing_component",
        "working_day_component",
        "noise_component",
    ]

    rows = []
    for comp in components:
        corr = hist["total_revenue"].corr(hist[comp])
        rows.append(
            {
                "variable": comp,
                "correlation_with_revenue": corr,
                "type": "tautological_component",
                "note": "Tautological - mathematically determined by construction formula",
            }
        )

    # Also include deterministic drivers (descriptive only)
    drivers = ["marketing_budget", "promotion", "working_days_ua", "trend_phase"]
    for drv in drivers:
        if drv in hist.columns:
            if drv == "trend_phase":
                # Convert to numeric for correlation
                phase_map = {"growth": 1, "decline": 2, "recovery": 3, "forecast": 4}
                hist_drv = hist[drv].map(phase_map)
                corr = hist["total_revenue"].corr(hist_drv)
            else:
                corr = hist["total_revenue"].corr(hist[drv])
            rows.append(
                {
                    "variable": drv,
                    "correlation_with_revenue": corr,
                    "type": "deterministic_driver",
                    "note": "Descriptive only - known in advance or calendar-computable",
                }
            )

    result = pd.DataFrame(rows)
    result["correlation_with_revenue"] = result["correlation_with_revenue"].round(4)
    result.attrs["warning"] = (
        "Descriptive correlations only. Component correlations are tautological "
        "(revenue = sum of components by construction). "
        "Do not use for feature selection."
    )
    return result


def predictive_feature_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Correlations with variables available at forecast time (predictive candidates).

    These are NOT tautological - they represent potential predictive features
    that would be available when making real forecasts.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with predictive feature correlations
    """
    hist = df[df["is_historical"] == 1].copy()

    # Create lagged revenue features
    hist = hist.sort_values("date").reset_index(drop=True)
    for lag in [1, 3, 6, 12]:
        hist[f"revenue_lag_{lag}"] = hist["total_revenue"].shift(lag)

    # Rolling statistics on past revenue
    for window in [3, 6, 12]:
        hist[f"revenue_rolling_{window}_mean"] = (
            hist["total_revenue"].rolling(window).mean().shift(1)
        )
        hist[f"revenue_rolling_{window}_std"] = hist["total_revenue"].rolling(window).std().shift(1)

    # Candidate predictive features (available at forecast time)
    candidates = [
        # Lags of target
        "revenue_lag_1",
        "revenue_lag_3",
        "revenue_lag_6",
        "revenue_lag_12",
        # Rolling stats
        "revenue_rolling_3_mean",
        "revenue_rolling_6_mean",
        "revenue_rolling_12_mean",
        "revenue_rolling_3_std",
        "revenue_rolling_6_std",
        "revenue_rolling_12_std",
        # Calendar-computable
        "month",
        "quarter",
        "year",
        "working_days_ua",
        "holiday_count",
        "is_wartime",
        # Deterministic components
        "trend_component",
        "seasonal_component",
        "promo_component",
        "working_day_component",
        # Promotion (deterministic calendar)
        "promotion",
        # Trend phase
        "trend_phase",
    ]

    # Filter to available columns
    available = [c for c in candidates if c in hist.columns]

    rows = []
    for feat in available:
        # Only use rows where feature is not NaN
        valid = hist[feat].notna()
        if valid.sum() < 10:
            continue

        # Handle categorical/string features (like trend_phase) by converting to numeric
        feat_values = hist.loc[valid, feat]
        # Check if string-like dtype (object, string, arrow string)
        is_string_dtype = (
            feat_values.dtype == "object"
            or pd.api.types.is_string_dtype(feat_values.dtype)
            or str(feat_values.dtype).startswith("string")
        )

        if is_string_dtype:
            # Try to convert trend_phase to numeric
            if feat == "trend_phase":
                phase_map = {"growth": 1, "decline": 2, "recovery": 3, "forecast": 4}
                feat_values = feat_values.map(phase_map)
            else:
                continue  # Skip other string columns

        # Check if feature has variance (constant features have NaN correlation)
        try:
            if feat_values.std() == 0:
                continue
        except TypeError:
            # Cannot compute std on this dtype
            continue

        corr = hist.loc[valid, "total_revenue"].corr(feat_values)
        if pd.isna(corr):
            continue

        rows.append(
            {
                "feature": feat,
                "correlation_with_revenue": corr,
                "n_valid": int(valid.sum()),
                "category": _feature_category(feat),
            }
        )

    result = pd.DataFrame(rows)
    if len(result) > 0:
        result["correlation_with_revenue"] = result["correlation_with_revenue"].round(4)
        result = result.sort_values("correlation_with_revenue", key=abs, ascending=False)

    result.attrs["note"] = (
        "Predictive feature candidates only - correlations on historical data. "
        "Final feature selection deferred to Phase 4. "
        "Features requiring approved business plan (marketing_budget, ROAS) excluded."
    )
    return result


def _feature_category(feat: str) -> str:
    """Categorize predictive feature."""
    if feat.startswith("revenue_lag_"):
        return "target_lag"
    if feat.startswith("revenue_rolling_"):
        return "target_rolling"
    if feat in ["month", "quarter", "year", "working_days_ua", "holiday_count", "is_wartime"]:
        return "calendar"
    if feat in [
        "trend_component",
        "seasonal_component",
        "promo_component",
        "working_day_component",
    ]:
        return "deterministic_component"
    if feat == "promotion":
        return "promotion_calendar"
    if feat == "trend_phase":
        return "trend_phase"
    return "other"


def variable_availability_table(cfg: DataConfig) -> pd.DataFrame:
    """
    Generate variable availability classification table.

    Re-exported from drivers module for correlation section.

    Args:
        cfg: DataConfig

    Returns:
        DataFrame with variable classification
    """
    from demand_forecast.eda.drivers import driver_availability_classification

    return driver_availability_classification(cfg)


def lag_correlation_analysis(df: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    """
    Autocorrelation of total_revenue at various lags.

    Args:
        df: Clean dataset
        max_lag: Maximum lag to compute

    Returns:
        DataFrame with lag correlations
    """
    hist = df[df["is_historical"] == 1].sort_values("date")["total_revenue"].reset_index(drop=True)

    rows = []
    for lag in range(1, max_lag + 1):
        if lag < len(hist):
            corr = hist.autocorr(lag=lag)
            rows.append(
                {
                    "lag": lag,
                    "autocorrelation": corr,
                    "n_pairs": len(hist) - lag,
                }
            )

    result = pd.DataFrame(rows)
    result["autocorrelation"] = result["autocorrelation"].round(4)
    return result
