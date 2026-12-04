"""
Section 3: Seasonality Analysis

Analytical functions for seasonal profile validation, monthly averages with counts,
and seasonal deviation analysis.
"""

import numpy as np
import pandas as pd

from demand_forecast.config import DataConfig


def monthly_seasonal_profile(cfg: DataConfig) -> pd.DataFrame:
    """
    Return the approved 12-value seasonal profile from config.

    Args:
        cfg: DataConfig with seasonal_adjustments

    Returns:
        DataFrame with month, seasonal_adjustment, and cumulative sum
    """
    profile = pd.DataFrame(
        {
            "month": list(range(1, 13)),
            "seasonal_adjustment": [cfg.seasonal_adjustments[m] for m in range(1, 13)],
        }
    )
    profile["cumulative_sum"] = profile["seasonal_adjustment"].cumsum()
    profile["month_name"] = pd.to_datetime(profile["month"], format="%m").dt.month_name()
    return profile


def seasonal_component_validation(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """
    Validate that seasonal_component in data matches config exactly.

    Args:
        df: Clean dataset
        cfg: DataConfig with approved seasonal_adjustments

    Returns:
        DataFrame with validation results per month
    """
    rows = []
    for month in range(1, 13):
        month_data = df[df["month"] == month]
        expected = cfg.seasonal_adjustments[month]

        # All rows for this month should have same seasonal_component
        actual_vals = month_data["seasonal_component"].unique()
        all_match = len(actual_vals) == 1 and abs(actual_vals[0] - expected) < 1e-9

        rows.append(
            {
                "month": month,
                "month_name": pd.Timestamp(2020, month, 1).strftime("%B"),
                "expected": expected,
                "actual_unique_values": len(actual_vals),
                "matches_config": all_match,
                "n_observations": len(month_data),
            }
        )

    result = pd.DataFrame(rows)
    result["expected"] = result["expected"].astype(int)
    return result


def monthly_averages_with_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly average total_revenue with observation counts and 95% CIs.

    IMPORTANT: November and December have 7 observations each (2019-2025),
    while January-October have 8 observations each (2019-2026).
    Historical data ends in October 2026.

    These are DESCRIPTIVE, small-sample t-distribution intervals.
    Observations across years are NOT independent due to trend and structural changes.
    Do NOT interpret as reliable estimates of seasonal effect uncertainty.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with monthly statistics
    """
    hist = df[df["is_historical"] == 1].copy()

    from scipy import stats

    rows = []
    for month in range(1, 13):
        month_data = hist[hist["month"] == month]["total_revenue"]
        n = len(month_data)
        mean = month_data.mean()
        std = month_data.std(ddof=1)

        # t-distribution 95% CI
        if n > 1:
            t_crit = stats.t.ppf(0.975, n - 1)
            ci_half = t_crit * std / np.sqrt(n)
            ci_lower = mean - ci_half
            ci_upper = mean + ci_half
        else:
            ci_lower = ci_upper = np.nan

        rows.append(
            {
                "month": month,
                "month_name": pd.Timestamp(2020, month, 1).strftime("%B"),
                "n_observations": n,
                "mean_revenue": mean,
                "std_revenue": std,
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
                "note": "n=7 (2019-2025)" if month in [11, 12] else "n=8 (2019-2026)",
            }
        )

    result = pd.DataFrame(rows)
    numeric_cols = ["mean_revenue", "std_revenue", "ci_95_lower", "ci_95_upper"]
    result[numeric_cols] = result[numeric_cols].round(2)

    # Add metadata note
    result.attrs["methodology_note"] = (
        "Descriptive small-sample t-intervals. Not independent across years due to trend/structural breaks. "
        "Nov/Dec have n=7 (2019-2025), Jan-Oct have n=8 (2019-2026). "
        "Validate seasonal_component directly against deterministic profile instead."
    )

    return result


def seasonal_deviation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze deviations of actual revenue from trend+marketing+wd (i.e., seasonal + promo + noise).

    Args:
        df: Clean dataset

    Returns:
        DataFrame with seasonal deviations by month
    """
    hist = df[df["is_historical"] == 1].copy()

    # Baseline = trend + marketing + working_day (non-seasonal deterministic)
    hist["baseline"] = (
        hist["trend_component"] + hist["marketing_component"] + hist["working_day_component"]
    )
    hist["deviation"] = hist["total_revenue"] - hist["baseline"]
    # Deviation = seasonal + promo + noise

    rows = []
    for month in range(1, 13):
        month_data = hist[hist["month"] == month]["deviation"]
        rows.append(
            {
                "month": month,
                "month_name": pd.Timestamp(2020, month, 1).strftime("%B"),
                "mean_deviation": month_data.mean(),
                "std_deviation": month_data.std(),
                "min_deviation": month_data.min(),
                "max_deviation": month_data.max(),
                "n": len(month_data),
            }
        )

    result = pd.DataFrame(rows)
    numeric_cols = ["mean_deviation", "std_deviation", "min_deviation", "max_deviation"]
    result[numeric_cols] = result[numeric_cols].round(2)

    return result
