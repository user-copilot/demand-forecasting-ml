"""
Section 2: Revenue Analysis

Analytical functions for revenue descriptive statistics, component decomposition,
trend phase analysis, and annual totals.
"""

import pandas as pd

from demand_forecast.config import DataConfig


def revenue_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descriptive statistics for total_revenue (historical period only).

    Args:
        df: Clean dataset

    Returns:
        DataFrame with descriptive statistics
    """
    hist = df[df["is_historical"] == 1]["total_revenue"]

    stats = pd.DataFrame(
        {
            "metric": [
                "count",
                "mean",
                "std",
                "min",
                "25%",
                "50%",
                "75%",
                "max",
                "skewness",
                "kurtosis",
            ],
            "value": [
                hist.count(),
                hist.mean(),
                hist.std(),
                hist.min(),
                hist.quantile(0.25),
                hist.median(),
                hist.quantile(0.75),
                hist.max(),
                hist.skew(),
                hist.kurtosis(),
            ],
        }
    )
    stats["value"] = stats["value"].round(2)
    return stats


def component_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose total_revenue into its 6 components for historical period.

    Components (exact sum to total_revenue):
    1. trend_component
    2. seasonal_component
    3. promo_component
    4. marketing_component
    5. working_day_component
    6. noise_component (includes natural_outlier_effect)

    Note: noise_component = base Gaussian noise + natural_outlier_effect.
    The natural_outlier_effect column isolates the outlier portion for transparency.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with component contributions (mean, std, % of revenue)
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
        rows.append(
            {
                "component": comp,
                "mean": hist[comp].mean(),
                "std": hist[comp].std(),
                "min": hist[comp].min(),
                "max": hist[comp].max(),
                "pct_of_revenue_mean": (hist[comp].mean() / hist["total_revenue"].mean() * 100),
            }
        )

    comp_df = pd.DataFrame(rows)
    numeric_cols = ["mean", "std", "min", "max", "pct_of_revenue_mean"]
    comp_df[numeric_cols] = comp_df[numeric_cols].round(2)

    # Verify exact sum
    comp_sum = hist[components].sum(axis=1)
    max_diff = (comp_sum - hist["total_revenue"]).abs().max()
    comp_df.attrs["verification"] = f"Max diff from total_revenue: {max_diff:.10f}"

    return comp_df


def trend_phase_summary(df: pd.DataFrame, cfg: DataConfig | None = None) -> pd.DataFrame:
    """
    Summary statistics by trend phase.

    Args:
        df: Clean dataset
        cfg: DataConfig (optional, for phase definitions)

    Returns:
        DataFrame with per-phase statistics
    """
    hist = df[df["is_historical"] == 1].copy()

    # Define phase order
    phase_order = ["growth", "decline", "recovery", "forecast"]

    rows = []
    for phase in phase_order:
        phase_data = hist[hist["trend_phase"] == phase]
        if len(phase_data) == 0:
            continue

        rows.append(
            {
                "phase": phase,
                "n_months": len(phase_data),
                "date_range": f"{phase_data['date'].min().date()} to {phase_data['date'].max().date()}",
                "trend_mean": phase_data["trend_component"].mean(),
                "trend_slope": _phase_slope(cfg, phase) if cfg else None,
                "revenue_mean": phase_data["total_revenue"].mean(),
                "revenue_std": phase_data["total_revenue"].std(),
                "seasonal_mean": phase_data["seasonal_component"].mean(),
                "marketing_mean": phase_data["marketing_component"].mean(),
                "noise_mean": phase_data["noise_component"].mean(),
                "natural_outlier_count": int(phase_data["natural_outlier_flag"].sum()),
            }
        )

    result = pd.DataFrame(rows)
    numeric_cols = [
        "trend_mean",
        "revenue_mean",
        "revenue_std",
        "seasonal_mean",
        "marketing_mean",
        "noise_mean",
    ]
    result[numeric_cols] = result[numeric_cols].round(2)
    return result


def _phase_slope(cfg: DataConfig, phase_name: str) -> float | None:
    """Get slope for a trend phase."""
    for phase in cfg.trend_phases:
        if phase["name"] == phase_name:
            return float(phase["slope"])
    return None


def revenue_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Annual revenue totals and growth rates (historical only).

    Args:
        df: Clean dataset

    Returns:
        DataFrame with yearly totals and YoY growth
    """
    hist = df[df["is_historical"] == 1].copy()

    annual = (
        hist.groupby("year")
        .agg(
            total_revenue=("total_revenue", "sum"),
            avg_monthly_revenue=("total_revenue", "mean"),
            n_months=("total_revenue", "count"),
        )
        .reset_index()
    )

    annual["yoy_growth_pct"] = annual["total_revenue"].pct_change() * 100
    annual["total_revenue"] = annual["total_revenue"].round(0)
    annual["avg_monthly_revenue"] = annual["avg_monthly_revenue"].round(2)
    annual["yoy_growth_pct"] = annual["yoy_growth_pct"].round(2)

    return annual
