"""
Section 4: Business Drivers Analysis

Analytical functions for marketing budget, promotions, working day effects,
gross margin profile, and driver availability classification.
"""

import numpy as np
import pandas as pd

from demand_forecast.config import DataConfig


def marketing_budget_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Marketing budget trajectory by phase.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with marketing budget stats per phase
    """
    phase_order = ["growth", "decline", "recovery", "forecast"]

    rows = []
    for phase in phase_order:
        phase_data = df[df["trend_phase"] == phase]
        if len(phase_data) == 0:
            continue

        rows.append(
            {
                "phase": phase,
                "n_months": len(phase_data),
                "budget_mean": phase_data["marketing_budget"].mean(),
                "budget_std": phase_data["marketing_budget"].std(),
                "budget_min": phase_data["marketing_budget"].min(),
                "budget_max": phase_data["marketing_budget"].max(),
                "roas": phase_data["roas"].iloc[0],
                "marketing_component_mean": phase_data["marketing_component"].mean(),
            }
        )

    result = pd.DataFrame(rows)
    numeric_cols = [
        "budget_mean",
        "budget_std",
        "budget_min",
        "budget_max",
        "marketing_component_mean",
    ]
    result[numeric_cols] = result[numeric_cols].round(2)
    return result


def promotion_effect_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Promotion effect summary by month and overall.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with promotion statistics
    """
    # Overall promotion effect
    promo_rows = df[df["promotion"] == 1]
    non_promo_rows = df[df["promotion"] == 0]

    summary = pd.DataFrame(
        {
            "metric": [
                "promo_months_count",
                "non_promo_months_count",
                "avg_promo_lift_pct_of_trend",
                "avg_promo_component",
                "avg_non_promo_component",
            ],
            "value": [
                len(promo_rows),
                len(non_promo_rows),
                (promo_rows["promo_component"] / promo_rows["trend_component"]).mean() * 100,
                promo_rows["promo_component"].mean(),
                non_promo_rows["promo_component"].mean(),  # Should be 0
            ],
        }
    )
    summary["value"] = summary["value"].round(4)

    # By month
    monthly = (
        promo_rows.groupby("month")
        .agg(
            n_occurrences=("promo_component", "count"),
            avg_promo_component=("promo_component", "mean"),
            avg_trend=("trend_component", "mean"),
        )
        .reset_index()
    )
    monthly["lift_pct"] = (monthly["avg_promo_component"] / monthly["avg_trend"] * 100).round(2)

    return {"overall": summary, "by_month": monthly}


def working_day_regime_comparison(df: pd.DataFrame) -> dict:
    """
    Compare working day statistics across three regimes.

    THREE-GROUP METHODOLOGY (per revised plan):
    1. Fully pre-war: Jan 2019 – Jan 2022 (37 months)
    2. Transition: Feb 2022 (1 month - mixed regime, exclude from regime comparisons)
    3. Fully wartime: Mar 2022 – Oct 2026 (56 months)

    Note: Phase 2 dataset uses monthly wartime flag (Feb 2022 marked as wartime).
    The Feb 24, 2022 transition cannot be reconstructed within the month from the dataset.

    Args:
        df: Clean dataset

    Returns:
        Dictionary with comparison DataFrames and notes
    """
    hist = df[df["is_historical"] == 1].copy()

    # Define three groups
    prewar = hist[(hist["year"] < 2022) | ((hist["year"] == 2022) & (hist["month"] == 1))]
    transition = hist[(hist["year"] == 2022) & (hist["month"] == 2)]
    wartime = hist[(hist["year"] > 2022) | ((hist["year"] == 2022) & (hist["month"] >= 3))]

    def regime_stats(group, name):
        if len(group) == 0:
            return None
        return pd.DataFrame(
            {
                "regime": [name],
                "n_months": [len(group)],
                "avg_working_days": [group["working_days_ua"].mean()],
                "std_working_days": [group["working_days_ua"].std()],
                "min_working_days": [group["working_days_ua"].min()],
                "max_working_days": [group["working_days_ua"].max()],
                "avg_holiday_count": [group["holiday_count"].mean()],
                "avg_wd_effect": [group["working_day_component"].mean()],
                "avg_wd_effect_pct_of_trend": [
                    (group["working_day_component"] / group["trend_component"]).mean() * 100
                ],
            }
        )

    prewar_stats = regime_stats(prewar, "pre-war (Jan 2019–Jan 2022)")
    transition_stats = regime_stats(transition, "transition (Feb 2022)")
    wartime_stats = regime_stats(wartime, "wartime (Mar 2022–Oct 2026)")

    # Comparison table (excluding transition)
    comparison = pd.concat([prewar_stats, wartime_stats], ignore_index=True)
    numeric_cols = comparison.select_dtypes(include=[np.number]).columns
    comparison[numeric_cols] = comparison[numeric_cols].round(4)

    return {
        "comparison": comparison,
        "prewar_detail": prewar_stats,
        "transition_detail": transition_stats,
        "wartime_detail": wartime_stats,
        "methodology_note": (
            "Three-group split: pre-war (37 months), transition (1 month), wartime (56 months). "
            "Feb 2022 is transition (invasion began Feb 24). "
            "Phase 2 dataset marks Feb 2022 as wartime for simplicity; "
            "analytical comparisons should use the three-group split above."
        ),
    }


def gross_margin_profile_analysis(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """
    Analyze gross margin profile and its effect on profit metrics.

    Args:
        df: Clean dataset
        cfg: DataConfig with gross_margin_profile

    Returns:
        DataFrame with gross margin analysis
    """
    # Config profile
    config_profile = pd.DataFrame(
        {
            "month": list(range(1, 13)),
            "config_gross_margin": [cfg.gross_margin_profile[m] for m in range(1, 13)],
        }
    )

    # Data profile (should match config exactly)
    data_profile = df.groupby("month")["gross_margin"].first().reset_index()
    data_profile.columns = ["month", "data_gross_margin"]

    merged = config_profile.merge(data_profile, on="month")
    merged["matches"] = abs(merged["config_gross_margin"] - merged["data_gross_margin"]) < 1e-9
    merged["month_name"] = pd.to_datetime(merged["month"], format="%m").dt.month_name()

    # Profit metrics by month
    hist = df[df["is_historical"] == 1]
    profit_by_month = (
        hist.groupby("month")
        .agg(
            avg_gross_profit=("gross_profit", "mean"),
            avg_romi=("romi", "mean"),
            avg_profit_margin=("profit_margin", "mean"),
        )
        .reset_index()
    )
    profit_by_month["month_name"] = pd.to_datetime(
        profit_by_month["month"], format="%m"
    ).dt.month_name()

    merged = merged.merge(profit_by_month, on=["month", "month_name"])
    numeric_cols = [
        "config_gross_margin",
        "data_gross_margin",
        "avg_gross_profit",
        "avg_romi",
        "avg_profit_margin",
    ]
    merged[numeric_cols] = merged[numeric_cols].round(4)

    return merged


def driver_availability_classification(cfg: DataConfig) -> pd.DataFrame:
    """
    Classify all variables by availability at forecast time and target-derivation.

    This table distinguishes:
    - Known in advance (deterministic calendar, approved business plans)
    - Calendar-computable (holidays, working days, trend phase)
    - Requires approved business plan (marketing budget trajectory)
    - Available only after forecast period (target-derived, outcome variables)

    Args:
        cfg: DataConfig

    Returns:
        DataFrame with variable classification
    """
    # All columns in the master dataset
    all_columns = [
        "date",
        "month",
        "year",
        "is_historical",
        "is_forecast",
        "total_revenue",
        "marketing_budget",
        "roas",
        "marketing_efficiency",
        "promotion",
        "working_days_ua",
        "is_wartime",
        "holiday_count",
        "gross_profit",
        "gross_margin",
        "romi",
        "profit_margin",
        "trend_component",
        "seasonal_component",
        "promo_component",
        "marketing_component",
        "working_day_component",
        "noise_component",
        "noise_sigma",
        "natural_outlier_flag",
        "natural_outlier_effect",
        "forecast_signal",
        "trend_phase",
    ]

    rows = []
    for col in all_columns:
        # Determine availability
        if col in ["date", "month", "year", "is_historical", "is_forecast"]:
            available = True
            known_in_advance = True
            calendar_computable = True
            requires_business_plan = False
            target_derived = False
            note = "Calendar/time identifier"
        elif col in ["promotion", "trend_phase", "months_in_phase", "phase_progress"]:
            available = True
            known_in_advance = True
            calendar_computable = True
            requires_business_plan = False
            target_derived = False
            note = "Deterministic calendar/schedule"
        elif col in ["working_days_ua", "is_wartime", "holiday_count"]:
            available = True
            known_in_advance = True
            calendar_computable = True
            requires_business_plan = False
            target_derived = False
            note = "Computable from calendar rules"
        elif col in ["marketing_budget", "roas"]:
            available = False  # Requires APPROVED business plan
            known_in_advance = False
            calendar_computable = False
            requires_business_plan = True
            target_derived = False
            note = "Requires approved marketing plan; ROAS is assumption"
        elif col in [
            "total_revenue",
            "gross_profit",
            "romi",
            "profit_margin",
            "marketing_efficiency",
            "marketing_component",
            "noise_component",
            "natural_outlier_effect",
            "natural_outlier_flag",
            "noise_sigma",
        ]:
            available = False
            known_in_advance = False
            calendar_computable = False
            requires_business_plan = False
            target_derived = True
            note = "Target-derived or unobserved outcome"
        elif col in [
            "trend_component",
            "seasonal_component",
            "promo_component",
            "working_day_component",
        ]:
            available = True
            known_in_advance = True
            calendar_computable = False
            requires_business_plan = False
            target_derived = False
            note = "Deterministic component (known formula)"
        elif col == "forecast_signal":
            available = True
            known_in_advance = True
            calendar_computable = False
            requires_business_plan = False
            target_derived = False
            note = "Deterministic scenario signal (not observed revenue)"
        elif col == "gross_margin":
            available = True
            known_in_advance = True
            calendar_computable = True
            requires_business_plan = False
            target_derived = False
            note = "From approved monthly profile"
        else:
            available = False
            known_in_advance = False
            calendar_computable = False
            requires_business_plan = False
            target_derived = True
            note = "Unknown"

        # Predictive candidate: available at forecast time AND not target-derived
        predictive_candidate = available and not target_derived

        rows.append(
            {
                "variable": col,
                "available_at_forecast_time": available,
                "known_in_advance": known_in_advance,
                "calendar_computable": calendar_computable,
                "requires_approved_business_plan": requires_business_plan,
                "target_derived": target_derived,
                "predictive_candidate": predictive_candidate,
                "note": note,
            }
        )

    return pd.DataFrame(rows)
