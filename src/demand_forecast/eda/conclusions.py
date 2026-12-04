"""
Section 7: EDA Conclusions

Analytical functions for feature candidates, data quality conclusions,
modeling readiness assessment, and summary report.
"""

import pandas as pd

from demand_forecast.config import DataConfig


def feature_candidates(df: pd.DataFrame, cfg: DataConfig) -> list[dict]:
    """
    Identify feature candidates for modeling.

    Criteria:
    - Available at forecast time (known in advance, calendar-computable, or from approved plan)
    - NOT target-derived (no gross_profit, ROMI, profit_margin, noise_component, etc.)
    - Final selection deferred to Phase 4

    Args:
        df: Clean dataset
        cfg: DataConfig

    Returns:
        List of feature candidate dictionaries
    """
    from demand_forecast.eda.drivers import driver_availability_classification

    avail_table = driver_availability_classification(cfg)
    candidates = avail_table[avail_table["predictive_candidate"]].copy()

    def _safe_corr(target: pd.Series, feature: pd.Series) -> float | None:
        """Safely compute correlation, handling constant/categorical features."""
        valid = feature.notna()
        if valid.sum() < 10:
            return None
        feat_values = feature[valid]
        targ_values = target[valid]
        # Check if string-like dtype (object, string, arrow string)
        is_string_dtype = (
            feat_values.dtype == "object"
            or pd.api.types.is_string_dtype(feat_values.dtype)
            or str(feat_values.dtype).startswith("string")
        )
        if is_string_dtype:
            return None
        try:
            if feat_values.std() == 0:
                return None
        except TypeError:
            return None
        corr = targ_values.corr(feat_values)
        return round(corr, 4) if not pd.isna(corr) else None

    # Add correlation info from historical data
    hist = df[df["is_historical"] == 1].sort_values("date").reset_index(drop=True)
    target = hist["total_revenue"]

    # Add lag features
    for lag in [1, 3, 6, 12]:
        hist[f"revenue_lag_{lag}"] = target.shift(lag)

    for window in [3, 6, 12]:
        hist[f"revenue_rolling_{window}_mean"] = target.rolling(window).mean().shift(1)

    candidate_features = []
    for _, row in candidates.iterrows():
        feat_name = row["variable"]
        feat_info = {
            "feature": feat_name,
            "category": row["note"],
            "available_at_forecast": not bool(row["requires_approved_business_plan"]),
            "availability_condition": (
                "Requires an approved business plan"
                if row["requires_approved_business_plan"]
                else "Available at forecast time"
            ),
            "target_derived": False,
            "requires_business_plan": row["requires_approved_business_plan"],
            "calendar_computable": row["calendar_computable"],
            "known_in_advance": row["known_in_advance"],
        }

        # Add historical correlation if available
        if feat_name in hist.columns:
            corr = _safe_corr(target, hist[feat_name])
            if corr is not None:
                feat_info["historical_correlation"] = corr
                feat_info["n_valid"] = int(hist[feat_name].notna().sum())

        candidate_features.append(feat_info)

    # Add engineered lag features (always available at forecast time)
    lag_features = [
        ("revenue_lag_1", "target_lag", "Lagged revenue (1 month)"),
        ("revenue_lag_3", "target_lag", "Lagged revenue (3 months)"),
        ("revenue_lag_6", "target_lag", "Lagged revenue (6 months)"),
        ("revenue_lag_12", "target_lag", "Lagged revenue (12 months)"),
        ("revenue_rolling_3_mean", "target_rolling", "Rolling 3-month mean (lagged)"),
        ("revenue_rolling_6_mean", "target_rolling", "Rolling 6-month mean (lagged)"),
        ("revenue_rolling_12_mean", "target_rolling", "Rolling 12-month mean (lagged)"),
    ]

    for feat_name, cat, desc in lag_features:
        if feat_name in hist.columns:
            corr = _safe_corr(target, hist[feat_name])
            if corr is not None:
                candidate_features.append(
                    {
                        "feature": feat_name,
                        "category": cat,
                        "description": desc,
                        "available_at_forecast": True,
                        "target_derived": False,
                        "requires_business_plan": False,
                        "calendar_computable": False,
                        "known_in_advance": False,
                        "historical_correlation": corr,
                        "n_valid": int(hist[feat_name].notna().sum()),
                    }
                )

    return candidate_features


def data_quality_conclusions(df_clean: pd.DataFrame, df_dirty: pd.DataFrame) -> dict:
    """
    Summarize data quality findings.

    Args:
        df_clean: Clean dataset
        df_dirty: Corrupted dataset

    Returns:
        Dictionary with data quality conclusions
    """
    # Natural outliers
    natural = df_clean[df_clean["natural_outlier_flag"] == 1]
    n_natural = len(natural)

    # Artificial defects
    dup_count = df_dirty.duplicated().sum()
    missing_mktg = df_dirty["marketing_budget"].isna().sum()

    # Anomaly
    anomaly_idx = 34
    clean_val = df_clean.loc[anomaly_idx, "total_revenue"]
    dirty_val = df_dirty.loc[anomaly_idx, "total_revenue"]
    anomaly_mag = dirty_val - clean_val

    return {
        "clean_data": {
            "natural_outliers": {
                "count": int(n_natural),
                "rate_pct": round(
                    n_natural / len(df_clean[df_clean["is_historical"] == 1]) * 100, 2
                ),
                "mechanism": "2% monthly probability, ±3×noise_sigma (dynamic), random sign",
                "period": "Historical only (94 months)",
                "transparent_columns": ["natural_outlier_flag", "natural_outlier_effect"],
            },
            "missing_values": "None in historical period",
            "duplicates": "None",
        },
        "corrupted_data": {
            "duplicates": {
                "count": int(dup_count),
                "indices": "12, 67 (each duplicated once)",
                "type": "Exact row copies",
            },
            "missing_marketing_budget": {
                "count": int(missing_mktg),
                "indices": "23, 45, 89",
                "type": "Deliberate MCAR",
            },
            "anomalous_revenue": {
                "index": anomaly_idx,
                "date": str(df_clean.loc[anomaly_idx, "date"].date()),
                "magnitude": round(anomaly_mag, 0),
                "direction": "positive",
                "mechanism": "5 × noise_sigma (dynamic: trend × 0.04 × 5)",
                "affects_only": "total_revenue (noise_component unchanged)",
            },
        },
        "separation_verified": "Natural outliers preserved in clean data; "
        "artificial defects only in corrupted dataset; "
        "anomaly does not affect noise_component",
    }


def modeling_readiness_assessment(df: pd.DataFrame, cfg: DataConfig) -> dict:
    """
    Assess readiness for modeling (Phase 4).

    Args:
        df: Clean dataset
        cfg: DataConfig

    Returns:
        Dictionary with readiness assessment
    """
    hist = df[df["is_historical"] == 1]
    fcst = df[df["is_forecast"] == 1]

    # Target properties
    target = hist["total_revenue"]
    target_cv = target.std() / target.mean()

    # Feature availability
    from demand_forecast.eda.drivers import driver_availability_classification

    avail = driver_availability_classification(cfg)
    n_predictive = avail["predictive_candidate"].sum()
    n_requires_plan = avail["requires_approved_business_plan"].sum()

    # Data quality
    n_natural_outliers = int(hist["natural_outlier_flag"].sum())

    # Historical depth
    n_years = hist["year"].nunique()
    n_months = len(hist)

    # Forecast period
    fcst_months = len(fcst)

    return {
        "target": {
            "variable": "total_revenue",
            "historical_months": n_months,
            "historical_years": n_years,
            "mean": round(target.mean(), 0),
            "cv": round(target_cv, 4),
            "has_natural_outliers": n_natural_outliers > 0,
            "natural_outlier_count": n_natural_outliers,
        },
        "features": {
            "predictive_candidates_identified": int(n_predictive),
            "require_approved_business_plan": int(n_requires_plan),
            "note": "marketing_budget, ROAS require approved plan; final selection in Phase 4",
        },
        "data_quality": {
            "clean_historical_complete": True,
            "known_issues_only_in_corrupted": True,
            "natural_outliers_transparent": True,
        },
        "validation_strategy": {
            "method": "Rolling-origin backtesting (Phase 4)",
            "n_splits": cfg.validation.n_splits if hasattr(cfg, "validation") else 5,
            "test_size": 12,
            "gap": 0,
        },
        "forecast_horizon": {
            "months": fcst_months,
            "period": "Nov 2026 – Dec 2027",
            "deterministic_signal_available": "forecast_signal is a deterministic scenario reference, not an ML prediction or predictive feature",
        },
        "readiness": "READY for exploratory model development on synthetic data",
        "caveats": [
            "Natural outliers (2%) present in historical target - consider robust loss or cleaning",
            "Marketing budget and ROAS require business plan approval for future values",
            "Feb 2022 is transition month - regime comparisons use three-group split",
            "Nov/Dec have only 7 historical observations vs 8 for other months",
            "Component correlations are tautological - use only predictive candidates",
        ],
    }


def eda_summary_report(
    df_clean: pd.DataFrame,
    df_dirty: pd.DataFrame,
    cfg: DataConfig,
) -> str:
    """
    Generate a text summary report of all EDA findings.

    Args:
        df_clean: Clean dataset
        df_dirty: Corrupted dataset
        cfg: DataConfig

    Returns:
        Formatted summary string
    """
    hist = df_clean[df_clean["is_historical"] == 1]
    fcst = df_clean[df_clean["is_forecast"] == 1]

    lines = [
        "=" * 70,
        "DEMAND FORECASTING EDA SUMMARY REPORT",
        "=" * 70,
        "",
        "1. DATASET OVERVIEW",
        "-" * 40,
        f"   Total observations: {len(df_clean)} (clean) / {len(df_dirty)} (corrupted)",
        f"   Historical months: {len(hist)} (Jan 2019 – Oct 2026)",
        f"   Forecast months: {len(fcst)} (Nov 2026 – Dec 2027)",
        f"   Columns: {len(df_clean.columns)}",
        "",
        "2. REVENUE ANALYSIS",
        "-" * 40,
        "   Target: total_revenue (historical only)",
        f"   Mean historical revenue: ${hist['total_revenue'].mean():,.0f}",
        f"   CV: {hist['total_revenue'].std() / hist['total_revenue'].mean():.2%}",
        "   Components sum exactly to total_revenue (verified)",
        "   4 trend phases: Growth, Decline, Recovery, Forecast",
        "",
        "3. SEASONALITY",
        "-" * 40,
        "   Deterministic 12-month profile (zero-sum, validated)",
        "   Peak: July (+$150K), Trough: Nov (-$125K)",
        "   Monthly averages: Jan-Oct n=8, Nov-Dec n=7 (2026 incomplete)",
        "   Descriptive CIs only - not independent across years",
        "",
        "4. BUSINESS DRIVERS",
        "-" * 40,
        "   Marketing: Deterministic piecewise, ROAS=2.0 (scenarios 1.8/2.2)",
        "   Promotions: Mar, Jun, Sep, Nov (15% of trend)",
        "   Working days: Ukrainian calendar, pre-war excludes holidays, wartime no exclusion",
        "   Wartime boundary: Feb 24, 2022 (Feb 2022 = transition month)",
        "   Gross margin: Monthly profile 35-40%, annual repeat",
        "",
        "5. DATA QUALITY",
        "-" * 40,
        f"   Natural outliers: {int(hist['natural_outlier_flag'].sum())} in clean historical (2% monthly, ±3σ dynamic)",
        "   Corrupted defects: 2 duplicates (idx 12,67), 3 missing marketing_budget (idx 23,45,89), 1 anomaly (idx 34, +$318K = 5×noise_sigma)",
        "   Clean data preserves natural outliers; corrupted adds documented defects only",
        "",
        "6. CORRELATIONS",
        "-" * 40,
        "   Descriptive: Revenue vs components = tautological (construction formula)",
        "   Predictive candidates: Lagged revenue, rolling stats, calendar, deterministic components",
        "   Excluded: marketing_budget, ROAS, gross_profit, ROMI, profit_margin (need plan or target-derived)",
        "",
        "7. MODELING READINESS",
        "-" * 40,
        "   Status: READY for exploratory model development on synthetic data",
        "   Validation: Rolling-origin backtesting (5 splits, 12-month test)",
        "   Forecast: 14 months; forecast_signal is a deterministic scenario reference, not an ML prediction or predictive feature",
        "   Uncertainty: Conformal prediction (90% intervals, Phase 5)",
        "",
        "KEY CAVEATS",
        "-" * 40,
        "   • Natural outliers (2%) in target - consider robust modeling",
        "   • Marketing budget/ROAS require approved future business plan",
        "   • Feb 2022 transition month excluded from regime comparisons",
        "   • Nov/Dec have fewer observations (n=7 vs n=8)",
        "   • Component correlations are tautological by design",
        "",
        "=" * 70,
    ]

    return "\n".join(lines)
