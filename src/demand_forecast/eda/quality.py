"""
Section 5: Data Quality Analysis

Analytical functions for natural outliers, artificial defects, anomaly impact,
and natural vs artificial separation.
"""

import numpy as np
import pandas as pd


def natural_outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary of natural outliers in clean data.

    Natural outliers: 2% monthly probability, magnitude ±3×noise_sigma (dynamic),
    random sign, historical period only.

    Args:
        df: Clean dataset

    Returns:
        DataFrame with natural outlier statistics
    """
    hist = df[df["is_historical"] == 1].copy()
    outlier_rows = hist[hist["natural_outlier_flag"] == 1]

    if len(outlier_rows) == 0:
        return pd.DataFrame({"message": ["No natural outliers found"]})

    summary = pd.DataFrame(
        {
            "metric": [
                "total_natural_outliers",
                "outlier_rate_pct",
                "expected_rate_pct",
                "positive_outliers",
                "negative_outliers",
                "mean_magnitude",
                "max_magnitude",
                "min_magnitude",
            ],
            "value": [
                len(outlier_rows),
                len(outlier_rows) / len(hist) * 100,
                2.0,
                (outlier_rows["natural_outlier_effect"] > 0).sum(),
                (outlier_rows["natural_outlier_effect"] < 0).sum(),
                outlier_rows["natural_outlier_effect"].abs().mean(),
                outlier_rows["natural_outlier_effect"].abs().max(),
                outlier_rows["natural_outlier_effect"].abs().min(),
            ],
        }
    )
    summary["value"] = summary["value"].round(2)

    # Detail table
    detail = outlier_rows[
        [
            "date",
            "year",
            "month",
            "trend_component",
            "noise_sigma",
            "natural_outlier_effect",
            "noise_component",
        ]
    ].copy()
    detail["magnitude_vs_3sigma"] = (
        detail["natural_outlier_effect"].abs() / (3 * detail["noise_sigma"])
    ).round(6)
    detail.columns = [
        "date",
        "year",
        "month",
        "trend",
        "noise_sigma",
        "outlier_effect",
        "noise_component",
        "magnitude_vs_3sigma",
    ]

    return {"summary": summary, "detail": detail}


def artificial_defect_audit(df_clean: pd.DataFrame, df_dirty: pd.DataFrame) -> dict:
    """
    Audit artificial defects in corrupted dataset.

    Expected defects (documented in Phase 2):
    1. Two duplicate rows at indices 12 and 67
    2. Three missing marketing_budget at indices 23, 45, 89
    3. One anomalous total_revenue at index 34 (Nov 2021), +318,000 = 5 × noise_sigma

    Args:
        df_clean: Clean dataset
        df_dirty: Corrupted dataset

    Returns:
        Dictionary with audit results
    """
    results = {}

    # 1. Duplicates
    dup_mask = df_dirty.duplicated(keep=False)
    dup_count = int(dup_mask.sum())
    results["duplicates"] = {
        "count": dup_count,
        "expected": 2,
        "indices": "12, 67 (each duplicated once)",
        "match_expected": dup_count == 2,
    }

    # 2. Missing marketing_budget
    missing_mktg = df_dirty["marketing_budget"].isna().sum()
    missing_indices = df_dirty[df_dirty["marketing_budget"].isna()].index.tolist()
    results["missing_marketing_budget"] = {
        "count": int(missing_mktg),
        "expected": 3,
        "indices": missing_indices,
        "match_expected": missing_indices == [23, 45, 89],
    }

    # 3. Anomalous revenue
    # Compare clean vs dirty at index 34
    if 34 < len(df_clean) and 34 < len(df_dirty):
        clean_val = df_clean.loc[34, "total_revenue"]
        dirty_val = df_dirty.loc[34, "total_revenue"]
        noise_sigma_34 = df_clean.loc[34, "noise_sigma"]
        expected_anomaly = 5 * noise_sigma_34
        actual_anomaly = dirty_val - clean_val

        results["anomalous_revenue"] = {
            "index": 34,
            "date": str(df_clean.loc[34, "date"].date()),
            "clean_value": clean_val,
            "dirty_value": dirty_val,
            "anomaly_magnitude": actual_anomaly,
            "expected_anomaly": expected_anomaly,
            "noise_sigma_at_index": noise_sigma_34,
            "match_expected": abs(actual_anomaly - expected_anomaly) < 1,
            "direction": "positive" if actual_anomaly > 0 else "negative",
        }

    return results


def anomaly_impact_analysis(df_clean: pd.DataFrame, df_dirty: pd.DataFrame) -> pd.DataFrame:
    """
    Quantify impact of artificial anomaly on descriptive statistics.

    Args:
        df_clean: Clean dataset
        df_dirty: Corrupted dataset (excluding duplicates for fair comparison)

    Returns:
        DataFrame with impact metrics
    """
    # Remove duplicates from dirty for comparison
    df_dirty_nodup = df_dirty.drop_duplicates().reset_index(drop=True)

    hist_clean = df_clean[df_clean["is_historical"] == 1]["total_revenue"]
    hist_dirty = df_dirty_nodup[df_dirty_nodup["is_historical"] == 1]["total_revenue"]

    metrics = ["mean", "std", "min", "max", "skewness", "kurtosis"]
    rows = []

    for metric in metrics:
        if metric == "skewness":
            clean_val = hist_clean.skew()
            dirty_val = hist_dirty.skew()
        elif metric == "kurtosis":
            clean_val = hist_clean.kurtosis()
            dirty_val = hist_dirty.kurtosis()
        else:
            clean_val = getattr(hist_clean, metric)()
            dirty_val = getattr(hist_dirty, metric)()

        rows.append(
            {
                "metric": metric,
                "clean": clean_val,
                "dirty": dirty_val,
                "absolute_diff": dirty_val - clean_val,
                "relative_diff_pct": ((dirty_val - clean_val) / clean_val * 100)
                if clean_val != 0
                else np.nan,
            }
        )

    result = pd.DataFrame(rows)
    numeric_cols = ["clean", "dirty", "absolute_diff", "relative_diff_pct"]
    result[numeric_cols] = result[numeric_cols].round(4)

    return result


def natural_vs_artificial_separation(df_clean: pd.DataFrame, df_dirty: pd.DataFrame) -> dict:
    """
    Verify natural outliers are preserved and separate from artificial defects.

    Args:
        df_clean: Clean dataset
        df_dirty: Corrupted dataset

    Returns:
        Dictionary with separation verification
    """
    clean_hist = df_clean[df_clean["is_historical"] == 1].set_index("date").sort_index()

    dirty_nodup = df_dirty.drop_duplicates()
    dirty_hist = dirty_nodup[dirty_nodup["is_historical"] == 1].set_index("date").sort_index()

    clean_natural = clean_hist[clean_hist["natural_outlier_flag"] == 1]
    dirty_natural = dirty_hist[dirty_hist["natural_outlier_flag"] == 1]

    # Verify that the artificial anomaly did not alter the generated noise.
    same_dates = clean_hist.index.equals(dirty_hist.index)
    noise_unchanged = same_dates and clean_hist["noise_component"].equals(
        dirty_hist["noise_component"]
    )
    natural_effect_unchanged = same_dates and clean_hist["natural_outlier_effect"].equals(
        dirty_hist["natural_outlier_effect"]
    )

    return {
        "clean_natural_outlier_count": len(clean_natural),
        "dirty_natural_outlier_count": len(dirty_natural),
        "counts_match": len(clean_natural) == len(dirty_natural),
        "anomaly_only_affects_total_revenue": (noise_unchanged and natural_effect_unchanged),
        "note": "Artificial anomaly at index 34 adds to total_revenue only; "
        "noise_component and natural_outlier_effect unchanged. "
        "Natural outliers are identified by natural_outlier_flag and "
        "preserved in the corrupted dataset.",
    }
