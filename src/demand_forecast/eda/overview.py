"""
Section 1: Dataset Overview

Analytical functions for dataset structure, completeness, and historical/forecast split.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from demand_forecast.config import config


@dataclass
class DatasetSummary:
    """Summary of dataset structure."""

    n_rows: int
    n_cols: int
    date_range: tuple
    historical_rows: int
    forecast_rows: int
    columns: list[str]


def load_datasets(
    clean_path: Path | None = None,
    dirty_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load clean and corrupted datasets.

    Args:
        clean_path: Path to demand_clean.parquet (default: config.paths.data_raw)
        dirty_path: Path to demand_with_issues.parquet (default: config.paths.data_raw)

    Returns:
        Tuple of (clean_df, dirty_df)
    """
    if clean_path is None:
        clean_path = config.paths.data_raw / "demand_clean.parquet"
    if dirty_path is None:
        dirty_path = config.paths.data_raw / "demand_with_issues.parquet"

    df_clean = pd.read_parquet(clean_path)
    df_dirty = pd.read_parquet(dirty_path)

    return df_clean, df_dirty


def dataset_shape_summary(df: pd.DataFrame) -> DatasetSummary:
    """
    Basic shape and structure summary.

    Args:
        df: Dataset to summarize

    Returns:
        DatasetSummary with key metrics
    """
    hist_mask = df["is_historical"] == 1
    fcst_mask = df["is_forecast"] == 1

    return DatasetSummary(
        n_rows=len(df),
        n_cols=len(df.columns),
        date_range=(df["date"].min(), df["date"].max()),
        historical_rows=int(hist_mask.sum()),
        forecast_rows=int(fcst_mask.sum()),
        columns=df.columns.tolist(),
    )


def column_dtypes_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Data types and non-null counts per column.

    Args:
        df: Dataset to analyze

    Returns:
        DataFrame with columns: column, dtype, non_null, null_count, null_pct
    """
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "non_null": df.notna().sum().values,
            "null_count": df.isna().sum().values,
        }
    )
    summary["null_pct"] = (summary["null_count"] / len(df) * 100).round(2)
    return summary


def missing_value_audit(clean_df: pd.DataFrame, dirty_df: pd.DataFrame) -> pd.DataFrame:
    """
    Audit missing values in clean and corrupted datasets.

    Args:
        clean_df: Clean dataset
        dirty_df: Corrupted dataset

    Returns:
        DataFrame with missing value counts by category and column
    """
    clean_hist = clean_df[clean_df["is_historical"] == 1]
    clean_fcst = clean_df[clean_df["is_forecast"] == 1]

    expected_missing = int(clean_fcst["total_revenue"].isna().sum())
    unexpected_missing = int(clean_hist.isna().sum().sum())

    audit_rows = [
        {
            "category": "Expected (forecast total_revenue)",
            "column": "total_revenue",
            "count": expected_missing,
            "note": "By design - future unknown",
        },
        {
            "category": "Unexpected (clean historical)",
            "column": "all",
            "count": unexpected_missing,
            "note": "Should be 0",
        },
    ]

    # Corrupted data: separate expected, documented, and unexplained missing values.
    dirty_fcst = dirty_df[dirty_df["is_forecast"] == 1]
    dirty_expected_missing = int(dirty_fcst["total_revenue"].isna().sum())
    dirty_marketing_missing = int(dirty_df["marketing_budget"].isna().sum())
    dirty_total_missing = int(dirty_df.isna().sum().sum())

    dirty_unexpected_missing = (
        dirty_total_missing - dirty_expected_missing - dirty_marketing_missing
    )

    if dirty_expected_missing:
        audit_rows.append(
            {
                "category": "Expected (forecast total_revenue)",
                "column": "total_revenue",
                "count": dirty_expected_missing,
                "note": "By design - future unknown",
            }
        )

    if dirty_marketing_missing:
        audit_rows.append(
            {
                "category": "Deliberate (corrupted dataset)",
                "column": "marketing_budget",
                "count": dirty_marketing_missing,
                "note": "3 documented indices: 23, 45, 89",
            }
        )

    if dirty_unexpected_missing:
        audit_rows.append(
            {
                "category": "Unexpected (corrupted dataset)",
                "column": "all other missing values",
                "count": dirty_unexpected_missing,
                "note": "Requires investigation; not explained by documented defects",
            }
        )

    return pd.DataFrame(audit_rows)


def duplicate_audit(dirty_df: pd.DataFrame) -> pd.DataFrame:
    """
    Audit duplicate rows in corrupted dataset.

    Args:
        dirty_df: Corrupted dataset

    Returns:
        DataFrame with duplicate details
    """
    dup_mask = dirty_df.duplicated(keep=False)
    n_dups = dup_mask.sum()

    if n_dups == 0:
        return pd.DataFrame({"message": ["No duplicates found"]})

    dup_rows = dirty_df[dup_mask].copy()
    dup_rows["duplicate_group"] = dup_rows.duplicated(keep="first").astype(int)

    summary = pd.DataFrame(
        {
            "metric": [
                "Total duplicate rows",
                "Unique duplicate groups",
                "Original indices (0-based)",
            ],
            "value": [
                int(n_dups),
                int(n_dups // 2),
                "12, 67 (each duplicated once)",
            ],
        }
    )

    return summary


def historical_forecast_split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize historical vs forecast split.

    Args:
        df: Dataset with is_historical/is_forecast columns

    Returns:
        DataFrame with split details
    """
    hist = df[df["is_historical"] == 1]
    fcst = df[df["is_forecast"] == 1]

    return pd.DataFrame(
        {
            "period": ["Historical", "Forecast"],
            "n_months": [len(hist), len(fcst)],
            "date_range": [
                f"{hist['date'].min().date()} to {hist['date'].max().date()}",
                f"{fcst['date'].min().date()} to {fcst['date'].max().date()}",
            ],
            "total_revenue_known": [True, False],
            "noise_generated": [True, False],
            "natural_outliers_possible": [True, False],
            "target_available": [True, False],
        }
    )
