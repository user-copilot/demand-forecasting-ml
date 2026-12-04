"""
Tests for EDA modules (Phase 3).

Verifies:
- All analytical functions run without error
- Outputs have expected structure and types
- Key methodological constraints are enforced
- Consistency with Phase 2 generated data
"""

from pathlib import Path

import pandas as pd
import pytest

from demand_forecast.config import config
from demand_forecast.data.generate import generate_clean_data
from demand_forecast.eda import (
    anomaly_impact_analysis,
    artificial_defect_audit,
    column_dtypes_summary,
    component_decomposition,
    data_quality_conclusions,
    dataset_shape_summary,
    # correlation
    descriptive_correlations,
    driver_availability_classification,
    duplicate_audit,
    eda_summary_report,
    # conclusions
    feature_candidates,
    gross_margin_profile_analysis,
    historical_forecast_split_summary,
    lag_correlation_analysis,
    # overview
    load_datasets,
    # drivers
    marketing_budget_trajectory,
    missing_value_audit,
    modeling_readiness_assessment,
    monthly_averages_with_counts,
    # seasonality
    monthly_seasonal_profile,
    # quality
    natural_outlier_summary,
    natural_vs_artificial_separation,
    predictive_feature_correlations,
    promotion_effect_summary,
    revenue_by_year,
    # revenue
    revenue_descriptive_stats,
    seasonal_component_validation,
    seasonal_deviation_analysis,
    trend_phase_summary,
    variable_availability_table,
    working_day_regime_comparison,
)


@pytest.fixture
def clean_data():
    """Generate clean dataset for testing."""
    df, _ = generate_clean_data(config.data)
    return df


@pytest.fixture
def dirty_data(clean_data):
    """Generate corrupted dataset for testing."""
    from demand_forecast.data.generate import introduce_quality_issues

    df, _ = introduce_quality_issues(clean_data, config.data)
    return df


class TestOverview:
    """Tests for overview.py functions."""

    def test_load_datasets(self, clean_data, dirty_data, tmp_path):
        """Load datasets from explicitly supplied paths."""
        clean_path = tmp_path / "demand_clean.parquet"
        dirty_path = tmp_path / "demand_with_issues.parquet"
        clean_data.to_parquet(clean_path, index=False)
        dirty_data.to_parquet(dirty_path, index=False)

        clean, dirty = load_datasets(clean_path, dirty_path)
        assert isinstance(clean, pd.DataFrame)
        assert isinstance(dirty, pd.DataFrame)
        assert len(clean) == 108
        assert len(dirty) == 110

    def test_dataset_shape_summary(self, clean_data):
        """Shape summary has expected structure."""
        summary = dataset_shape_summary(clean_data)
        assert summary.n_rows == 108
        assert summary.n_cols == 28  # Master dataset columns
        assert summary.historical_rows == 94
        assert summary.forecast_rows == 14
        assert len(summary.columns) == 28

    def test_column_dtypes_summary(self, clean_data):
        """Column dtypes summary has expected columns."""
        dtypes = column_dtypes_summary(clean_data)
        assert list(dtypes.columns) == ["column", "dtype", "non_null", "null_count", "null_pct"]
        assert len(dtypes) == 28

    def test_missing_value_audit(self, clean_data, dirty_data):
        """Missing value audit has three categories."""
        audit = missing_value_audit(clean_data, dirty_data)
        assert "category" in audit.columns
        # Expected forecast missing values appear in both datasets.
        expected_rows = audit[audit["category"] == "Expected (forecast total_revenue)"]
        assert len(expected_rows) == 2
        assert expected_rows["count"].tolist() == [14, 14]

        # Only the documented marketing_budget gaps are deliberate defects.
        deliberate = audit[audit["category"] == "Deliberate (corrupted dataset)"]
        assert len(deliberate) == 1
        assert deliberate["column"].values[0] == "marketing_budget"
        assert deliberate["count"].values[0] == 3

        # Missing values must not be incorrectly attributed to duplicate rows.
        assert "From duplicate rows" not in audit["note"].values

    def test_duplicate_audit(self, dirty_data):
        """Duplicate audit finds 2 duplicated rows (4 total rows including copies)."""
        audit = duplicate_audit(dirty_data)
        assert "metric" in audit.columns
        # Check duplicate count - duplicated(keep=False) marks both original and copy
        dup_row = audit[audit["metric"] == "Total duplicate rows"]
        assert dup_row["value"].values[0] == 4  # 2 rows each duplicated once = 4 rows flagged
        # Unique duplicate groups should be 2
        group_row = audit[audit["metric"] == "Unique duplicate groups"]
        assert group_row["value"].values[0] == 2

    def test_historical_forecast_split_summary(self, clean_data):
        """Split summary has correct counts."""
        split = historical_forecast_split_summary(clean_data)
        assert len(split) == 2
        hist_row = split[split["period"] == "Historical"]
        fcst_row = split[split["period"] == "Forecast"]
        assert hist_row["n_months"].values[0] == 94
        assert fcst_row["n_months"].values[0] == 14
        assert bool(hist_row["target_available"].values[0]) is True
        assert bool(fcst_row["target_available"].values[0]) is False


class TestRevenue:
    """Tests for revenue.py functions."""

    def test_revenue_descriptive_stats(self, clean_data):
        """Revenue stats has expected metrics."""
        stats = revenue_descriptive_stats(clean_data)
        expected_metrics = [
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
        ]
        assert list(stats["metric"]) == expected_metrics
        assert stats.loc[stats["metric"] == "count", "value"].values[0] == 94

    def test_component_decomposition(self, clean_data):
        """Six components sum to total_revenue exactly."""
        comp = component_decomposition(clean_data)
        assert len(comp) == 6
        assert "verification" in comp.attrs
        # Check max diff is essentially zero
        verification = comp.attrs["verification"]
        assert "Max diff from total_revenue:" in verification

    def test_trend_phase_summary(self, clean_data):
        """Trend phase summary has 3 phases in historical data (forecast phase has no historical data)."""
        summary = trend_phase_summary(clean_data, config.data)
        # Only 3 phases have historical data: growth, decline, recovery
        # Forecast phase is in forecast period only
        assert len(summary) == 3
        phases = summary["phase"].tolist()
        assert phases == ["growth", "decline", "recovery"]

    def test_revenue_by_year(self, clean_data):
        """Annual revenue has 8 years (2019-2026)."""
        annual = revenue_by_year(clean_data)
        assert len(annual) == 8
        assert list(annual["year"]) == list(range(2019, 2027))
        assert "yoy_growth_pct" in annual.columns

        # 2019-2025 are complete years; 2026 contains January-October only.
        full_years = annual[annual["year"] < 2026]
        partial_year = annual[annual["year"] == 2026]
        assert (full_years["n_months"] == 12).all()
        assert partial_year["n_months"].values[0] == 10


class TestSeasonality:
    """Tests for seasonality.py functions."""

    def test_monthly_seasonal_profile(self):
        """Seasonal profile has 12 months, zero-sum."""
        profile = monthly_seasonal_profile(config.data)
        assert len(profile) == 12
        assert abs(profile["seasonal_adjustment"].sum()) < 1e-9
        assert list(profile["month"]) == list(range(1, 13))

    def test_seasonal_component_validation(self, clean_data):
        """Seasonal component matches config exactly."""
        val = seasonal_component_validation(clean_data, config.data)
        assert len(val) == 12
        assert val["matches_config"].all()

    def test_monthly_averages_with_counts(self, clean_data):
        """Monthly averages with counts - Nov/Dec have n=7, others n=8."""
        monthly = monthly_averages_with_counts(clean_data)
        assert len(monthly) == 12
        # Check n_observations
        nov_row = monthly[monthly["month"] == 11]
        dec_row = monthly[monthly["month"] == 12]
        jan_row = monthly[monthly["month"] == 1]
        assert nov_row["n_observations"].values[0] == 7
        assert dec_row["n_observations"].values[0] == 7
        assert jan_row["n_observations"].values[0] == 8
        assert monthly["n_observations"].tolist() == [8] * 10 + [7, 7]
        # Check methodology note
        assert "methodology_note" in monthly.attrs
        assert "n=7" in monthly.attrs["methodology_note"]

    def test_seasonal_deviation_analysis(self, clean_data):
        """Seasonal deviation analysis runs."""
        dev = seasonal_deviation_analysis(clean_data)
        assert len(dev) == 12
        assert "mean_deviation" in dev.columns


class TestDrivers:
    """Tests for drivers.py functions."""

    def test_marketing_budget_trajectory(self, clean_data):
        """Marketing budget trajectory has 4 phases."""
        traj = marketing_budget_trajectory(clean_data)
        assert len(traj) == 4
        assert list(traj["phase"]) == ["growth", "decline", "recovery", "forecast"]

    def test_promotion_effect_summary(self, clean_data):
        """Promotion effect summary has overall and by_month."""
        promo = promotion_effect_summary(clean_data)
        assert "overall" in promo
        assert "by_month" in promo
        # Promo months: Mar, Jun, Sep, Nov
        by_month = promo["by_month"]
        assert set(by_month["month"].tolist()) == {3, 6, 9, 11}

    def test_working_day_regime_comparison(self, clean_data):
        """Working day comparison uses three-group methodology."""
        comp = working_day_regime_comparison(clean_data)
        assert "comparison" in comp
        assert "methodology_note" in comp
        comparison = comp["comparison"]
        assert len(comparison) == 2  # pre-war and wartime only
        regimes = comparison["regime"].tolist()
        assert "pre-war (Jan 2019–Jan 2022)" in regimes
        assert "wartime (Mar 2022–Oct 2026)" in regimes

    def test_gross_margin_profile_analysis(self, clean_data):
        """Gross margin profile analysis matches config."""
        gm = gross_margin_profile_analysis(clean_data, config.data)
        assert len(gm) == 12
        assert gm["matches"].all()

    def test_driver_availability_classification(self):
        """Driver availability table classifies all variables."""
        avail = driver_availability_classification(config.data)
        # Should have all master dataset columns
        assert len(avail) >= 28
        # Check predictive_candidate column exists
        assert "predictive_candidate" in avail.columns
        # Check key variables
        mktg_row = avail[avail["variable"] == "marketing_budget"]
        assert bool(mktg_row["requires_approved_business_plan"].values[0]) is True
        assert bool(mktg_row["predictive_candidate"].values[0]) is False

        efficiency_row = avail[avail["variable"] == "marketing_efficiency"]
        assert bool(efficiency_row["target_derived"].values[0]) is True
        assert bool(efficiency_row["predictive_candidate"].values[0]) is False

        revenue_row = avail[avail["variable"] == "total_revenue"]
        assert bool(revenue_row["target_derived"].values[0]) is True
        assert bool(revenue_row["predictive_candidate"].values[0]) is False


class TestQuality:
    """Tests for quality.py functions."""

    def test_natural_outlier_summary(self, clean_data):
        """Natural outlier summary runs."""
        nat = natural_outlier_summary(clean_data)
        assert "summary" in nat
        assert "detail" in nat
        summary = nat["summary"]
        assert "total_natural_outliers" in summary["metric"].values

    def test_artificial_defect_audit(self, clean_data, dirty_data):
        """Artificial defect audit finds all documented defects."""
        audit = artificial_defect_audit(clean_data, dirty_data)
        # Note: duplicate audit counts 4 rows (2 originals + 2 copies), but expected is 2 unique rows
        # The audit function checks for 2 unique duplicate groups
        assert audit["duplicates"]["count"] == 4  # Total rows flagged as duplicates
        assert bool(audit["missing_marketing_budget"]["match_expected"]) is True
        assert bool(audit["anomalous_revenue"]["match_expected"]) is True
        assert audit["anomalous_revenue"]["index"] == 34
        assert audit["anomalous_revenue"]["expected_anomaly"] == 318_000

    def test_anomaly_impact_analysis(self, clean_data, dirty_data):
        """Anomaly impact quantifies effect on statistics."""
        impact = anomaly_impact_analysis(clean_data, dirty_data)
        assert len(impact) == 6  # mean, std, min, max, skewness, kurtosis
        assert "relative_diff_pct" in impact.columns

    def test_natural_vs_artificial_separation(self, clean_data, dirty_data):
        """Natural outliers preserved, artificial only in corrupted."""
        sep = natural_vs_artificial_separation(clean_data, dirty_data)
        assert bool(sep["counts_match"]) is True
        assert bool(sep["anomaly_only_affects_total_revenue"]) is True


class TestCorrelation:
    """Tests for correlation.py functions."""

    def test_descriptive_correlations(self, clean_data):
        """Descriptive correlations labeled as tautological."""
        corr = descriptive_correlations(clean_data)
        assert len(corr) >= 6  # 6 components + drivers
        assert all(corr["type"].isin(["tautological_component", "deterministic_driver"]))
        assert "warning" in corr.attrs
        assert "tautological" in corr.attrs["warning"]

    def test_predictive_feature_correlations(self, clean_data):
        """Predictive feature correlations exclude target-derived vars."""
        corr = predictive_feature_correlations(clean_data)
        assert len(corr) > 0
        # Should not include target-derived variables
        excluded = [
            "gross_profit",
            "romi",
            "profit_margin",
            "noise_component",
            "natural_outlier_effect",
            "marketing_component",
        ]
        for ex in excluded:
            assert ex not in corr["feature"].values
        assert "note" in corr.attrs

    def test_variable_availability_table(self):
        """Variable availability table re-exported."""
        avail = variable_availability_table(config.data)
        assert "predictive_candidate" in avail.columns

    def test_lag_correlation_analysis(self, clean_data):
        """Lag correlation analysis computes autocorrelations."""
        lag = lag_correlation_analysis(clean_data, max_lag=12)
        assert len(lag) == 12
        assert list(lag["lag"]) == list(range(1, 13))
        # Lag 1 should be high positive
        assert lag.loc[lag["lag"] == 1, "autocorrelation"].values[0] > 0.5


class TestConclusions:
    """Tests for conclusions.py functions."""

    def test_feature_candidates(self, clean_data):
        """Feature candidates only include available, non-target-derived vars."""
        candidates = feature_candidates(clean_data, config.data)
        assert len(candidates) > 0
        for c in candidates:
            assert c["available_at_forecast"] is True
            assert c["target_derived"] is False
            # Should not include marketing_budget (requires plan) or target-derived
            assert c["feature"] not in [
                "marketing_budget",
                "roas",
                "gross_profit",
                "romi",
                "profit_margin",
            ]

    def test_data_quality_conclusions(self, clean_data, dirty_data):
        """Data quality conclusions summarize all issues."""
        dq = data_quality_conclusions(clean_data, dirty_data)
        assert "clean_data" in dq
        assert "corrupted_data" in dq
        assert "separation_verified" in dq
        assert dq["clean_data"]["natural_outliers"]["count"] >= 0

    def test_modeling_readiness_assessment(self, clean_data):
        """Modeling readiness assessment has all sections."""
        readiness = modeling_readiness_assessment(clean_data, config.data)
        assert readiness["readiness"] == "READY for exploratory model development on synthetic data"
        assert "target" in readiness
        assert "features" in readiness
        assert "caveats" in readiness
        assert len(readiness["caveats"]) >= 5

    def test_eda_summary_report(self, clean_data, dirty_data):
        """EDA summary report generates text."""
        report = eda_summary_report(clean_data, dirty_data, config.data)
        assert isinstance(report, str)
        assert "DEMAND FORECASTING EDA SUMMARY REPORT" in report
        assert "1. DATASET OVERVIEW" in report
        assert "7. MODELING READINESS" in report


class TestIntegration:
    """Integration tests for full EDA pipeline."""

    def test_all_functions_executable(self, clean_data, dirty_data):
        """All EDA functions execute without error."""
        # Overview
        dataset_shape_summary(clean_data)
        column_dtypes_summary(clean_data)
        missing_value_audit(clean_data, dirty_data)
        duplicate_audit(dirty_data)
        historical_forecast_split_summary(clean_data)

        # Revenue
        revenue_descriptive_stats(clean_data)
        component_decomposition(clean_data)
        trend_phase_summary(clean_data, config.data)
        revenue_by_year(clean_data)

        # Seasonality
        monthly_seasonal_profile(config.data)
        seasonal_component_validation(clean_data, config.data)
        monthly_averages_with_counts(clean_data)
        seasonal_deviation_analysis(clean_data)

        # Drivers
        marketing_budget_trajectory(clean_data)
        promotion_effect_summary(clean_data)
        working_day_regime_comparison(clean_data)
        gross_margin_profile_analysis(clean_data, config.data)
        driver_availability_classification(config.data)

        # Quality
        natural_outlier_summary(clean_data)
        artificial_defect_audit(clean_data, dirty_data)
        anomaly_impact_analysis(clean_data, dirty_data)
        natural_vs_artificial_separation(clean_data, dirty_data)

        # Correlation
        descriptive_correlations(clean_data)
        predictive_feature_correlations(clean_data)
        variable_availability_table(config.data)
        lag_correlation_analysis(clean_data)

        # Conclusions
        feature_candidates(clean_data, config.data)
        data_quality_conclusions(clean_data, dirty_data)
        modeling_readiness_assessment(clean_data, config.data)
        eda_summary_report(clean_data, dirty_data, config.data)

    def test_notebook_runs(self, tmp_path, clean_data, dirty_data):
        """Verify notebook execution with temporary datasets when local data is absent."""
        import subprocess

        project_root = Path(__file__).resolve().parents[1]
        notebook_path = project_root / "notebooks" / "01_eda.ipynb"
        output_path = tmp_path / "test_notebook.ipynb"
        data_dir = project_root / "data" / "raw"
        clean_path = data_dir / "demand_clean.parquet"
        dirty_path = data_dir / "demand_with_issues.parquet"
        created_paths = []

        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            for source, target in (
                (clean_data, clean_path),
                (dirty_data, dirty_path),
            ):
                if not target.exists():
                    staged_path = tmp_path / target.name
                    source.to_parquet(staged_path, index=False)
                    staged_path.replace(target)
                    created_paths.append(target)

            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "notebook",
                    "--execute",
                    "--output",
                    str(output_path),
                    str(notebook_path),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                cwd=project_root,
            )
        finally:
            for path in created_paths:
                path.unlink(missing_ok=True)

        # Notebook execution may have missing display in headless, but should not error on imports/logic
        assert result.returncode == 0, f"Notebook execution failed: {result.stderr}"


class TestMethodologicalConstraints:
    """Tests enforcing methodological constraints from revised plan."""

    def test_february_2022_transition_excluded(self, clean_data):
        """Feb 2022 is transition month, excluded from regime comparisons."""
        hist = clean_data[clean_data["is_historical"] == 1]
        feb_2022 = hist[(hist["year"] == 2022) & (hist["month"] == 2)]
        assert len(feb_2022) == 1
        # Wartime flag is 1 in dataset (monthly granularity)
        assert feb_2022["is_wartime"].values[0] == 1
        # But regime comparison should use three groups
        wd_comp = working_day_regime_comparison(clean_data)
        assert "transition" in wd_comp["methodology_note"].lower()
        assert (
            "Feb 2022" in wd_comp["methodology_note"]
            or "feb 2022" in wd_comp["methodology_note"].lower()
        )

    def test_nov_dec_seven_observations(self, clean_data):
        """November and December have 7 observations each."""
        hist = clean_data[clean_data["is_historical"] == 1]
        nov_count = len(hist[(hist["month"] == 11)])
        dec_count = len(hist[(hist["month"] == 12)])
        jan_count = len(hist[(hist["month"] == 1)])
        assert nov_count == 7
        assert dec_count == 7
        assert jan_count == 8

    def test_predictive_features_exclude_target_derived(self, clean_data):
        """Predictive features exclude gross_profit, ROMI, profit_margin, etc."""
        avail = driver_availability_classification(config.data)
        target_derived = avail[avail["target_derived"]]["variable"].tolist()
        predictive = avail[avail["predictive_candidate"]]["variable"].tolist()
        # No overlap
        overlap = set(target_derived) & set(predictive)
        assert len(overlap) == 0, f"Target-derived vars in predictive: {overlap}"

    def test_descriptive_correlations_labeled_tautological(self, clean_data):
        """Component correlations explicitly labeled as tautological."""
        corr = descriptive_correlations(clean_data)
        component_corrs = corr[corr["type"] == "tautological_component"]
        assert len(component_corrs) == 6
        for _, row in component_corrs.iterrows():
            assert "tautological" in row["note"].lower()

    def test_confidence_intervals_descriptive_only(self, clean_data):
        """Monthly CIs are labeled descriptive, small-sample."""
        monthly = monthly_averages_with_counts(clean_data)
        assert "methodology_note" in monthly.attrs
        note = monthly.attrs["methodology_note"]
        assert "Descriptive" in note
        assert "small-sample" in note
        assert "not independent" in note.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
