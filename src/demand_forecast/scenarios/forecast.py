"""
Recursive scenario forecasting for Phase 5.3.

Generates independent recursive forecasts for each scenario
by combining GB model predictions with Phase 5.2 adjustments.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from demand_forecast.config import config
from demand_forecast.data.features import prepare_features
from demand_forecast.scenarios.adjustments import calculate_total_adjustment
from demand_forecast.scenarios.config import ScenarioConfig


@dataclass(frozen=True)
class MonthlyAdjustmentDetail:
    """Month-by-month adjustment decomposition for one scenario."""

    month: str  # "YYYY-MM"
    quarter: int
    gb_prediction: float
    total_adjustment: float
    final_adjustment: float
    cap_applied: bool
    # Full breakdown from Phase 5.2
    demand_marketing_effect: float
    demand_marketing_components: dict
    promo_effect: float
    promo_components: dict
    macro_impact: dict
    adjusted_revenue: float


@dataclass(frozen=True)
class ScenarioForecastResult:
    """Complete forecast result for one scenario."""

    scenario_name: str
    monthly_forecast: pd.DataFrame  # columns: date, forecast
    quarterly_forecast: pd.DataFrame
    annual_forecast: pd.DataFrame
    monthly_adjustments: tuple[MonthlyAdjustmentDetail, ...]


@dataclass(frozen=True)
class ScenarioForecastCollection:
    """All forecasts: original GB reference + 3 scenarios."""

    gb_reference: ScenarioForecastResult
    optimistic: ScenarioForecastResult
    base: ScenarioForecastResult
    pessimistic: ScenarioForecastResult


def _build_scenario_future_df(
    scenario: ScenarioConfig,
    original_future_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build scenario-specific future dataframe.

    Keeps all original future features identical to GB reference.
    The scenario's promotional deviation is applied ONLY through
    Phase 5.2 PromoEffect, not by modifying GB input features.

    Args:
        scenario: ScenarioConfig with PromoConfig
        original_future_df: Original future dataframe (is_forecast == 1)

    Returns:
        Copy of original_future_df (unchanged for GB feature generation)
    """
    # Return unchanged copy - GB features must be identical across scenarios
    # Promo deviation is handled in Phase 5.2 adjustment overlay
    return original_future_df.copy()


def _aggregate_quarterly(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts to quarterly."""
    df = monthly_forecast.copy()
    df["quarter"] = df["date"].dt.to_period("Q")
    quarterly = df.groupby("quarter")["forecast"].sum().reset_index()
    quarterly["quarter_str"] = quarterly["quarter"].astype(str)
    quarterly = quarterly[["quarter_str", "forecast"]].rename(
        columns={"quarter_str": "quarter", "forecast": "quarterly_forecast"}
    )
    return quarterly


def _aggregate_annual(monthly_forecast: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly forecasts to annual."""
    df = monthly_forecast.copy()
    df["year"] = df["date"].dt.year
    annual = df.groupby("year")["forecast"].sum().reset_index()
    annual = annual.rename(columns={"year": "year", "forecast": "annual_forecast"})
    return annual


def _run_recursive_forecast(
    historical_df: pd.DataFrame,
    future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
    adjustment_fn: Callable | None = None,
    **adjustment_kwargs,
) -> tuple[list[float], list[dict]]:
    """
    Core recursive forecast loop with proper feature construction.

    Uses previous predictions for lag/rolling features (correct recursive behavior).
    Optionally applies an adjustment function at each step.

    Args:
        historical_df: 94 months of observed historical data
        future_df: 14 months of future data with deterministic components
        model: Fitted model
        feature_names: Feature names from training
        horizon: Forecast horizon
        target_col: Target column name
        adjustment_fn: Optional function(prediction, step_info) -> adjusted_value
        **adjustment_kwargs: Additional kwargs for adjustment_fn

    Returns:
        Tuple of (predictions, adjustment_details_list)
    """
    # Initialize history with observed historical
    history = historical_df.copy()
    predictions = []
    adjustment_details = []

    # Maximum lag needed for feature computation
    max_lag = max(config.features.lags) if config.features.lags else 12

    for i in range(horizon):
        # Current forecast month
        current_date = future_df.iloc[i]["date"]
        month_str = current_date.strftime("%Y-%m")
        quarter = (current_date.month - 1) // 3 + 1
        year = current_date.year

        # Prepare features using history tail + current future row
        # This correctly uses previous predictions in history for lag/rolling features
        hist_tail = history.tail(max_lag)
        future_row = future_df.iloc[i : i + 1]
        combined = pd.concat([hist_tail, future_row], ignore_index=True)

        # Run full feature engineering
        step_features = prepare_features(combined, target_col)

        # Get features for the forecast step (last row)
        X_next = step_features.X.iloc[-1:].reindex(columns=feature_names, fill_value=0)

        # Model prediction
        gb_prediction = float(model.predict(X_next)[0])

        # Apply adjustment if provided
        step_info = {"month": month_str, "quarter": quarter, "year": year, "step": i}
        if adjustment_fn is not None:
            adjusted_revenue, adj_detail = adjustment_fn(
                gb_prediction, step_info, **adjustment_kwargs
            )
        else:
            adjusted_revenue = gb_prediction
            adj_detail = {}

        adjustment_details.append(
            {
                "month": month_str,
                "quarter": quarter,
                "year": year,
                "gb_prediction": gb_prediction,
                "adjusted_revenue": adjusted_revenue,
                **adj_detail,
            }
        )

        # Update history with adjusted prediction for next step's features
        new_row = future_row.copy()
        new_row[target_col] = adjusted_revenue
        new_row["is_historical"] = 1
        new_row["is_forecast"] = 0
        history = pd.concat([history, new_row], ignore_index=True)

        predictions.append(adjusted_revenue)

    return predictions, adjustment_details


def run_scenario_forecast(
    scenario: ScenarioConfig,
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> ScenarioForecastResult:
    """
    Generate recursive forecast for ONE scenario.

    Each scenario maintains its own independent recursive history.
    GB model features remain identical to reference; only the target
    history (lagged/rolling revenue) diverges per scenario.

    Args:
        scenario: ScenarioConfig (optimistic/base/pessimistic)
        historical_df: 94 months of observed historical data
        original_future_df: 14 months of original future data (is_forecast==1)
        model: Fitted GBForecaster (or RidgeForecaster)
        feature_names: Feature names from training
        horizon: Forecast months (14 for Nov 2026 – Dec 2027)
        target_col: Target column name

    Returns:
        ScenarioForecastResult with monthly forecasts and full adjustment decomposition.
    """
    # Build scenario future df (identical to original for GB features)
    scenario_future_df = _build_scenario_future_df(scenario, original_future_df)

    def apply_adjustment(gb_pred: float, step_info: dict, **kwargs) -> tuple[float, dict]:
        """Apply Phase 5.2 adjustment to GB prediction."""
        month_str = step_info["month"]
        quarter = step_info["quarter"]
        year = step_info["year"]

        # Get baseline budget for this month (from original data, before scenario deviation)
        # Pass directly to calculate_total_adjustment; validation happens there
        baseline_budget = original_future_df.iloc[step_info["step"]]["marketing_budget"]

        # Phase 5.2 adjustment
        adj_result = calculate_total_adjustment(
            scenario_config=scenario,
            year=year,
            quarter=quarter,
            month=month_str,
            baseline_budget=baseline_budget,
        )

        # Apply adjustment: adjusted = gb_pred * (1 + final_adjustment)
        adjusted = gb_pred * (1.0 + adj_result.final_adjustment)

        # Return adjusted value and decomposition detail
        detail = {
            "total_adjustment": adj_result.total_adjustment,
            "final_adjustment": adj_result.final_adjustment,
            "cap_applied": adj_result.cap_applied,
            "demand_marketing_effect": adj_result.demand_marketing.total_effect,
            "demand_marketing_components": {
                "demand_contribution": adj_result.demand_marketing.demand_contribution,
                "marketing_contribution": adj_result.demand_marketing.marketing_contribution,
                "interaction_contribution": adj_result.demand_marketing.interaction_contribution,
            },
            "promo_effect": adj_result.promo.promo_effect,
            "promo_components": {
                "budget_contribution": adj_result.promo.budget_contribution,
                "intensity_contribution": adj_result.promo.intensity_contribution,
            },
            "macro_impact": {
                "year": adj_result.macro_impact.year,
                "raw_market_demand": adj_result.macro_impact.raw_market_demand,
                "raw_marketing_effectiveness": adj_result.macro_impact.raw_marketing_effectiveness,
                "effective_market_demand": adj_result.macro_impact.effective_market_demand,
                "effective_marketing_effectiveness": adj_result.macro_impact.effective_marketing_effectiveness,
                "market_demand_override_applied": adj_result.macro_impact.market_demand_override_applied,
                "marketing_effectiveness_override_applied": adj_result.macro_impact.marketing_effectiveness_override_applied,
            },
        }
        return adjusted, detail

    # Run recursive forecast with adjustments
    predictions, adj_details = _run_recursive_forecast(
        historical_df=historical_df,
        future_df=scenario_future_df,
        model=model,
        feature_names=feature_names,
        horizon=horizon,
        target_col=target_col,
        adjustment_fn=apply_adjustment,
    )

    # Convert adjustment details to MonthlyAdjustmentDetail objects
    adjustments = tuple(
        MonthlyAdjustmentDetail(
            month=d["month"],
            quarter=d["quarter"],
            gb_prediction=d["gb_prediction"],
            total_adjustment=d["total_adjustment"],
            final_adjustment=d["final_adjustment"],
            cap_applied=d["cap_applied"],
            demand_marketing_effect=d["demand_marketing_effect"],
            demand_marketing_components=d["demand_marketing_components"],
            promo_effect=d["promo_effect"],
            promo_components=d["promo_components"],
            macro_impact=d["macro_impact"],
            adjusted_revenue=d["adjusted_revenue"],
        )
        for d in adj_details
    )

    # Build forecast DataFrames
    forecast_dates = scenario_future_df["date"].iloc[:horizon].values
    monthly_df = pd.DataFrame(
        {
            "date": forecast_dates,
            "forecast": predictions,
        }
    )

    quarterly_df = _aggregate_quarterly(monthly_df)
    annual_df = _aggregate_annual(monthly_df)

    return ScenarioForecastResult(
        scenario_name=scenario.name,
        monthly_forecast=monthly_df,
        quarterly_forecast=quarterly_df,
        annual_forecast=annual_df,
        monthly_adjustments=adjustments,
    )


def _run_gb_reference_forecast(
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    horizon: int = 14,
    target_col: str = "total_revenue",
) -> ScenarioForecastResult:
    """
    Run GB reference forecast with proper recursive feature construction.

    Uses the SAME recursive logic as scenarios but WITHOUT adjustments.
    This ensures Base scenario equivalence.
    """
    predictions, _ = _run_recursive_forecast(
        historical_df=historical_df,
        future_df=original_future_df,
        model=model,
        feature_names=feature_names,
        horizon=horizon,
        target_col=target_col,
        adjustment_fn=None,
    )

    forecast_dates = original_future_df["date"].iloc[:horizon].values
    monthly_df = pd.DataFrame(
        {
            "date": forecast_dates,
            "forecast": predictions,
        }
    )

    quarterly_df = _aggregate_quarterly(monthly_df)
    annual_df = _aggregate_annual(monthly_df)

    return ScenarioForecastResult(
        scenario_name="gb_reference",
        monthly_forecast=monthly_df,
        quarterly_forecast=quarterly_df,
        annual_forecast=annual_df,
        monthly_adjustments=(),
    )


def run_all_scenario_forecasts(
    historical_df: pd.DataFrame,
    original_future_df: pd.DataFrame,
    model,
    feature_names: list[str],
    scenarios: dict[str, ScenarioConfig] | None = None,
) -> ScenarioForecastCollection:
    """
    Generate all 4 forecasts: GB reference + Optimistic + Base + Pessimistic.

    GB reference uses proper recursive feature construction (same as scenarios).
    Three scenarios use independent recursive histories with Phase 5.2 adjustments.

    Args:
        historical_df: 94 months of observed historical data
        original_future_df: 14 months of original future data (is_forecast==1)
        model: Fitted GBForecaster (already trained)
        feature_names: Feature names from training
        scenarios: Optional dict of scenario configs (defaults to standard templates)

    Returns:
        ScenarioForecastCollection with all four forecasts.
    """
    from demand_forecast.scenarios.config import (
        create_base_scenario,
        create_optimistic_scenario,
        create_pessimistic_scenario,
    )

    if scenarios is None:
        scenarios = {
            "optimistic": create_optimistic_scenario(),
            "base": create_base_scenario(),
            "pessimistic": create_pessimistic_scenario(),
        }

    # 1. GB reference forecast (proper recursive, no adjustments)
    gb_ref_result = _run_gb_reference_forecast(
        historical_df=historical_df,
        original_future_df=original_future_df,
        model=model,
        feature_names=feature_names,
    )

    # 2. Three scenarios with independent recursive histories
    scenario_results = {}
    for name, scenario in scenarios.items():
        scenario_results[name] = run_scenario_forecast(
            scenario=scenario,
            historical_df=historical_df,
            original_future_df=original_future_df,
            model=model,
            feature_names=feature_names,
        )

    return ScenarioForecastCollection(
        gb_reference=gb_ref_result,
        optimistic=scenario_results["optimistic"],
        base=scenario_results["base"],
        pessimistic=scenario_results["pessimistic"],
    )
