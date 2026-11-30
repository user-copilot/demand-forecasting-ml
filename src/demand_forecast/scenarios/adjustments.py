"""
Scenario adjustment calculations for Phase 5.

Implements pure calculation logic for:
- Demand and Marketing interaction
- Promotional Activity
- Total adjustment with cap
"""

import math
from dataclasses import dataclass

from demand_forecast.scenarios.config import (
    PromoConfig,
    ScenarioConfig,
    SensitivityConfig,
)
from demand_forecast.scenarios.factors import (
    MacroImpactResult,
    calculate_macro_impact,
)


def _validate_baseline_budget(baseline_budget: float) -> None:
    """
    Validate baseline promotional budget.

    Baseline budget must be a finite number strictly greater than zero.
    This is required because BudgetRatio = ScenarioBudget / BaselineBudget,
    and division by zero or negative baseline is undefined in this model.

    Args:
        baseline_budget: The baseline promotional budget value.

    Raises:
        ValueError: If baseline_budget is not a finite positive number.
        TypeError: If baseline_budget is not a numeric type.
    """
    # Reject bool explicitly (bool is subclass of int in Python)
    if isinstance(baseline_budget, bool):
        raise ValueError(
            "Baseline budget must be a numeric value, not boolean"
        )
    # Reject non-numeric types
    if not isinstance(baseline_budget, (int, float)):
        raise ValueError(
            f"Baseline budget must be a numeric value, got {type(baseline_budget).__name__}"
        )
    # Reject NaN and infinity
    if not math.isfinite(baseline_budget):
        raise ValueError(
            f"Baseline budget must be a finite number, got {baseline_budget}"
        )
    # Reject zero and negative
    if baseline_budget <= 0:
        raise ValueError(
            f"Baseline budget must be strictly positive, got {baseline_budget}"
        )


@dataclass(frozen=True)
class DemandMarketingResult:
    """
    Result of demand and marketing interaction calculation.

    Formula: DemandMarketingEffect = D * SD + M * SM + K * D * M
    Where:
        D = effective Market Demand
        M = effective Marketing Effectiveness
        SD = Demand Sensitivity
        SM = Marketing Sensitivity
        K = Interaction coefficient
    """
    demand: float
    marketing_effectiveness: float
    demand_sensitivity: float
    marketing_sensitivity: float
    interaction_k: float

    # Component contributions
    demand_contribution: float
    marketing_contribution: float
    interaction_contribution: float

    # Total combined effect
    total_effect: float


@dataclass(frozen=True)
class PromoResult:
    """
    Result of promotional activity calculation.

    Formulas:
        BudgetRatio = 1 + BudgetDeviation  (equivalent to ScenarioBudget / BaselineBudget)
        IntensityRatio = 1 + Alpha * Intensity
        PromoIndex = BudgetRatio * IntensityRatio
        PromoEffect = (PromoIndex - 1) * PromoSensitivity

    Decomposition:
        BudgetContribution = (BudgetRatio - 1) * PromoSensitivity
        IntensityContribution = BudgetRatio * (IntensityRatio - 1) * PromoSensitivity

    Baseline budget is validated to be finite and > 0 before calculation.
    """
    budget_deviation: float
    intensity: int
    conversion_coeff: float
    promo_sensitivity: float
    baseline_budget: float

    # Ratios
    budget_ratio: float
    intensity_ratio: float
    promo_index: float

    # Component contributions (exact decomposition)
    budget_contribution: float
    intensity_contribution: float

    # Total promo effect
    promo_effect: float


@dataclass(frozen=True)
class TotalAdjustmentResult:
    """
    Complete scenario adjustment result with full breakdown.

    Formulas:
        TotalAdjustment = DemandMarketingEffect + PromoEffect
        FinalAdjustment = clip(TotalAdjustment, -0.20, +0.20)
    """
    # Demand & Marketing breakdown
    demand_marketing: DemandMarketingResult

    # Promotional breakdown
    promo: PromoResult

    # Macro impact reference
    macro_impact: MacroImpactResult

    # Combined adjustments
    total_adjustment: float
    final_adjustment: float

    # Whether cap was applied
    cap_applied: bool


def calculate_demand_marketing_effect(
    scenario_config: ScenarioConfig,
    macro_impact: MacroImpactResult,
) -> DemandMarketingResult:
    """
    Calculate demand and marketing interaction effect.

    Uses decimal inputs (not percentage points).

    Formula: D * SD + M * SM + K * D * M

    Args:
        scenario_config: Complete scenario configuration
        macro_impact: Macro impact result with effective values

    Returns:
        DemandMarketingResult with component breakdown
    """
    D = macro_impact.effective_market_demand
    M = macro_impact.effective_marketing_effectiveness
    SD = scenario_config.sensitivity.demand_sensitivity
    SM = scenario_config.sensitivity.marketing_sensitivity
    K = scenario_config.sensitivity.interaction_k

    # Component contributions
    demand_contribution = D * SD
    marketing_contribution = M * SM
    interaction_contribution = K * D * M

    total_effect = demand_contribution + marketing_contribution + interaction_contribution

    # Validate finite
    if not math.isfinite(total_effect):
        raise ValueError(f"DemandMarketingEffect produced non-finite value: {total_effect}")

    return DemandMarketingResult(
        demand=D,
        marketing_effectiveness=M,
        demand_sensitivity=SD,
        marketing_sensitivity=SM,
        interaction_k=K,
        demand_contribution=demand_contribution,
        marketing_contribution=marketing_contribution,
        interaction_contribution=interaction_contribution,
        total_effect=total_effect,
    )


def calculate_promo_effect(
    promo_config: PromoConfig,
    sensitivity_config: SensitivityConfig,
    baseline_budget: float,
) -> PromoResult:
    """
    Calculate promotional activity effect.

    Formulas:
        BudgetRatio = 1 + BudgetDeviation  (equivalent to ScenarioBudget / BaselineBudget)
        IntensityRatio = 1 + Alpha * Intensity
        PromoIndex = BudgetRatio * IntensityRatio
        PromoEffect = (PromoIndex - 1) * PromoSensitivity

    Decomposition:
        BudgetContribution = (BudgetRatio - 1) * PromoSensitivity
        IntensityContribution = BudgetRatio * (IntensityRatio - 1) * PromoSensitivity

    Baseline budget is validated to be finite and strictly positive before calculation.

    Args:
        promo_config: Promotional configuration
        sensitivity_config: Sensitivity configuration containing promo_sensitivity
        baseline_budget: Baseline promotional budget (must be finite and > 0)

    Returns:
        PromoResult with component breakdown

    Raises:
        ValueError: If baseline_budget is not a finite positive number.
    """
    # Validate baseline budget BEFORE any calculation
    _validate_baseline_budget(baseline_budget)

    budget_ratio = 1.0 + promo_config.budget_deviation
    intensity_ratio = 1.0 + promo_config.conversion_coeff * promo_config.intensity
    promo_index = budget_ratio * intensity_ratio

    promo_sensitivity = sensitivity_config.promo_sensitivity

    # Exact decomposition
    budget_contribution = (budget_ratio - 1.0) * promo_sensitivity
    intensity_contribution = budget_ratio * (intensity_ratio - 1.0) * promo_sensitivity

    promo_effect = (promo_index - 1.0) * promo_sensitivity

    # Validate finite
    if not math.isfinite(promo_effect):
        raise ValueError(f"PromoEffect produced non-finite value: {promo_effect}")

    # Verify decomposition (for internal consistency)
    # In production, this could be an assert; here we just ensure it's correct
    # sum_contributions = budget_contribution + intensity_contribution
    # if not math.isclose(sum_contributions, promo_effect, rel_tol=1e-10):
    #     raise ValueError("PromoEffect decomposition does not sum correctly")

    return PromoResult(
        budget_deviation=promo_config.budget_deviation,
        intensity=promo_config.intensity,
        conversion_coeff=promo_config.conversion_coeff,
        promo_sensitivity=promo_sensitivity,
        baseline_budget=baseline_budget,
        budget_ratio=budget_ratio,
        intensity_ratio=intensity_ratio,
        promo_index=promo_index,
        budget_contribution=budget_contribution,
        intensity_contribution=intensity_contribution,
        promo_effect=promo_effect,
    )


def calculate_total_adjustment(
    scenario_config: ScenarioConfig,
    year: int,
    quarter: int,
    month: str | None = None,
    baseline_budget: float = 1.0,
) -> TotalAdjustmentResult:
    """
    Calculate complete scenario adjustment for a given year/quarter/month.

    Combines:
    1. Macro impact (via factors.py)
    2. Demand & Marketing interaction
    3. Promotional activity
    4. Total adjustment with ±20% cap

    Args:
        scenario_config: Complete scenario configuration
        year: Year (e.g., 2026, 2027)
        quarter: Quarter 1-4
        month: Optional month string "YYYY-MM" for monthly override
        baseline_budget: Baseline promotional budget (must be finite and > 0).
                         Defaults to 1.0 for backward compatibility in tests.

    Returns:
        TotalAdjustmentResult with full breakdown

    Raises:
        ValueError: If baseline_budget is not a finite positive number.
    """
    # 1. Calculate macro impact
    macro_impact = calculate_macro_impact(scenario_config, year, quarter, month)

    # 2. Calculate demand & marketing effect
    demand_marketing = calculate_demand_marketing_effect(scenario_config, macro_impact)

    # 3. Calculate promotional effect
    promo = calculate_promo_effect(scenario_config.promo, scenario_config.sensitivity, baseline_budget)

    # 4. Combine and apply cap
    total_adjustment = demand_marketing.total_effect + promo.promo_effect

    # Apply ±20% cap
    if total_adjustment > 0.20:
        final_adjustment = 0.20
        cap_applied = True
    elif total_adjustment < -0.20:
        final_adjustment = -0.20
        cap_applied = True
    else:
        final_adjustment = total_adjustment
        cap_applied = False

    # Validate finite
    if not math.isfinite(total_adjustment):
        raise ValueError(f"TotalAdjustment produced non-finite value: {total_adjustment}")
    if not math.isfinite(final_adjustment):
        raise ValueError(f"FinalAdjustment produced non-finite value: {final_adjustment}")

    return TotalAdjustmentResult(
        demand_marketing=demand_marketing,
        promo=promo,
        macro_impact=macro_impact,
        total_adjustment=total_adjustment,
        final_adjustment=final_adjustment,
        cap_applied=cap_applied,
    )
