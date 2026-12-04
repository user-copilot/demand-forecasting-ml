"""
Macro factor calculations for Phase 5 scenario adjustments.

Implements pure calculation logic for macroeconomic factor impacts
using the Phase 5.1 configuration classes.
"""

from dataclasses import dataclass

from demand_forecast.scenarios.config import (
    MACRO_FACTORS,
    MacroConfig,
    ScenarioConfig,
)


@dataclass(frozen=True)
class MacroFactorContribution:
    """
    Individual macro factor contribution to market demand and marketing effectiveness.

    All values in percentage points (pp) for macro contributions,
    decimal for effective market demand/marketing effectiveness.
    """

    factor_name: str
    macro_score: int
    market_demand_pp: float
    marketing_effectiveness_pp: float


@dataclass(frozen=True)
class MacroImpactResult:
    """
    Complete macro impact calculation result.

    Distinguishes between raw macro-derived values and effective values
    (which may be replaced by manual overrides).
    """

    # Individual factor contributions (percentage points)
    factor_contributions: tuple[MacroFactorContribution, ...]

    # Raw aggregate macro impact before clipping (percentage points)
    raw_market_demand_pp: float
    raw_marketing_effectiveness_pp: float

    # Raw aggregate macro impact before clipping (decimal)
    raw_market_demand: float
    raw_marketing_effectiveness: float

    # Effective values after clipping and overrides (decimal)
    effective_market_demand: float
    effective_marketing_effectiveness: float

    # Whether manual overrides were applied
    market_demand_override_applied: bool
    marketing_effectiveness_override_applied: bool

    # Year, quarter and month for which this was calculated
    year: int
    quarter: int
    month: str | None = None


def calculate_factor_contributions(
    macro_config: MacroConfig,
    year: int,
    quarter: int,
    month: str | None = None,
) -> tuple[MacroFactorContribution, ...]:
    """
    Calculate individual factor contributions for a given year/quarter/month.

    Args:
        macro_config: MacroConfig with scores and impact matrix
        year: Year (e.g., 2026, 2027)
        quarter: Quarter 1-4
        month: Optional month string "YYYY-MM" for monthly override

    Returns:
        Tuple of MacroFactorContribution for each factor
    """
    contributions = []
    for factor in MACRO_FACTORS:
        score = macro_config.get_factor_score(factor, year, quarter, month)
        market_demand_pp = score * macro_config.impact_matrix[factor]["market_demand"]
        marketing_effectiveness_pp = (
            score * macro_config.impact_matrix[factor]["marketing_effectiveness"]
        )

        contributions.append(
            MacroFactorContribution(
                factor_name=factor,
                macro_score=score,
                market_demand_pp=market_demand_pp,
                marketing_effectiveness_pp=marketing_effectiveness_pp,
            )
        )

    return tuple(contributions)


def calculate_macro_impact(
    scenario_config: ScenarioConfig,
    year: int,
    quarter: int,
    month: str | None = None,
) -> MacroImpactResult:
    """
    Calculate complete macro impact for a scenario at a given year/quarter/month.

    This implements the approved calculation:
    - FactorContribution_pp = MacroScore × MatrixCoefficient
    - RawMarketDemand_pp = Sum(FactorContribution_pp)
    - RawMarketDemand = RawMarketDemand_pp / 100
    - Apply manual override if present (replaces raw calculated value)
    - Clip final result to [-0.10, +0.10]

    Args:
        scenario_config: Complete scenario configuration
        year: Year (e.g., 2026, 2027)
        quarter: Quarter 1-4
        month: Optional month string "YYYY-MM" for monthly override

    Returns:
        MacroImpactResult with full breakdown
    """
    # Get individual factor contributions
    contributions = calculate_factor_contributions(scenario_config.macro, year, quarter, month)

    # Aggregate raw macro impact (percentage points)
    raw_market_demand_pp = sum(c.market_demand_pp for c in contributions)
    raw_marketing_effectiveness_pp = sum(c.marketing_effectiveness_pp for c in contributions)

    # Convert to decimal
    raw_market_demand = raw_market_demand_pp / 100.0
    raw_marketing_effectiveness = raw_marketing_effectiveness_pp / 100.0

    # Check for manual overrides
    market_demand_override_applied = scenario_config.market_demand_override is not None
    marketing_effectiveness_override_applied = (
        scenario_config.marketing_effectiveness_override is not None
    )

    # Effective values before clipping: override takes precedence over raw macro-derived
    if market_demand_override_applied:
        assert scenario_config.market_demand_override is not None
        effective_market_demand_pre_clip = scenario_config.market_demand_override
    else:
        effective_market_demand_pre_clip = raw_market_demand

    if marketing_effectiveness_override_applied:
        assert scenario_config.marketing_effectiveness_override is not None
        effective_marketing_effectiveness_pre_clip = (
            scenario_config.marketing_effectiveness_override
        )
    else:
        effective_marketing_effectiveness_pre_clip = raw_marketing_effectiveness

    # Apply clipping to final effective values (after override)
    effective_market_demand = max(-0.10, min(0.10, effective_market_demand_pre_clip))
    effective_marketing_effectiveness = max(
        -0.10, min(0.10, effective_marketing_effectiveness_pre_clip)
    )

    return MacroImpactResult(
        factor_contributions=contributions,
        raw_market_demand_pp=raw_market_demand_pp,
        raw_marketing_effectiveness_pp=raw_marketing_effectiveness_pp,
        raw_market_demand=raw_market_demand,
        raw_marketing_effectiveness=raw_marketing_effectiveness,
        effective_market_demand=effective_market_demand,
        effective_marketing_effectiveness=effective_marketing_effectiveness,
        market_demand_override_applied=market_demand_override_applied,
        marketing_effectiveness_override_applied=marketing_effectiveness_override_applied,
        year=year,
        quarter=quarter,
        month=month,
    )
