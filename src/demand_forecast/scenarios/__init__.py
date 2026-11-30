"""
Scenario configuration package for Phase 5 demand forecasting.

Provides dataclasses and templates for macroeconomic, promotional,
and sensitivity scenario configurations, plus calculation modules
for macro factors and scenario adjustments.
"""

from demand_forecast.scenarios.adjustments import (
    DemandMarketingResult,
    PromoResult,
    TotalAdjustmentResult,
    calculate_demand_marketing_effect,
    calculate_promo_effect,
    calculate_total_adjustment,
)
from demand_forecast.scenarios.config import (
    BUDGET_DEVIATION_RANGE,
    DEFAULT_IMPACT_MATRIX,
    DEFAULT_INTENSITY_CONVERSION_COEFF,
    DEFAULT_SCENARIOS,
    DEMAND_SENSITIVITY_RANGE,
    INTENSITY_CONVERSION_COEFF_RANGE,
    INTERACTION_K_RANGE,
    MACRO_FACTORS,
    MARKET_DEMAND_RANGE,
    MARKETING_EFFECTIVENESS_RANGE,
    MARKETING_SENSITIVITY_RANGE,
    PROMO_SENSITIVITY_RANGE,
    # Constants
    VALID_MACRO_SCORES,
    VALID_PROMO_INTENSITY,
    # Dataclasses
    MacroConfig,
    PromoConfig,
    ScenarioConfig,
    SensitivityConfig,
    create_base_scenario,
    # Scenario templates
    create_optimistic_scenario,
    create_pessimistic_scenario,
    get_scenario,
)
from demand_forecast.scenarios.factors import (
    MacroFactorContribution,
    MacroImpactResult,
    calculate_factor_contributions,
    calculate_macro_impact,
)
from demand_forecast.scenarios.forecast import (
    MonthlyAdjustmentDetail,
    ScenarioForecastCollection,
    ScenarioForecastResult,
    run_all_scenario_forecasts,
    run_scenario_forecast,
)

__all__ = [
    # Config constants
    "VALID_MACRO_SCORES",
    "VALID_PROMO_INTENSITY",
    "MACRO_FACTORS",
    "DEFAULT_IMPACT_MATRIX",
    "DEMAND_SENSITIVITY_RANGE",
    "MARKETING_SENSITIVITY_RANGE",
    "INTERACTION_K_RANGE",
    "PROMO_SENSITIVITY_RANGE",
    "MARKET_DEMAND_RANGE",
    "MARKETING_EFFECTIVENESS_RANGE",
    "BUDGET_DEVIATION_RANGE",
    "DEFAULT_INTENSITY_CONVERSION_COEFF",
    "INTENSITY_CONVERSION_COEFF_RANGE",
    # Config dataclasses
    "MacroConfig",
    "PromoConfig",
    "SensitivityConfig",
    "ScenarioConfig",
    # Config scenario templates
    "create_optimistic_scenario",
    "create_base_scenario",
    "create_pessimistic_scenario",
    "DEFAULT_SCENARIOS",
    "get_scenario",
    # Factors
    "MacroFactorContribution",
    "MacroImpactResult",
    "calculate_factor_contributions",
    "calculate_macro_impact",
    # Adjustments
    "DemandMarketingResult",
    "PromoResult",
    "TotalAdjustmentResult",
    "calculate_demand_marketing_effect",
    "calculate_promo_effect",
    "calculate_total_adjustment",
    # Forecast (Phase 5.3)
    "MonthlyAdjustmentDetail",
    "ScenarioForecastResult",
    "ScenarioForecastCollection",
    "run_scenario_forecast",
    "run_all_scenario_forecasts",
]
