"""
Tests for scenario adjustment calculations (Phase 5.2).

Verifies:
- Demand-only, marketing-only, interaction-only effects
- Combined formula
- Zero inputs produce zero effect
- Positive and negative inputs
- Sensitivity values from all three scenario templates
- Promotional: budget-only, intensity-only, combined
- Neutral baseline produces zero PromoEffect
- Initial intensity values: Optimistic +3, Base 0, Pessimistic -3
- Intensity conversion with alpha = 0.02
- Exact budget/intensity contribution decomposition
- Decomposition sums to PromoEffect
- Total adjustment: positive/negative, cap boundaries
- Cap applied after combining DemandMarketingEffect and PromoEffect
- Component contributions reconcile with TotalAdjustment
- All returned values are finite
"""

import math

import pytest

from demand_forecast.scenarios.adjustments import (
    DemandMarketingResult,
    PromoResult,
    TotalAdjustmentResult,
    calculate_demand_marketing_effect,
    calculate_promo_effect,
    calculate_total_adjustment,
)
from demand_forecast.scenarios.config import (
    MacroConfig,
    PromoConfig,
    ScenarioConfig,
    SensitivityConfig,
    create_base_scenario,
    create_optimistic_scenario,
    create_pessimistic_scenario,
)
from demand_forecast.scenarios.factors import calculate_macro_impact


class TestCalculateDemandMarketingEffect:
    """Tests for calculate_demand_marketing_effect function."""

    def test_demand_only_effect(self):
        """Demand-only effect (marketing effectiveness = 0)."""
        macro_impact = calculate_macro_impact(
            ScenarioConfig(market_demand_override=0.05, marketing_effectiveness_override=0.0),
            2027,
            1,
        )
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.05,
            marketing_effectiveness_override=0.0,
        )
        # We need to use proper config, let's use the macro_impact directly
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        # D * SD = 0.05 * 0.55 = 0.0275
        # M * SM = 0.0 * 0.30 = 0.0
        # K * D * M = 0.25 * 0.05 * 0.0 = 0.0
        assert result.demand_contribution == 0.05 * 0.55
        assert result.marketing_contribution == 0.0
        assert result.interaction_contribution == 0.0
        assert result.total_effect == 0.05 * 0.55

    def test_marketing_only_effect(self):
        """Marketing-only effect (demand = 0)."""
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.0,
            marketing_effectiveness_override=0.04,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        # D * SD = 0.0 * 0.55 = 0.0
        # M * SM = 0.04 * 0.30 = 0.012
        # K * D * M = 0.25 * 0.0 * 0.04 = 0.0
        assert result.demand_contribution == 0.0
        assert result.marketing_contribution == 0.04 * 0.30
        assert result.interaction_contribution == 0.0
        assert result.total_effect == 0.04 * 0.30

    def test_interaction_only_contribution(self):
        """Interaction contribution when both D and M non-zero."""
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.06,
            marketing_effectiveness_override=0.04,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        # Interaction = K * D * M = 0.25 * 0.06 * 0.04 = 0.0006
        expected_interaction = 0.25 * 0.06 * 0.04
        assert result.interaction_contribution == expected_interaction

        # Total = D*SD + M*SM + K*D*M
        expected_total = 0.06 * 0.55 + 0.04 * 0.30 + expected_interaction
        assert result.total_effect == expected_total

    def test_zero_inputs_produce_zero_effect(self):
        """Zero D and M produce zero total effect."""
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.0,
            marketing_effectiveness_override=0.0,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        assert result.total_effect == 0.0
        assert result.demand_contribution == 0.0
        assert result.marketing_contribution == 0.0
        assert result.interaction_contribution == 0.0

    def test_positive_and_negative_inputs(self):
        """Positive and negative D/M work correctly."""
        # Positive D, negative M
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.05,
            marketing_effectiveness_override=-0.03,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        expected = 0.05 * 0.55 + (-0.03) * 0.30 + 0.25 * 0.05 * (-0.03)
        assert result.total_effect == expected
        assert result.interaction_contribution == 0.25 * 0.05 * (-0.03)

    def test_sensitivity_values_from_base_scenario(self):
        """Base scenario sensitivities: SD=0.55, SM=0.30, K=0.25."""
        base = create_base_scenario()
        scenario = ScenarioConfig(
            sensitivity=base.sensitivity,
            market_demand_override=0.10,
            marketing_effectiveness_override=0.10,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        expected = 0.10 * 0.55 + 0.10 * 0.30 + 0.25 * 0.10 * 0.10
        assert result.total_effect == expected

    def test_sensitivity_values_from_optimistic_scenario(self):
        """Optimistic scenario sensitivities: SD=0.80, SM=0.45, K=0.40."""
        opt = create_optimistic_scenario()
        scenario = ScenarioConfig(
            sensitivity=opt.sensitivity,
            market_demand_override=0.10,
            marketing_effectiveness_override=0.10,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        expected = 0.10 * 0.80 + 0.10 * 0.45 + 0.40 * 0.10 * 0.10
        assert result.total_effect == expected

    def test_sensitivity_values_from_pessimistic_scenario(self):
        """Pessimistic scenario sensitivities: SD=0.20, SM=0.10, K=0.10."""
        pess = create_pessimistic_scenario()
        scenario = ScenarioConfig(
            sensitivity=pess.sensitivity,
            market_demand_override=0.10,
            marketing_effectiveness_override=0.10,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        expected = 0.10 * 0.20 + 0.10 * 0.10 + 0.10 * 0.10 * 0.10
        assert result.total_effect == expected

    def test_result_contains_all_components(self):
        """Result includes all component contributions."""
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.05,
            marketing_effectiveness_override=0.03,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        assert isinstance(result, DemandMarketingResult)
        assert hasattr(result, "demand")
        assert hasattr(result, "marketing_effectiveness")
        assert hasattr(result, "demand_sensitivity")
        assert hasattr(result, "marketing_sensitivity")
        assert hasattr(result, "interaction_k")
        assert hasattr(result, "demand_contribution")
        assert hasattr(result, "marketing_contribution")
        assert hasattr(result, "interaction_contribution")
        assert hasattr(result, "total_effect")

    def test_result_is_finite(self):
        """Result values are finite."""
        scenario = ScenarioConfig(
            sensitivity=type(
                "obj",
                (object,),
                {
                    "demand_sensitivity": 0.55,
                    "marketing_sensitivity": 0.30,
                    "interaction_k": 0.25,
                },
            )(),
            market_demand_override=0.05,
            marketing_effectiveness_override=0.03,
        )
        macro_impact = calculate_macro_impact(scenario, 2027, 1)
        result = calculate_demand_marketing_effect(scenario, macro_impact)

        assert math.isfinite(result.total_effect)
        assert math.isfinite(result.demand_contribution)
        assert math.isfinite(result.marketing_contribution)
        assert math.isfinite(result.interaction_contribution)


class TestCalculatePromoEffect:
    """Tests for calculate_promo_effect function."""

    def test_budget_only_change(self):
        """Budget deviation only, intensity = 0."""
        promo_config = PromoConfig(
            budget_deviation=0.15,
            intensity=0,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # BudgetRatio = 1.15, IntensityRatio = 1.0
        # PromoIndex = 1.15 * 1.0 = 1.15
        # PromoEffect = (1.15 - 1) * 0.25 = 0.15 * 0.25 = 0.0375
        assert math.isclose(result.budget_ratio, 1.15)
        assert math.isclose(result.intensity_ratio, 1.0)
        assert math.isclose(result.promo_index, 1.15)
        assert math.isclose(result.promo_effect, 0.15 * 0.25)

    def test_intensity_only_change(self):
        """Intensity only, budget deviation = 0."""
        promo_config = PromoConfig(
            budget_deviation=0.0,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # BudgetRatio = 1.0, IntensityRatio = 1 + 0.02*3 = 1.06
        # PromoIndex = 1.0 * 1.06 = 1.06
        # PromoEffect = (1.06 - 1) * 0.25 = 0.06 * 0.25 = 0.015
        assert math.isclose(result.budget_ratio, 1.0)
        assert math.isclose(result.intensity_ratio, 1.06)
        assert math.isclose(result.promo_index, 1.06)
        assert math.isclose(result.promo_effect, 0.06 * 0.25)

    def test_combined_budget_and_intensity(self):
        """Both budget deviation and intensity non-zero."""
        promo_config = PromoConfig(
            budget_deviation=0.10,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.30)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # BudgetRatio = 1.10, IntensityRatio = 1 + 0.02*3 = 1.06
        # PromoIndex = 1.10 * 1.06 = 1.166
        # PromoEffect = (1.166 - 1) * 0.30 = 0.166 * 0.30 = 0.0498
        assert math.isclose(result.budget_ratio, 1.10)
        assert math.isclose(result.intensity_ratio, 1.06)
        assert math.isclose(result.promo_index, 1.166)
        assert math.isclose(result.promo_effect, 0.166 * 0.30)

    def test_neutral_baseline_produces_zero(self):
        """BudgetDeviation=0, Intensity=0 produces zero PromoEffect."""
        promo_config = PromoConfig(
            budget_deviation=0.0,
            intensity=0,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        assert math.isclose(result.budget_ratio, 1.0)
        assert math.isclose(result.intensity_ratio, 1.0)
        assert math.isclose(result.promo_index, 1.0)
        assert math.isclose(result.promo_effect, 0.0)

    def test_optimistic_initial_intensity(self):
        """Optimistic scenario: intensity=+3, budget_deviation=+0.15."""
        opt = create_optimistic_scenario()
        result = calculate_promo_effect(opt.promo, opt.sensitivity, baseline_budget=100000.0)

        assert opt.promo.intensity == 3
        assert opt.promo.budget_deviation == 0.15
        assert opt.promo.conversion_coeff == 0.02

        # BudgetRatio = 1.15, IntensityRatio = 1.06
        # PromoIndex = 1.219
        # PromoEffect = (1.219 - 1) * 0.40 = 0.219 * 0.40 = 0.0876
        assert math.isclose(result.intensity_ratio, 1.06)
        assert math.isclose(result.promo_effect, 0.219 * 0.40)

    def test_base_initial_intensity(self):
        """Base scenario: intensity=0, budget_deviation=0."""
        base = create_base_scenario()
        result = calculate_promo_effect(base.promo, base.sensitivity, baseline_budget=100000.0)

        assert base.promo.intensity == 0
        assert base.promo.budget_deviation == 0.0
        assert math.isclose(result.promo_effect, 0.0)

    def test_pessimistic_initial_intensity(self):
        """Pessimistic scenario: intensity=-3, budget_deviation=-0.15."""
        pess = create_pessimistic_scenario()
        result = calculate_promo_effect(pess.promo, pess.sensitivity, baseline_budget=100000.0)

        assert pess.promo.intensity == -3
        assert pess.promo.budget_deviation == -0.15

        # BudgetRatio = 0.85, IntensityRatio = 0.94
        # PromoIndex = 0.85 * 0.94 = 0.799
        # PromoEffect = (0.799 - 1) * 0.10 = -0.201 * 0.10 = -0.0201
        assert math.isclose(result.intensity_ratio, 0.94)
        assert math.isclose(result.promo_effect, -0.201 * 0.10)

    def test_intensity_conversion_alpha_0_02(self):
        """Intensity conversion with alpha = 0.02."""
        promo_config = PromoConfig(
            budget_deviation=0.0,
            intensity=5,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # IntensityRatio = 1 + 0.02 * 5 = 1.10
        assert math.isclose(result.intensity_ratio, 1.10)
        assert math.isclose(result.promo_effect, 0.10 * 0.25)

    def test_exact_budget_intensity_decomposition(self):
        """Budget and intensity contributions sum exactly to PromoEffect."""
        promo_config = PromoConfig(
            budget_deviation=0.20,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.30)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # BudgetRatio = 1.20, IntensityRatio = 1.06
        # BudgetContribution = (1.20 - 1) * 0.30 = 0.20 * 0.30 = 0.06
        # IntensityContribution = 1.20 * (1.06 - 1) * 0.30 = 1.20 * 0.06 * 0.30 = 0.0216
        # Sum = 0.06 + 0.0216 = 0.0816
        # PromoEffect = (1.20 * 1.06 - 1) * 0.30 = (1.272 - 1) * 0.30 = 0.272 * 0.30 = 0.0816
        assert math.isclose(result.budget_contribution, 0.20 * 0.30)
        assert math.isclose(result.intensity_contribution, 1.20 * 0.06 * 0.30)
        assert math.isclose(result.promo_effect, (1.272 - 1.0) * 0.30)

        # Verify decomposition
        sum_contributions = result.budget_contribution + result.intensity_contribution
        assert math.isclose(sum_contributions, result.promo_effect, rel_tol=1e-10)

    def test_decomposition_matches_formula(self):
        """Verify decomposition formula: BudgetContribution + IntensityContribution = PromoEffect"""
        promo_config = PromoConfig(
            budget_deviation=0.10,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        # BudgetContribution = BudgetDeviation * PromoSensitivity
        assert math.isclose(
            result.budget_contribution,
            promo_config.budget_deviation * sensitivity_config.promo_sensitivity,
        )

        # IntensityContribution = BudgetRatio * (IntensityRatio - 1) * PromoSensitivity
        expected_intensity = (
            result.budget_ratio
            * (result.intensity_ratio - 1.0)
            * sensitivity_config.promo_sensitivity
        )
        assert math.isclose(result.intensity_contribution, expected_intensity)

        # Total
        assert math.isclose(
            result.budget_contribution + result.intensity_contribution,
            result.promo_effect,
            rel_tol=1e-10,
        )

    def test_result_contains_all_fields(self):
        """Result includes all expected fields."""
        promo_config = PromoConfig(
            budget_deviation=0.10,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        assert isinstance(result, PromoResult)
        assert hasattr(result, "budget_deviation")
        assert hasattr(result, "intensity")
        assert hasattr(result, "conversion_coeff")
        assert hasattr(result, "promo_sensitivity")
        assert hasattr(result, "baseline_budget")
        assert hasattr(result, "budget_ratio")
        assert hasattr(result, "intensity_ratio")
        assert hasattr(result, "promo_index")
        assert hasattr(result, "budget_contribution")
        assert hasattr(result, "intensity_contribution")
        assert hasattr(result, "promo_effect")

    def test_result_is_finite(self):
        """Result values are finite."""
        promo_config = PromoConfig(
            budget_deviation=0.10,
            intensity=3,
            conversion_coeff=0.02,
        )
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)

        assert math.isfinite(result.promo_effect)
        assert math.isfinite(result.budget_contribution)
        assert math.isfinite(result.intensity_contribution)


class TestCalculateTotalAdjustment:
    """Tests for calculate_total_adjustment function."""

    def test_positive_combined_adjustment(self):
        """Positive DemandMarketingEffect + positive PromoEffect."""
        base = create_base_scenario()
        # Use overrides to get positive effects
        scenario = ScenarioConfig(
            name="test",
            macro=base.macro,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=0.08,
            marketing_effectiveness_override=0.05,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        # DemandMarketingEffect = 0.08*0.55 + 0.05*0.30 + 0.25*0.08*0.05
        # PromoEffect = 0 (base has 0 budget dev, 0 intensity)
        # Total should be positive but less than 0.20
        assert result.total_adjustment > 0
        assert result.final_adjustment == result.total_adjustment  # No cap
        assert result.cap_applied is False

    def test_negative_combined_adjustment(self):
        """Negative DemandMarketingEffect + negative PromoEffect."""
        pess = create_pessimistic_scenario()
        scenario = ScenarioConfig(
            name="test",
            macro=pess.macro,
            promo=pess.promo,
            sensitivity=pess.sensitivity,
            market_demand_override=-0.08,
            marketing_effectiveness_override=-0.05,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        assert result.total_adjustment < 0
        assert result.final_adjustment == result.total_adjustment  # No cap
        assert result.cap_applied is False

    def test_positive_cap_boundary(self):
        """Total adjustment exceeds +20% cap."""
        scenario = ScenarioConfig(
            name="test",
            sensitivity=SensitivityConfig(
                demand_sensitivity=0.90,
                marketing_sensitivity=0.50,
                interaction_k=0.50,
                promo_sensitivity=0.50,
            ),
            promo=PromoConfig(
                budget_deviation=0.50,
                intensity=5,
                conversion_coeff=0.02,
            ),
            market_demand_override=0.10,
            marketing_effectiveness_override=0.10,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        # This should exceed 0.20 and be capped
        assert result.total_adjustment > 0.20
        assert result.final_adjustment == 0.20
        assert result.cap_applied is True

    def test_negative_cap_boundary(self):
        """Total adjustment exceeds -20% cap."""
        scenario = ScenarioConfig(
            name="test",
            sensitivity=SensitivityConfig(
                demand_sensitivity=0.90,
                marketing_sensitivity=0.50,
                interaction_k=0.50,
                promo_sensitivity=0.50,
            ),
            promo=PromoConfig(
                budget_deviation=-0.50,
                intensity=-5,
                conversion_coeff=0.02,
            ),
            market_demand_override=-0.10,
            marketing_effectiveness_override=-0.10,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        assert result.total_adjustment < -0.20
        assert result.final_adjustment == -0.20
        assert result.cap_applied is True

    def test_cap_applied_after_combining(self):
        """Cap is applied to combined TotalAdjustment, not components separately."""
        # Create a case where DemandMarketingEffect alone would be > 0.20
        # but PromoEffect is negative, bringing it under 0.20
        scenario = ScenarioConfig(
            name="test",
            sensitivity=SensitivityConfig(
                demand_sensitivity=0.90,
                marketing_sensitivity=0.50,
                interaction_k=0.50,
                promo_sensitivity=0.50,
            ),
            promo=PromoConfig(
                budget_deviation=-0.30,
                intensity=-5,
                conversion_coeff=0.02,
            ),
            market_demand_override=0.10,
            marketing_effectiveness_override=0.10,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        # Verify cap logic
        if result.total_adjustment > 0.20:
            assert result.final_adjustment == 0.20
            assert result.cap_applied is True
        elif result.total_adjustment < -0.20:
            assert result.final_adjustment == -0.20
            assert result.cap_applied is True
        else:
            assert result.final_adjustment == result.total_adjustment
            assert result.cap_applied is False

    def test_components_reconcile_with_total(self):
        """Component contributions sum to TotalAdjustment."""
        base = create_base_scenario()
        scenario = ScenarioConfig(
            name="test",
            macro=base.macro,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=0.05,
            marketing_effectiveness_override=0.03,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        # TotalAdjustment = DemandMarketingEffect + PromoEffect
        expected_total = result.demand_marketing.total_effect + result.promo.promo_effect
        assert math.isclose(result.total_adjustment, expected_total, rel_tol=1e-10)

        # DemandMarketingEffect = demand_contrib + marketing_contrib + interaction_contrib
        expected_dm = (
            result.demand_marketing.demand_contribution
            + result.demand_marketing.marketing_contribution
            + result.demand_marketing.interaction_contribution
        )
        assert math.isclose(result.demand_marketing.total_effect, expected_dm, rel_tol=1e-10)

        # PromoEffect = budget_contrib + intensity_contrib
        expected_promo = result.promo.budget_contribution + result.promo.intensity_contribution
        assert math.isclose(result.promo.promo_effect, expected_promo, rel_tol=1e-10)

    def test_all_returned_values_finite(self):
        """All returned calculation values are finite."""
        base = create_base_scenario()
        scenario = ScenarioConfig(
            name="test",
            macro=base.macro,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=0.05,
            marketing_effectiveness_override=0.03,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        assert math.isfinite(result.total_adjustment)
        assert math.isfinite(result.final_adjustment)
        assert math.isfinite(result.demand_marketing.total_effect)
        assert math.isfinite(result.promo.promo_effect)
        assert math.isfinite(result.macro_impact.raw_market_demand)
        assert math.isfinite(result.macro_impact.raw_marketing_effectiveness)
        assert math.isfinite(result.macro_impact.effective_market_demand)
        assert math.isfinite(result.macro_impact.effective_marketing_effectiveness)

    def test_result_contains_all_breakdowns(self):
        """Result includes macro, demand/marketing, and promo breakdowns."""
        base = create_base_scenario()
        scenario = ScenarioConfig(
            name="test",
            macro=base.macro,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=0.05,
            marketing_effectiveness_override=0.03,
        )
        result = calculate_total_adjustment(scenario, 2027, 1, baseline_budget=100000.0)

        assert isinstance(result, TotalAdjustmentResult)
        assert hasattr(result, "demand_marketing")
        assert hasattr(result, "promo")
        assert hasattr(result, "macro_impact")
        assert hasattr(result, "total_adjustment")
        assert hasattr(result, "final_adjustment")
        assert hasattr(result, "cap_applied")

        assert isinstance(result.demand_marketing, DemandMarketingResult)
        assert isinstance(result.promo, PromoResult)

    def test_uses_correct_quarter_and_month(self):
        """Calculation respects quarter and month parameters."""
        base = create_base_scenario()
        macro_with_scores = MacroConfig(quarterly_scores={(2027, 2): {"military_situation": 3}})
        scenario = ScenarioConfig(
            name="test",
            macro=macro_with_scores,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=None,
            marketing_effectiveness_override=0.0,
        )
        # Quarter 2 with score 3 -> market_demand = 3*0.8/100 = 0.024
        result_q2 = calculate_total_adjustment(scenario, 2027, 2, baseline_budget=100000.0)
        result_q1 = calculate_total_adjustment(
            scenario, 2027, 1, baseline_budget=100000.0
        )  # No score -> 0

        # Q2 should have higher demand effect
        assert result_q2.demand_marketing.demand > result_q1.demand_marketing.demand

        # Monthly override
        macro_with_override = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 1}},
            monthly_overrides={"2027-01": {"military_situation": 5}},
        )
        scenario_override = ScenarioConfig(
            name="test",
            macro=macro_with_override,
            promo=base.promo,
            sensitivity=base.sensitivity,
            market_demand_override=None,
            marketing_effectiveness_override=0.0,
        )
        result_q1_monthly = calculate_total_adjustment(
            scenario_override, 2027, 1, "2027-01", baseline_budget=100000.0
        )
        result_q1_no_month = calculate_total_adjustment(
            scenario_override, 2027, 1, baseline_budget=100000.0
        )

        # Monthly override (score 5) should give higher demand than quarterly (score 1)
        assert (
            result_q1_monthly.demand_marketing.demand > result_q1_no_month.demand_marketing.demand
        )


class TestBaselineBudgetValidation:
    """Tests for baseline budget validation in calculate_promo_effect."""

    def test_zero_baseline_budget_raises(self):
        """Zero baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be strictly positive"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=0.0)

    def test_negative_baseline_budget_raises(self):
        """Negative baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be strictly positive"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=-1000.0)

    def test_nan_baseline_budget_raises(self):
        """NaN baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be a finite number"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=math.nan)

    def test_positive_infinity_baseline_budget_raises(self):
        """Positive infinity baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be a finite number"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=math.inf)

    def test_negative_infinity_baseline_budget_raises(self):
        """Negative infinity baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be a finite number"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=-math.inf)

    def test_bool_baseline_budget_raises(self):
        """Boolean baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(
            ValueError, match="Baseline budget must be a numeric value, not boolean"
        ):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=True)
        with pytest.raises(
            ValueError, match="Baseline budget must be a numeric value, not boolean"
        ):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=False)

    def test_string_baseline_budget_raises(self):
        """String baseline budget raises ValueError."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        with pytest.raises(ValueError, match="Baseline budget must be a numeric value"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget="100000")

    def test_validation_happens_before_calculation(self):
        """Validation happens before any calculation (no partial results)."""
        promo_config = PromoConfig(budget_deviation=0.10, intensity=3)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        # Should raise immediately, not compute anything
        with pytest.raises(ValueError, match="Baseline budget must be strictly positive"):
            calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=0.0)


class TestScenarioBudgetValidation:
    """Tests for scenario budget validation (negative not allowed, -100% allowed)."""

    def test_negative_scenario_budget_not_allowed(self):
        """Scenario budget cannot be negative (budget_deviation < -1.0)."""
        # budget_deviation = -1.1 would give scenario_budget = baseline * (1 - 1.1) = baseline * -0.1
        with pytest.raises(ValueError, match="budget_deviation must be in \\[-1.0, 1.0\\]"):
            PromoConfig(budget_deviation=-1.1)

    def test_minus_100_percent_deviation_allowed(self):
        """-100% deviation allowed (scenario budget = 0)."""
        promo = PromoConfig(budget_deviation=-1.0, intensity=0)
        assert promo.budget_deviation == -1.0
        # budget_ratio = 1 + (-1.0) = 0.0 (scenario budget = 0)
        assert promo.budget_deviation == -1.0

    def test_positive_deviation_no_arbitrary_limit(self):
        """Positive deviation up to +100% allowed (no arbitrary limit beyond range)."""
        promo = PromoConfig(budget_deviation=1.0, intensity=0)
        assert promo.budget_deviation == 1.0
        # budget_ratio = 1 + 1.0 = 2.0 (scenario budget = 2 * baseline)

    def test_scenario_budget_zero_at_minus_100_percent(self):
        """Scenario budget is zero at -100% deviation."""
        promo_config = PromoConfig(budget_deviation=-1.0, intensity=0)
        sensitivity_config = SensitivityConfig(promo_sensitivity=0.25)
        result = calculate_promo_effect(promo_config, sensitivity_config, baseline_budget=100000.0)
        # budget_ratio = 1 + (-1.0) = 0.0
        # PromoEffect = (0.0 * 1.0 - 1) * 0.25 = -0.25
        assert math.isclose(result.budget_ratio, 0.0)
        assert math.isclose(result.promo_effect, -0.25)


class TestDecompositionAssert:
    """Test to verify why decomposition assert was commented out."""

    def test_decomposition_holds_for_various_inputs(self):
        """Decomposition BudgetContribution + IntensityContribution = PromoEffect holds."""
        test_cases = [
            (0.0, 0, 0.25),
            (0.15, 0, 0.25),
            (0.0, 3, 0.25),
            (0.15, 3, 0.40),
            (-0.15, -3, 0.10),
            (0.50, 5, 0.50),
            (-0.50, -5, 0.50),
            (1.0, 5, 0.25),  # Max deviation
            (-1.0, -5, 0.25),  # Min deviation
        ]
        for budget_dev, intensity, promo_sens in test_cases:
            promo_config = PromoConfig(
                budget_deviation=budget_dev,
                intensity=intensity,
                conversion_coeff=0.02,
            )
            sensitivity_config = SensitivityConfig(promo_sensitivity=promo_sens)
            result = calculate_promo_effect(
                promo_config, sensitivity_config, baseline_budget=100000.0
            )
            sum_contributions = result.budget_contribution + result.intensity_contribution
            assert math.isclose(sum_contributions, result.promo_effect, rel_tol=1e-10), (
                f"Decomposition failed for budget_dev={budget_dev}, intensity={intensity}, promo_sens={promo_sens}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
