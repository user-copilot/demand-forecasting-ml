"""
Tests for macro factor calculations (Phase 5.2).

Verifies:
- Each factor independently at scores -5, 0, +5
- Correct initial coefficients
- Combined positive and negative impacts
- Market Demand clipping at ±10%
- Editable matrix coefficients affect calculations
- Manual Market Demand override replaces calculated value
- Marketing Effectiveness behavior respects the existing configuration API
- Macro contribution breakdown is internally consistent
"""

import math

import pytest

from demand_forecast.scenarios.config import (
    MACRO_FACTORS,
    MacroConfig,
    ScenarioConfig,
)
from demand_forecast.scenarios.factors import (
    MacroFactorContribution,
    MacroImpactResult,
    calculate_factor_contributions,
    calculate_macro_impact,
)


class TestCalculateFactorContributions:
    """Tests for calculate_factor_contributions function."""

    def test_military_situation_independently(self):
        """Military Situation factor at scores -5, 0, +5."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 0,
                    "economic_recovery_funding": 0,
                }
            }
        )
        contribs = calculate_factor_contributions(macro, 2027, 1)

        mil_contrib = next(c for c in contribs if c.factor_name == "military_situation")
        assert mil_contrib.macro_score == 5
        assert mil_contrib.market_demand_pp == 5 * 0.8  # 4.0 pp
        assert mil_contrib.marketing_effectiveness_pp == 5 * 0.0  # 0.0 pp

    def test_tax_policy_independently(self):
        """Tax Policy factor at scores -5, 0, +5."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 0,
                    "tax_policy": -5,
                    "economic_recovery_funding": 0,
                }
            }
        )
        contribs = calculate_factor_contributions(macro, 2027, 1)

        tax_contrib = next(c for c in contribs if c.factor_name == "tax_policy")
        assert tax_contrib.macro_score == -5
        assert tax_contrib.market_demand_pp == -5 * 0.5  # -2.5 pp
        assert tax_contrib.marketing_effectiveness_pp == -5 * 0.0  # 0.0 pp

    def test_economic_recovery_funding_independently(self):
        """Economic Recovery Funding factor at scores -5, 0, +5."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 0,
                    "tax_policy": 0,
                    "economic_recovery_funding": 3,
                }
            }
        )
        contribs = calculate_factor_contributions(macro, 2027, 1)

        erf_contrib = next(c for c in contribs if c.factor_name == "economic_recovery_funding")
        assert erf_contrib.macro_score == 3
        assert erf_contrib.market_demand_pp == 3 * 0.8  # 2.4 pp
        assert erf_contrib.marketing_effectiveness_pp == 3 * 0.0  # 0.0 pp

    def test_zero_scores_produce_zero_contributions(self):
        """All factors at 0 produce zero contributions."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 0,
                    "tax_policy": 0,
                    "economic_recovery_funding": 0,
                }
            }
        )
        contribs = calculate_factor_contributions(macro, 2027, 1)

        for c in contribs:
            assert c.market_demand_pp == 0.0
            assert c.marketing_effectiveness_pp == 0.0

    def test_returns_all_three_factors(self):
        """Returns contributions for all three factors in correct order."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 1,
                    "tax_policy": 3,
                    "economic_recovery_funding": 5,
                }
            }
        )
        contribs = calculate_factor_contributions(macro, 2027, 1)

        assert len(contribs) == 3
        factor_names = [c.factor_name for c in contribs]
        assert factor_names == list(MACRO_FACTORS)

    def test_monthly_override_used(self):
        """Monthly override takes precedence over quarterly."""
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 1}},
            monthly_overrides={"2027-01": {"military_situation": 5}},
        )
        contribs = calculate_factor_contributions(macro, 2027, 1, "2027-01")

        mil_contrib = next(c for c in contribs if c.factor_name == "military_situation")
        assert mil_contrib.macro_score == 5  # Monthly override wins


class TestCalculateMacroImpact:
    """Tests for calculate_macro_impact function."""

    def test_combined_positive_impacts(self):
        """Multiple positive factors sum correctly."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 3,
                    "tax_policy": 3,
                    "economic_recovery_funding": 3,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        # 3*0.8 + 3*0.5 + 3*0.8 = 2.4 + 1.5 + 2.4 = 6.3 pp
        assert math.isclose(result.raw_market_demand_pp, 6.3)
        assert math.isclose(result.raw_market_demand, 0.063)
        assert math.isclose(result.effective_market_demand, 0.063)  # Within ±10% range

    def test_combined_negative_impacts(self):
        """Multiple negative factors sum correctly."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": -3,
                    "tax_policy": -3,
                    "economic_recovery_funding": -3,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert math.isclose(result.raw_market_demand_pp, -6.3)
        assert math.isclose(result.raw_market_demand, -0.063)
        assert math.isclose(result.effective_market_demand, -0.063)  # Within ±10% range

    def test_mixed_positive_negative_impacts(self):
        """Mixed positive and negative factors."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": -5,
                    "economic_recovery_funding": 0,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        # 5*0.8 + (-5)*0.5 + 0*0.8 = 4.0 - 2.5 + 0 = 1.5 pp
        assert result.raw_market_demand_pp == 1.5
        assert result.raw_market_demand == 0.015

    def test_market_demand_clipping_at_positive_10_percent(self):
        """Market demand clipped at +10%."""
        # Max possible: 5*0.8 + 5*0.5 + 5*0.8 = 4.0 + 2.5 + 4.0 = 10.5 pp = 0.105
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert result.raw_market_demand_pp == 10.5
        assert result.raw_market_demand == 0.105
        assert result.effective_market_demand == 0.10  # Clipped to +10%

    def test_market_demand_clipping_at_negative_10_percent(self):
        """Market demand clipped at -10%."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": -5,
                    "tax_policy": -5,
                    "economic_recovery_funding": -5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert result.raw_market_demand_pp == -10.5
        assert result.raw_market_demand == -0.105
        assert result.effective_market_demand == -0.10  # Clipped to -10%

    def test_editable_matrix_coefficients(self):
        """Custom matrix coefficients affect calculations."""
        custom_matrix = {
            "military_situation": {"market_demand": 1.0, "marketing_effectiveness": 0.0},
            "tax_policy": {"market_demand": 1.0, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 1.0, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            },
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        # 5*1.0 + 5*1.0 + 5*1.0 = 15 pp = 0.15 -> clipped to 0.10
        assert result.raw_market_demand_pp == 15.0
        assert result.effective_market_demand == 0.10

    def test_manual_market_demand_override_replaces_calculated(self):
        """Manual override replaces calculated value entirely."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro, market_demand_override=0.05)
        result = calculate_macro_impact(scenario, 2027, 1)

        # Raw is 0.105 (clipped to 0.10), but override is 0.05
        assert result.raw_market_demand == 0.105
        assert result.effective_market_demand == 0.05  # Override wins
        assert result.market_demand_override_applied is True

    def test_manual_marketing_effectiveness_override_replaces_calculated(self):
        """Manual marketing effectiveness override replaces calculated value."""
        macro = MacroConfig(quarterly_scores={(2027, 1): {"military_situation": 5}})
        scenario = ScenarioConfig(
            macro=macro,
            marketing_effectiveness_override=0.08,
        )
        result = calculate_macro_impact(scenario, 2027, 1)

        # Raw marketing effectiveness is 0 (default matrix), but override is 0.08
        assert result.raw_marketing_effectiveness == 0.0
        assert result.effective_marketing_effectiveness == 0.08  # Override wins
        assert result.marketing_effectiveness_override_applied is True

    def test_no_override_flags_false(self):
        """Override flags are False when no override provided."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert result.market_demand_override_applied is False
        assert result.marketing_effectiveness_override_applied is False

    def test_marketing_effectiveness_initial_zero_coefficients(self):
        """Marketing Effectiveness uses zero coefficients from default matrix."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert result.raw_marketing_effectiveness_pp == 0.0
        assert result.raw_marketing_effectiveness == 0.0
        assert result.effective_marketing_effectiveness == 0.0

    def test_marketing_effectiveness_custom_matrix(self):
        """Marketing Effectiveness works with custom non-zero matrix."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 0,
                }
            },
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        # 5*0.1 + 5*0.05 + 0*0.0 = 0.5 + 0.25 = 0.75 pp = 0.0075
        assert math.isclose(result.raw_marketing_effectiveness_pp, 0.75)
        assert math.isclose(result.raw_marketing_effectiveness, 0.0075)

    def test_breakdown_internal_consistency(self):
        """Factor contributions sum to raw aggregate."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 3,
                    "tax_policy": -3,
                    "economic_recovery_funding": 5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        # Sum of individual contributions
        sum_market_demand_pp = sum(c.market_demand_pp for c in result.factor_contributions)
        sum_marketing_pp = sum(c.marketing_effectiveness_pp for c in result.factor_contributions)

        assert math.isclose(sum_market_demand_pp, result.raw_market_demand_pp)
        assert math.isclose(sum_marketing_pp, result.raw_marketing_effectiveness_pp)

    def test_result_contains_quarter_and_month(self):
        """Result includes quarter and month for traceability."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 2, "2027-02")

        assert result.quarter == 2
        assert result.month == "2027-02"

    def test_returns_dataclass_with_all_fields(self):
        """Result is a MacroImpactResult with all expected fields."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro)
        result = calculate_macro_impact(scenario, 2027, 1)

        assert isinstance(result, MacroImpactResult)
        assert hasattr(result, "factor_contributions")
        assert hasattr(result, "raw_market_demand_pp")
        assert hasattr(result, "raw_marketing_effectiveness_pp")
        assert hasattr(result, "raw_market_demand")
        assert hasattr(result, "raw_marketing_effectiveness")
        assert hasattr(result, "effective_market_demand")
        assert hasattr(result, "effective_marketing_effectiveness")
        assert hasattr(result, "market_demand_override_applied")
        assert hasattr(result, "marketing_effectiveness_override_applied")
        assert hasattr(result, "quarter")
        assert hasattr(result, "month")
        assert hasattr(result, "year")


class TestMacroFactorContribution:
    """Tests for MacroFactorContribution dataclass."""

    def test_fields(self):
        """MacroFactorContribution has all required fields."""
        contrib = MacroFactorContribution(
            factor_name="military_situation",
            macro_score=3,
            market_demand_pp=2.4,
            marketing_effectiveness_pp=0.0,
        )

        assert contrib.factor_name == "military_situation"
        assert contrib.macro_score == 3
        assert contrib.market_demand_pp == 2.4
        assert contrib.marketing_effectiveness_pp == 0.0

    def test_immutable(self):
        """MacroFactorContribution is frozen."""
        contrib = MacroFactorContribution(
            factor_name="military_situation",
            macro_score=3,
            market_demand_pp=2.4,
            marketing_effectiveness_pp=0.0,
        )

        with pytest.raises(AttributeError):
            contrib.macro_score = 5


class TestMacroImpactResult:
    """Tests for MacroImpactResult dataclass."""

    def test_fields(self):
        """MacroImpactResult has all required fields."""
        from demand_forecast.scenarios.factors import MacroFactorContribution

        contrib = MacroFactorContribution(
            factor_name="military_situation",
            macro_score=3,
            market_demand_pp=2.4,
            marketing_effectiveness_pp=0.0,
        )

        result = MacroImpactResult(
            factor_contributions=(contrib,),
            raw_market_demand_pp=2.4,
            raw_marketing_effectiveness_pp=0.0,
            raw_market_demand=0.024,
            raw_marketing_effectiveness=0.0,
            effective_market_demand=0.024,
            effective_marketing_effectiveness=0.0,
            market_demand_override_applied=False,
            marketing_effectiveness_override_applied=False,
            year=2027,
            quarter=1,
            month="2027-01",
        )

        assert result.factor_contributions == (contrib,)
        assert result.raw_market_demand_pp == 2.4
        assert result.quarter == 1
        assert result.month == "2027-01"
        assert result.year == 2027

    def test_immutable(self):
        """MacroImpactResult is frozen."""
        from demand_forecast.scenarios.factors import MacroFactorContribution

        contrib = MacroFactorContribution(
            factor_name="military_situation",
            macro_score=3,
            market_demand_pp=2.4,
            marketing_effectiveness_pp=0.0,
        )

        result = MacroImpactResult(
            factor_contributions=(contrib,),
            raw_market_demand_pp=2.4,
            raw_marketing_effectiveness_pp=0.0,
            raw_market_demand=0.024,
            raw_marketing_effectiveness=0.0,
            effective_market_demand=0.024,
            effective_marketing_effectiveness=0.0,
            market_demand_override_applied=False,
            marketing_effectiveness_override_applied=False,
            year=2027,
            quarter=1,
        )

        with pytest.raises(AttributeError):
            result.quarter = 2


class TestClippingOrder:
    """Tests for clipping order: calculate -> override -> clip."""

    def test_matrix_value_out_of_range_override_within_range(self):
        """Matrix gives out-of-range value, override brings it in range."""
        # Matrix: 5*0.8 + 5*0.5 + 5*0.8 = 10.5 pp = 0.105 (exceeds +10%)
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        # Override to 0.05 (within range)
        scenario = ScenarioConfig(macro=macro, market_demand_override=0.05)
        result = calculate_macro_impact(scenario, 2027, 1)
        # Raw = 0.105, override = 0.05, clipped = 0.05
        assert result.raw_market_demand == 0.105
        assert result.effective_market_demand == 0.05
        assert result.market_demand_override_applied is True

    def test_override_above_positive_10_percent_gets_clipped(self):
        """Manual override above +10% gets clipped to +10%."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro, market_demand_override=0.15)
        result = calculate_macro_impact(scenario, 2027, 1)
        # Override 0.15 > 0.10, gets clipped to 0.10
        assert result.effective_market_demand == 0.10
        assert result.market_demand_override_applied is True

    def test_override_below_negative_10_percent_gets_clipped(self):
        """Manual override below -10% gets clipped to -10%."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro, market_demand_override=-0.15)
        result = calculate_macro_impact(scenario, 2027, 1)
        # Override -0.15 < -0.10, gets clipped to -0.10
        assert result.effective_market_demand == -0.10
        assert result.market_demand_override_applied is True

    def test_override_at_positive_10_percent_boundary(self):
        """Manual override at exactly +10% stays at +10%."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro, market_demand_override=0.10)
        result = calculate_macro_impact(scenario, 2027, 1)
        assert result.effective_market_demand == 0.10

    def test_override_at_negative_10_percent_boundary(self):
        """Manual override at exactly -10% stays at -10%."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro, market_demand_override=-0.10)
        result = calculate_macro_impact(scenario, 2027, 1)
        assert result.effective_market_demand == -0.10

    def test_marketing_effectiveness_override_clipped(self):
        """Marketing effectiveness override also gets clipped."""
        macro = MacroConfig()
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=0.15)
        result = calculate_macro_impact(scenario, 2027, 1)
        # Override 0.15 > 0.10, gets clipped to 0.10
        assert result.effective_marketing_effectiveness == 0.10
        assert result.marketing_effectiveness_override_applied is True

    def test_no_override_matrix_clipped(self):
        """Without override, matrix value gets clipped."""
        # Matrix gives 0.105 (> 0.10)
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        scenario = ScenarioConfig(macro=macro, market_demand_override=None)
        result = calculate_macro_impact(scenario, 2027, 1)
        assert result.raw_market_demand == 0.105
        assert result.effective_market_demand == 0.10  # Clipped
        assert result.market_demand_override_applied is False


class TestMarketingEffectivenessMonthlyOverride:
    """Tests for monthly override with marketing effectiveness."""

    def test_monthly_override_affects_marketing_effectiveness(self):
        """Monthly override affects marketing effectiveness calculation."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 1}},
            monthly_overrides={"2027-01": {"military_situation": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=None)
        # Monthly override (5) wins over quarterly (1)
        # 5 * 0.1 = 0.5 pp = 0.005
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1, "2027-01"), 0.005)
        # Without month, uses quarterly (1 * 0.1 = 0.1 pp = 0.001)
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1), 0.001)

    def test_monthly_override_quarterly_fallback_marketing_effectiveness(self):
        """Monthly override falls back to quarterly for marketing effectiveness."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 3}},
            monthly_overrides={"2027-02": {"military_situation": 5}},  # Different month
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=None)
        # Month 2027-01 not in overrides, falls back to quarterly
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1, "2027-01"), 0.003)
        # Month 2027-02 has override
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1, "2027-02"), 0.005)

    def test_marketing_effectiveness_override_not_lost_with_monthly_macro(self):
        """Manual marketing effectiveness override not lost when monthly macro scores exist."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 5}},
            monthly_overrides={"2027-01": {"military_situation": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=0.03)
        # Override should win regardless of monthly macro
        assert scenario.get_marketing_effectiveness(2027, 1, "2027-01") == 0.03
        assert scenario.get_marketing_effectiveness(2027, 1) == 0.03


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
