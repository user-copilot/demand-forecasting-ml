"""
Tests for scenario configuration (Phase 5.1).

Verifies:
- Correct initial values of all three scenario templates
- Valid and invalid macro scores
- Valid and invalid Market Demand and Marketing Effectiveness values
- Valid and invalid sensitivity coefficients
- Valid and invalid promotional intensity
- Valid and invalid budget deviations
- Editable impact matrix
- Quarterly and monthly macro input structures
- Clear validation errors
"""

import copy
import math

import pytest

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


class TestConstants:
    """Tests for exported constants."""

    def test_valid_macro_scores(self):
        """VALID_MACRO_SCORES matches specification."""
        assert VALID_MACRO_SCORES == (-5, -3, -1, 0, 1, 3, 5)

    def test_valid_promo_intensity(self):
        """VALID_PROMO_INTENSITY matches specification."""
        assert VALID_PROMO_INTENSITY == (-5, -3, 0, 3, 5)

    def test_macro_factors(self):
        """MACRO_FACTORS has exactly three factors."""
        assert MACRO_FACTORS == ("military_situation", "tax_policy", "economic_recovery_funding")

    def test_default_impact_matrix(self):
        """DEFAULT_IMPACT_MATRIX matches approved values."""
        expected = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        assert DEFAULT_IMPACT_MATRIX == expected

    def test_sensitivity_ranges(self):
        """Sensitivity parameter ranges match specification."""
        assert DEMAND_SENSITIVITY_RANGE == (0.20, 0.90)
        assert MARKETING_SENSITIVITY_RANGE == (0.10, 0.50)
        assert INTERACTION_K_RANGE == (0.10, 0.50)
        assert PROMO_SENSITIVITY_RANGE == (0.10, 0.50)

    def test_market_demand_range(self):
        """Market Demand range is -0.10 to +0.10."""
        assert MARKET_DEMAND_RANGE == (-0.10, 0.10)

    def test_marketing_effectiveness_range(self):
        """Marketing Effectiveness range is -0.10 to +0.10."""
        assert MARKETING_EFFECTIVENESS_RANGE == (-0.10, 0.10)

    def test_budget_deviation_range(self):
        """Budget deviation range is -1.0 to +1.0."""
        assert BUDGET_DEVIATION_RANGE == (-1.0, 1.0)

    def test_intensity_conversion_coeff(self):
        """Default intensity conversion coefficient is 0.02."""
        assert DEFAULT_INTENSITY_CONVERSION_COEFF == 0.02
        assert INTENSITY_CONVERSION_COEFF_RANGE == (0.001, 0.10)


class TestMacroConfig:
    """Tests for MacroConfig dataclass."""

    def test_empty_macro_config(self):
        """Empty MacroConfig creates with all zeros."""
        macro = MacroConfig()
        assert macro.quarterly_scores == {}
        assert macro.monthly_overrides == {}
        assert macro.impact_matrix == DEFAULT_IMPACT_MATRIX

    def test_valid_quarterly_scores(self):
        """Valid quarterly scores are accepted."""
        macro = MacroConfig(
            quarterly_scores={
                (2026, 1): {
                    "military_situation": 1,
                    "tax_policy": 0,
                    "economic_recovery_funding": -1,
                },
                (2027, 2): {
                    "military_situation": 3,
                    "tax_policy": 1,
                    "economic_recovery_funding": 0,
                },
            }
        )
        assert macro.quarterly_scores[(2026, 1)]["military_situation"] == 1
        assert macro.quarterly_scores[(2027, 2)]["tax_policy"] == 1

    def test_invalid_macro_score_raises(self):
        """Invalid macro score raises ValueError with clear message."""
        with pytest.raises(ValueError, match="Invalid military_situation score: 2"):
            MacroConfig(quarterly_scores={(2027, 1): {"military_situation": 2}})

    def test_invalid_factor_name_raises(self):
        """Unknown macro factor raises ValueError."""
        with pytest.raises(ValueError, match="Unknown macro factor: gdp_growth"):
            MacroConfig(quarterly_scores={(2027, 1): {"gdp_growth": 1}})

    def test_invalid_quarter_raises(self):
        """Quarter outside 1-4 raises ValueError."""
        with pytest.raises(ValueError, match="Quarter must be 1-4, got 5"):
            MacroConfig(quarterly_scores={(2026, 5): {"military_situation": 1}})

    def test_integer_quarter_key_rejected(self):
        """Old integer quarter key (not tuple) is rejected with clear error."""
        with pytest.raises(ValueError, match="Quarterly key must be \\(year, quarter\\) tuple"):
            MacroConfig(quarterly_scores={1: {"military_situation": 3}})

    def test_valid_monthly_overrides(self):
        """Valid monthly overrides are accepted."""
        macro = MacroConfig(
            monthly_overrides={
                "2027-01": {"military_situation": 3, "tax_policy": 0},
                "2027-02": {"economic_recovery_funding": -3},
            }
        )
        assert macro.monthly_overrides["2027-01"]["military_situation"] == 3

    def test_invalid_month_format_raises(self):
        """Invalid month format raises ValueError."""
        with pytest.raises(ValueError, match="YYYY-MM format"):
            MacroConfig(monthly_overrides={"2027/01": {"military_situation": 1}})

    def test_invalid_month_score_raises(self):
        """Invalid score in monthly override raises ValueError."""
        with pytest.raises(ValueError, match="Invalid tax_policy score: 4"):
            MacroConfig(monthly_overrides={"2027-01": {"tax_policy": 4}})

    def test_editable_impact_matrix(self):
        """Impact matrix can be customized."""
        custom_matrix = {
            "military_situation": {"market_demand": 1.0, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.6, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.9, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(impact_matrix=custom_matrix)
        assert macro.impact_matrix == custom_matrix

    def test_invalid_impact_matrix_missing_factor_raises(self):
        """Missing factor in impact matrix raises ValueError."""
        with pytest.raises(ValueError, match="must have exactly these factors"):
            MacroConfig(impact_matrix={"military_situation": {"market_demand": 0.8}})

    def test_invalid_impact_matrix_missing_key_raises(self):
        """Missing market_demand/marketing_effectiveness key raises ValueError."""
        bad_matrix = {
            "military_situation": {"market_demand": 0.8},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        with pytest.raises(
            ValueError, match="must have 'market_demand' and 'marketing_effectiveness'"
        ):
            MacroConfig(impact_matrix=bad_matrix)

    def test_get_factor_score_quarterly(self):
        """get_factor_score returns quarterly value."""
        macro = MacroConfig(quarterly_scores={(2027, 2): {"military_situation": 3}})
        assert macro.get_factor_score("military_situation", 2027, 2) == 3
        assert macro.get_factor_score("tax_policy", 2027, 2) == 0  # Not specified -> 0

    def test_get_factor_score_monthly_override(self):
        """Monthly override takes precedence over quarterly."""
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 1}},
            monthly_overrides={"2027-01": {"military_situation": 5}},
        )
        # Quarter 1, month 2027-01 -> monthly override wins
        assert macro.get_factor_score("military_situation", 2027, 1, "2027-01") == 5
        # Quarter 1, no month -> quarterly value
        assert macro.get_factor_score("military_situation", 2027, 1) == 1

    def test_calculate_market_demand_impact(self):
        """calculate_market_demand_impact sums score * coefficient."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 1,
                    "tax_policy": 3,
                    "economic_recovery_funding": 5,
                }
            }
        )
        # 1*0.8 + 3*0.5 + 5*0.8 = 0.8 + 1.5 + 4.0 = 6.3 pp
        impact = macro.calculate_market_demand_impact(2027, 1)
        assert impact == 6.3

    def test_calculate_marketing_effectiveness_impact(self):
        """calculate_marketing_effectiveness_impact uses marketing coefficients (default 0)."""
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {
                    "military_situation": 5,
                    "tax_policy": 5,
                    "economic_recovery_funding": 5,
                }
            }
        )
        # All marketing_effectiveness coefficients are 0.0 in default matrix
        impact = macro.calculate_marketing_effectiveness_impact(2027, 1)
        assert impact == 0.0

    def test_custom_impact_matrix_marketing_effectiveness(self):
        """Custom matrix can have non-zero marketing effectiveness."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {"military_situation": 5, "tax_policy": 5}
            },  # valid scores
            impact_matrix=custom_matrix,
        )
        assert macro.impact_matrix["military_situation"]["marketing_effectiveness"] == 0.1


class TestPromoConfig:
    """Tests for PromoConfig dataclass."""

    def test_default_promo_config(self):
        """Default PromoConfig has zero deviation and intensity."""
        promo = PromoConfig()
        assert promo.budget_deviation == 0.0
        assert promo.intensity == 0
        assert promo.conversion_coeff == DEFAULT_INTENSITY_CONVERSION_COEFF

    def test_valid_budget_deviation(self):
        """Valid budget deviations are accepted."""
        promo = PromoConfig(budget_deviation=0.15)
        assert promo.budget_deviation == 0.15
        promo = PromoConfig(budget_deviation=-0.15)
        assert promo.budget_deviation == -0.15

    def test_invalid_budget_deviation_raises(self):
        """Budget deviation outside [-1, 1] raises ValueError."""
        with pytest.raises(ValueError, match="budget_deviation must be in \\[-1.0, 1.0\\]"):
            PromoConfig(budget_deviation=1.5)
        with pytest.raises(ValueError, match="budget_deviation must be in \\[-1.0, 1.0\\]"):
            PromoConfig(budget_deviation=-1.5)

    def test_valid_intensity(self):
        """Valid promotional intensities are accepted."""
        for intensity in VALID_PROMO_INTENSITY:
            promo = PromoConfig(intensity=intensity)
            assert promo.intensity == intensity

    def test_invalid_intensity_raises(self):
        """Invalid promotional intensity raises ValueError."""
        with pytest.raises(ValueError, match="Invalid promotional intensity: 2"):
            PromoConfig(intensity=2)
        with pytest.raises(ValueError, match="Invalid promotional intensity: -2"):
            PromoConfig(intensity=-2)

    def test_valid_conversion_coeff(self):
        """Valid conversion coefficients are accepted."""
        promo = PromoConfig(conversion_coeff=0.05)
        assert promo.conversion_coeff == 0.05

    def test_invalid_conversion_coeff_raises(self):
        """Conversion coefficient outside range raises ValueError."""
        with pytest.raises(ValueError, match="conversion_coeff must be in \\[0.001, 0.1\\]"):
            PromoConfig(conversion_coeff=0.0)
        with pytest.raises(ValueError, match="conversion_coeff must be in \\[0.001, 0.1\\]"):
            PromoConfig(conversion_coeff=0.2)

    def test_intensity_ratio_property(self):
        """intensity_ratio calculates 1 + coeff * intensity."""
        promo = PromoConfig(intensity=3, conversion_coeff=0.02)
        assert promo.intensity_ratio == 1.06  # 1 + 0.02 * 3

    def test_intensity_change_pct_property(self):
        """intensity_change_pct calculates coeff * intensity."""
        promo = PromoConfig(intensity=3, conversion_coeff=0.02)
        assert promo.intensity_change_pct == 0.06  # 0.02 * 3


class TestSensitivityConfig:
    """Tests for SensitivityConfig dataclass."""

    def test_default_sensitivity_config(self):
        """Default SensitivityConfig has base values."""
        sens = SensitivityConfig()
        assert sens.demand_sensitivity == 0.55
        assert sens.marketing_sensitivity == 0.30
        assert sens.interaction_k == 0.25
        assert sens.promo_sensitivity == 0.25

    def test_valid_demand_sensitivity(self):
        """Valid demand sensitivity values are accepted."""
        for val in [0.20, 0.55, 0.90]:
            sens = SensitivityConfig(demand_sensitivity=val)
            assert sens.demand_sensitivity == val

    def test_invalid_demand_sensitivity_raises(self):
        """Demand sensitivity outside [0.20, 0.90] raises ValueError."""
        with pytest.raises(ValueError, match="demand_sensitivity must be in \\[0.2, 0.9\\]"):
            SensitivityConfig(demand_sensitivity=0.15)
        with pytest.raises(ValueError, match="demand_sensitivity must be in \\[0.2, 0.9\\]"):
            SensitivityConfig(demand_sensitivity=0.95)

    def test_valid_marketing_sensitivity(self):
        """Valid marketing sensitivity values are accepted."""
        for val in [0.10, 0.30, 0.50]:
            sens = SensitivityConfig(marketing_sensitivity=val)
            assert sens.marketing_sensitivity == val

    def test_invalid_marketing_sensitivity_raises(self):
        """Marketing sensitivity outside [0.10, 0.50] raises ValueError."""
        with pytest.raises(ValueError, match="marketing_sensitivity must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(marketing_sensitivity=0.05)
        with pytest.raises(ValueError, match="marketing_sensitivity must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(marketing_sensitivity=0.55)

    def test_valid_interaction_k(self):
        """Valid interaction K values are accepted."""
        for val in [0.10, 0.25, 0.50]:
            sens = SensitivityConfig(interaction_k=val)
            assert sens.interaction_k == val

    def test_invalid_interaction_k_raises(self):
        """Interaction K outside [0.10, 0.50] raises ValueError."""
        with pytest.raises(ValueError, match="interaction_k must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(interaction_k=0.05)
        with pytest.raises(ValueError, match="interaction_k must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(interaction_k=0.55)

    def test_valid_promo_sensitivity(self):
        """Valid promo sensitivity values are accepted."""
        for val in [0.10, 0.25, 0.50]:
            sens = SensitivityConfig(promo_sensitivity=val)
            assert sens.promo_sensitivity == val

    def test_invalid_promo_sensitivity_raises(self):
        """Promo sensitivity outside [0.10, 0.50] raises ValueError."""
        with pytest.raises(ValueError, match="promo_sensitivity must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(promo_sensitivity=0.05)
        with pytest.raises(ValueError, match="promo_sensitivity must be in \\[0.1, 0.5\\]"):
            SensitivityConfig(promo_sensitivity=0.55)


class TestScenarioConfig:
    """Tests for ScenarioConfig dataclass."""

    def test_default_scenario_config(self):
        """Default ScenarioConfig has base values."""
        scenario = ScenarioConfig()
        assert scenario.name == "base"
        assert isinstance(scenario.macro, MacroConfig)
        assert isinstance(scenario.promo, PromoConfig)
        assert isinstance(scenario.sensitivity, SensitivityConfig)
        assert scenario.market_demand_override is None
        assert scenario.marketing_effectiveness_override is None

    def test_valid_market_demand_override(self):
        """Valid market demand override is accepted."""
        scenario = ScenarioConfig(market_demand_override=0.05)
        assert scenario.market_demand_override == 0.05

    def test_market_demand_override_clipped_at_calculation(self):
        """Market demand override outside [-0.10, 0.10] gets clipped at calculation time."""
        # Construction no longer raises, but value gets clipped when used
        scenario = ScenarioConfig(market_demand_override=0.15)
        assert scenario.market_demand_override == 0.15  # Stored as-is
        # But getter clips it
        assert scenario.get_market_demand(2027, 1) == 0.10

        scenario = ScenarioConfig(market_demand_override=-0.15)
        assert scenario.market_demand_override == -0.15
        assert scenario.get_market_demand(2027, 1) == -0.10

    def test_valid_marketing_effectiveness_override(self):
        """Valid marketing effectiveness override is accepted."""
        scenario = ScenarioConfig(marketing_effectiveness_override=-0.05)
        assert scenario.marketing_effectiveness_override == -0.05

    def test_marketing_effectiveness_override_clipped_at_calculation(self):
        """Marketing effectiveness override outside [-0.10, 0.10] gets clipped at calculation time."""
        # Construction no longer raises, but value gets clipped when used
        scenario = ScenarioConfig(marketing_effectiveness_override=0.15)
        assert scenario.marketing_effectiveness_override == 0.15  # Stored as-is
        # But getter clips it
        assert scenario.get_marketing_effectiveness(2027, 1) == 0.10

        scenario = ScenarioConfig(marketing_effectiveness_override=-0.15)
        assert scenario.marketing_effectiveness_override == -0.15
        assert scenario.get_marketing_effectiveness(2027, 1) == -0.10

    def test_get_market_demand_uses_override(self):
        """get_market_demand returns override when set."""
        scenario = ScenarioConfig(market_demand_override=0.07)
        assert scenario.get_market_demand(2027, 1) == 0.07
        assert scenario.get_market_demand(2027, 1, "2027-01") == 0.07

    def test_get_market_demand_uses_macro(self):
        """get_market_demand calculates from macro when no override."""
        scenario = ScenarioConfig(
            macro=MacroConfig(
                quarterly_scores={
                    (2027, 1): {
                        "military_situation": 5,
                        "tax_policy": 0,
                        "economic_recovery_funding": 0,
                    }
                }
            )
        )
        # 5 * 0.8 = 4.0 pp = 0.04 decimal
        assert scenario.get_market_demand(2027, 1) == 0.04

    def test_get_marketing_effectiveness_uses_override(self):
        """get_marketing_effectiveness returns override when set."""
        scenario = ScenarioConfig(marketing_effectiveness_override=0.03)
        assert scenario.get_marketing_effectiveness(2027, 1) == 0.03

    def test_get_marketing_effectiveness_uses_macro(self):
        """get_marketing_effectiveness calculates from macro when no override."""
        scenario = ScenarioConfig(
            macro=MacroConfig(quarterly_scores={(2027, 1): {"military_situation": 5}})
        )
        # Default marketing effectiveness coefficients are 0.0
        assert scenario.get_marketing_effectiveness(2027, 1) == 0.0


class TestScenarioTemplates:
    """Tests for the three default scenario templates."""

    def test_optimistic_scenario_values(self):
        """Optimistic scenario has correct initial values."""
        scenario = create_optimistic_scenario()

        assert scenario.name == "optimistic"

        # Macro: all zeros (no predefined optimistic macro scores)
        assert scenario.macro.quarterly_scores == {}
        assert scenario.macro.monthly_overrides == {}

        # Promo: +15% budget, intensity +3, coeff 0.02
        assert scenario.promo.budget_deviation == 0.15
        assert scenario.promo.intensity == 3
        assert scenario.promo.conversion_coeff == 0.02
        assert scenario.promo.intensity_ratio == 1.06  # 1 + 0.02*3
        assert scenario.promo.intensity_change_pct == 0.06

        # Sensitivity: optimistic values
        assert scenario.sensitivity.demand_sensitivity == 0.80
        assert scenario.sensitivity.marketing_sensitivity == 0.45
        assert scenario.sensitivity.interaction_k == 0.40
        assert scenario.sensitivity.promo_sensitivity == 0.40

        # Overrides: None for market_demand, 0 for marketing_effectiveness
        assert scenario.market_demand_override is None
        assert scenario.marketing_effectiveness_override == 0.0

    def test_base_scenario_values(self):
        """Base scenario has correct initial values."""
        scenario = create_base_scenario()

        assert scenario.name == "base"

        # Macro: all zeros
        assert scenario.macro.quarterly_scores == {}

        # Promo: 0% budget, intensity 0
        assert scenario.promo.budget_deviation == 0.0
        assert scenario.promo.intensity == 0
        assert scenario.promo.conversion_coeff == 0.02
        assert scenario.promo.intensity_ratio == 1.0
        assert scenario.promo.intensity_change_pct == 0.0

        # Sensitivity: base values
        assert scenario.sensitivity.demand_sensitivity == 0.55
        assert scenario.sensitivity.marketing_sensitivity == 0.30
        assert scenario.sensitivity.interaction_k == 0.25
        assert scenario.sensitivity.promo_sensitivity == 0.25

        # Overrides
        assert scenario.market_demand_override is None
        assert scenario.marketing_effectiveness_override == 0.0

    def test_pessimistic_scenario_values(self):
        """Pessimistic scenario has correct initial values."""
        scenario = create_pessimistic_scenario()

        assert scenario.name == "pessimistic"

        # Macro: all zeros (no predefined pessimistic macro scores)
        assert scenario.macro.quarterly_scores == {}

        # Promo: -15% budget, intensity -3
        assert scenario.promo.budget_deviation == -0.15
        assert scenario.promo.intensity == -3
        assert scenario.promo.conversion_coeff == 0.02
        assert scenario.promo.intensity_ratio == 0.94  # 1 + 0.02*(-3)
        assert scenario.promo.intensity_change_pct == -0.06

        # Sensitivity: pessimistic values
        assert scenario.sensitivity.demand_sensitivity == 0.20
        assert scenario.sensitivity.marketing_sensitivity == 0.10
        assert scenario.sensitivity.interaction_k == 0.10
        assert scenario.sensitivity.promo_sensitivity == 0.10

        # Overrides
        assert scenario.market_demand_override is None
        assert scenario.marketing_effectiveness_override == 0.0

    def test_default_scenarios_dict(self):
        """DEFAULT_SCENARIOS contains all three scenarios."""
        assert set(DEFAULT_SCENARIOS.keys()) == {"optimistic", "base", "pessimistic"}
        assert isinstance(DEFAULT_SCENARIOS["optimistic"], ScenarioConfig)
        assert isinstance(DEFAULT_SCENARIOS["base"], ScenarioConfig)
        assert isinstance(DEFAULT_SCENARIOS["pessimistic"], ScenarioConfig)

    def test_get_scenario(self):
        """get_scenario returns correct scenario by name."""
        assert get_scenario("optimistic").name == "optimistic"
        assert get_scenario("base").name == "base"
        assert get_scenario("pessimistic").name == "pessimistic"

    def test_get_scenario_invalid_raises(self):
        """get_scenario raises ValueError for unknown name."""
        with pytest.raises(ValueError, match="Unknown scenario: unknown"):
            get_scenario("unknown")


class TestIntegration:
    """Integration tests for scenario configurations."""

    def test_base_scenario_reproduces_original_forecast(self):
        """Base scenario with zero deviations should reproduce original GB forecast.

        This is a design verification - the base scenario has:
        - All macro scores = 0
        - Budget deviation = 0%
        - Promo intensity = 0
        - Marketing effectiveness override = 0
        - Market demand override = None (derived from macro = 0)

        This configuration should produce no adjustments to the base forecast.
        """
        base = create_base_scenario()

        # Verify all adjustment sources are zero/neutral
        assert base.macro.quarterly_scores == {}
        assert base.promo.budget_deviation == 0.0
        assert base.promo.intensity == 0
        assert base.promo.intensity_ratio == 1.0
        assert base.marketing_effectiveness_override == 0.0
        assert base.market_demand_override is None

        # Market demand from macro should be 0
        assert base.get_market_demand(2027, 1) == 0.0
        assert base.get_marketing_effectiveness(2027, 1) == 0.0

    def test_scenarios_are_immutable(self):
        """Scenario configs are frozen dataclasses (immutable)."""
        from dataclasses import is_dataclass

        assert is_dataclass(MacroConfig)
        assert is_dataclass(PromoConfig)
        assert is_dataclass(SensitivityConfig)
        assert is_dataclass(ScenarioConfig)

        # Verify frozen=True by attempting modification
        scenario = create_base_scenario()
        with pytest.raises(AttributeError):
            scenario.name = "modified"
        with pytest.raises(AttributeError):
            scenario.promo.budget_deviation = 0.5

    def test_macro_config_immutable(self):
        """MacroConfig is frozen."""
        macro = MacroConfig()
        with pytest.raises(AttributeError):
            macro.quarterly_scores = {}

    def test_promo_config_immutable(self):
        """PromoConfig is frozen."""
        promo = PromoConfig()
        with pytest.raises(AttributeError):
            promo.intensity = 5

    def test_sensitivity_config_immutable(self):
        """SensitivityConfig is frozen."""
        sens = SensitivityConfig()
        with pytest.raises(AttributeError):
            sens.demand_sensitivity = 0.9


class TestMatrixIsolation:
    """Tests for impact matrix isolation (deep copy behavior)."""

    def test_default_matrix_isolation(self):
        """Each MacroConfig gets independent copy of DEFAULT_IMPACT_MATRIX."""
        macro1 = MacroConfig()
        macro2 = MacroConfig()

        # Modify macro1's matrix
        macro1.impact_matrix["military_situation"]["market_demand"] = 1.0

        # macro2 should be unaffected
        assert macro2.impact_matrix["military_situation"]["market_demand"] == 0.8
        # DEFAULT_IMPACT_MATRIX should be unaffected
        assert DEFAULT_IMPACT_MATRIX["military_situation"]["market_demand"] == 0.8

    def test_custom_matrix_isolation(self):
        """Custom matrix passed to MacroConfig is deep-copied."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro1 = MacroConfig(impact_matrix=custom_matrix)
        macro2 = MacroConfig(impact_matrix=custom_matrix)

        # Modify macro1's matrix
        macro1.impact_matrix["military_situation"]["market_demand"] = 1.0

        # macro2 should be unaffected
        assert macro2.impact_matrix["military_situation"]["market_demand"] == 0.8
        # Original custom_matrix should be unaffected
        assert custom_matrix["military_situation"]["market_demand"] == 0.8

    def test_matrix_coefficient_editable(self):
        """Individual matrix coefficients can be edited after construction."""
        macro = MacroConfig()
        # This should work (mutable nested dicts)
        macro.impact_matrix["military_situation"]["market_demand"] = 1.5
        macro.impact_matrix["tax_policy"]["marketing_effectiveness"] = 0.2

        assert macro.impact_matrix["military_situation"]["market_demand"] == 1.5
        assert macro.impact_matrix["tax_policy"]["marketing_effectiveness"] == 0.2

    def test_matrix_reassignment_frozen(self):
        """Reassigning the entire impact_matrix is blocked by frozen=True."""
        macro = MacroConfig()
        with pytest.raises(AttributeError):
            macro.impact_matrix = {
                "military_situation": {"market_demand": 1.0, "marketing_effectiveness": 0.0}
            }


class TestMonthlyOverrideValidation:
    """Tests for monthly override date validation."""

    def test_valid_months_accepted(self):
        """Valid calendar months (1-12) are accepted."""
        for month in range(1, 13):
            month_str = f"2027-{month:02d}"
            macro = MacroConfig(monthly_overrides={month_str: {"military_situation": 1}})
            assert month_str in macro.monthly_overrides

    def test_invalid_month_13_rejected(self):
        """Month 13 is rejected."""
        with pytest.raises(ValueError, match="Invalid month in monthly override: 13"):
            MacroConfig(monthly_overrides={"2026-13": {"military_situation": 1}})

    def test_invalid_month_00_rejected(self):
        """Month 00 is rejected."""
        with pytest.raises(ValueError, match="Invalid month in monthly override: 0"):
            MacroConfig(monthly_overrides={"2026-00": {"military_situation": 1}})

    def test_invalid_month_99_rejected(self):
        """Month 99 is rejected."""
        with pytest.raises(ValueError, match="Invalid month in monthly override: 99"):
            MacroConfig(monthly_overrides={"2026-99": {"military_situation": 1}})


class TestNumericValidation:
    """Tests for NaN, infinity, and boolean rejection in numeric parameters."""

    def test_nan_rejected_in_sensitivity(self):
        """NaN is rejected for sensitivity parameters."""
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(demand_sensitivity=math.nan)
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(marketing_sensitivity=math.nan)
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(interaction_k=math.nan)
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(promo_sensitivity=math.nan)

    def test_positive_infinity_rejected_in_sensitivity(self):
        """Positive infinity is rejected for sensitivity parameters."""
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(demand_sensitivity=math.inf)

    def test_negative_infinity_rejected_in_sensitivity(self):
        """Negative infinity is rejected for sensitivity parameters."""
        with pytest.raises(ValueError, match="must be a finite number"):
            SensitivityConfig(demand_sensitivity=-math.inf)

    def test_nan_rejected_in_promo_config(self):
        """NaN is rejected for promo config parameters."""
        with pytest.raises(ValueError, match="must be a finite number"):
            PromoConfig(budget_deviation=math.nan)
        with pytest.raises(ValueError, match="must be a finite number"):
            PromoConfig(conversion_coeff=math.nan)

    def test_infinity_rejected_in_promo_config(self):
        """Infinity is rejected for promo config parameters."""
        with pytest.raises(ValueError, match="must be a finite number"):
            PromoConfig(budget_deviation=math.inf)
        with pytest.raises(ValueError, match="must be a finite number"):
            PromoConfig(conversion_coeff=math.inf)

    def test_nan_rejected_in_scenario_overrides(self):
        """NaN is rejected for scenario overrides."""
        with pytest.raises(ValueError, match="must be a finite number"):
            ScenarioConfig(market_demand_override=math.nan)
        with pytest.raises(ValueError, match="must be a finite number"):
            ScenarioConfig(marketing_effectiveness_override=math.nan)

    def test_infinity_rejected_in_scenario_overrides(self):
        """Infinity is rejected for scenario overrides."""
        with pytest.raises(ValueError, match="must be a finite number"):
            ScenarioConfig(market_demand_override=math.inf)
        with pytest.raises(ValueError, match="must be a finite number"):
            ScenarioConfig(marketing_effectiveness_override=math.inf)

    def test_nan_rejected_in_impact_matrix(self):
        """NaN is rejected for impact matrix coefficients."""
        bad_matrix = copy.deepcopy(DEFAULT_IMPACT_MATRIX)
        bad_matrix["military_situation"]["market_demand"] = math.nan
        with pytest.raises(ValueError, match="must be a finite number"):
            MacroConfig(impact_matrix=bad_matrix)

    def test_infinity_rejected_in_impact_matrix(self):
        """Infinity is rejected for impact matrix coefficients."""
        bad_matrix = copy.deepcopy(DEFAULT_IMPACT_MATRIX)
        bad_matrix["military_situation"]["market_demand"] = math.inf
        with pytest.raises(ValueError, match="must be a finite number"):
            MacroConfig(impact_matrix=bad_matrix)

    def test_bool_rejected_in_sensitivity(self):
        """Boolean is rejected for sensitivity parameters."""
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            SensitivityConfig(demand_sensitivity=True)  # True == 1
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            SensitivityConfig(demand_sensitivity=False)  # False == 0

    def test_bool_rejected_in_promo_config(self):
        """Boolean is rejected for promo config parameters."""
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            PromoConfig(budget_deviation=True)
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            PromoConfig(conversion_coeff=False)

    def test_bool_rejected_in_scenario_overrides(self):
        """Boolean is rejected for scenario overrides."""
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            ScenarioConfig(market_demand_override=True)
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            ScenarioConfig(marketing_effectiveness_override=False)

    def test_bool_rejected_in_macro_scores(self):
        """Boolean is rejected for macro scores."""
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            MacroConfig(quarterly_scores={(2027, 1): {"military_situation": True}})
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            MacroConfig(monthly_overrides={"2027-01": {"tax_policy": False}})

    def test_bool_rejected_in_promo_intensity(self):
        """Boolean is rejected for promo intensity."""
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            PromoConfig(intensity=True)
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            PromoConfig(intensity=False)

    def test_bool_rejected_in_impact_matrix(self):
        """Boolean is rejected for impact matrix coefficients."""
        bad_matrix = copy.deepcopy(DEFAULT_IMPACT_MATRIX)
        bad_matrix["military_situation"]["market_demand"] = True
        with pytest.raises(ValueError, match="must be a numeric value, not boolean"):
            MacroConfig(impact_matrix=bad_matrix)


class TestMarketingEffectivenessHybridMode:
    """Tests for Marketing Effectiveness hybrid mode: None = matrix, numeric = override."""

    def test_none_uses_macro_matrix(self):
        """marketing_effectiveness_override=None uses macro matrix calculation."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 5, "tax_policy": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=None)
        # 5*0.1 + 5*0.05 = 0.5 + 0.25 = 0.75 pp = 0.0075
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1), 0.0075)

    def test_zero_override_replaces_matrix(self):
        """marketing_effectiveness_override=0.0 overrides matrix calculation."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 5, "tax_policy": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=0.0)
        # Override wins, matrix value ignored
        assert scenario.get_marketing_effectiveness(2027, 1) == 0.0

    def test_negative_override_replaces_matrix(self):
        """Negative override replaces matrix calculation."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 5, "tax_policy": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=-0.05)
        assert scenario.get_marketing_effectiveness(2027, 1) == -0.05

    def test_quarterly_scores_work_with_none(self):
        """Quarterly scores affect marketing effectiveness when override is None."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={
                (2027, 1): {"military_situation": 3},
                (2027, 2): {"military_situation": 5},
            },
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=None)
        # Q1: 3 * 0.1 = 0.3 pp = 0.003
        # Q2: 5 * 0.1 = 0.5 pp = 0.005
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1), 0.003)
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 2), 0.005)

    def test_monthly_override_works_with_none(self):
        """Monthly override affects marketing effectiveness when override is None."""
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
        # Without month, uses quarterly
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1), 0.001)

    def test_market_demand_and_marketing_effectiveness_independent(self):
        """Market Demand and Marketing Effectiveness are calculated independently."""
        custom_matrix = {
            "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.1},
            "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.05},
            "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
        }
        macro = MacroConfig(
            quarterly_scores={(2027, 1): {"military_situation": 5, "tax_policy": 5}},
            impact_matrix=custom_matrix,
        )
        scenario = ScenarioConfig(macro=macro, marketing_effectiveness_override=None)
        # Market Demand: 5*0.8 + 5*0.5 = 4.0 + 2.5 = 6.5 pp = 0.065
        # Marketing Effectiveness: 5*0.1 + 5*0.05 = 0.5 + 0.25 = 0.75 pp = 0.0075
        assert math.isclose(scenario.get_market_demand(2027, 1), 0.065)
        assert math.isclose(scenario.get_marketing_effectiveness(2027, 1), 0.0075)


class TestTemplateInitialValues:
    """Tests for template initial values matching sensitivity ranges."""

    def test_optimistic_sensitivity_in_ranges(self):
        """Optimistic scenario sensitivities within declared ranges."""
        opt = create_optimistic_scenario()
        assert (
            DEMAND_SENSITIVITY_RANGE[0]
            <= opt.sensitivity.demand_sensitivity
            <= DEMAND_SENSITIVITY_RANGE[1]
        )
        assert (
            MARKETING_SENSITIVITY_RANGE[0]
            <= opt.sensitivity.marketing_sensitivity
            <= MARKETING_SENSITIVITY_RANGE[1]
        )
        assert INTERACTION_K_RANGE[0] <= opt.sensitivity.interaction_k <= INTERACTION_K_RANGE[1]
        assert (
            PROMO_SENSITIVITY_RANGE[0]
            <= opt.sensitivity.promo_sensitivity
            <= PROMO_SENSITIVITY_RANGE[1]
        )

    def test_base_sensitivity_in_ranges(self):
        """Base scenario sensitivities within declared ranges."""
        base = create_base_scenario()
        assert (
            DEMAND_SENSITIVITY_RANGE[0]
            <= base.sensitivity.demand_sensitivity
            <= DEMAND_SENSITIVITY_RANGE[1]
        )
        assert (
            MARKETING_SENSITIVITY_RANGE[0]
            <= base.sensitivity.marketing_sensitivity
            <= MARKETING_SENSITIVITY_RANGE[1]
        )
        assert INTERACTION_K_RANGE[0] <= base.sensitivity.interaction_k <= INTERACTION_K_RANGE[1]
        assert (
            PROMO_SENSITIVITY_RANGE[0]
            <= base.sensitivity.promo_sensitivity
            <= PROMO_SENSITIVITY_RANGE[1]
        )

    def test_pessimistic_sensitivity_in_ranges(self):
        """Pessimistic scenario sensitivities within declared ranges."""
        pess = create_pessimistic_scenario()
        assert (
            DEMAND_SENSITIVITY_RANGE[0]
            <= pess.sensitivity.demand_sensitivity
            <= DEMAND_SENSITIVITY_RANGE[1]
        )
        assert (
            MARKETING_SENSITIVITY_RANGE[0]
            <= pess.sensitivity.marketing_sensitivity
            <= MARKETING_SENSITIVITY_RANGE[1]
        )
        assert INTERACTION_K_RANGE[0] <= pess.sensitivity.interaction_k <= INTERACTION_K_RANGE[1]
        assert (
            PROMO_SENSITIVITY_RANGE[0]
            <= pess.sensitivity.promo_sensitivity
            <= PROMO_SENSITIVITY_RANGE[1]
        )

    def test_optimistic_promo_deviation_initial(self):
        """Optimistic initial budget deviation is +15%."""
        opt = create_optimistic_scenario()
        assert opt.promo.budget_deviation == 0.15

    def test_base_promo_deviation_initial(self):
        """Base initial budget deviation is 0%."""
        base = create_base_scenario()
        assert base.promo.budget_deviation == 0.0

    def test_pessimistic_promo_deviation_initial(self):
        """Pessimistic initial budget deviation is -15%."""
        pess = create_pessimistic_scenario()
        assert pess.promo.budget_deviation == -0.15


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
