"""
Scenario configuration dataclasses for Phase 5 demand forecasting.

Provides typed configuration structures for macroeconomic scenarios,
promotional scenarios, and sensitivity parameters.
"""

import copy
import math
import re
from dataclasses import dataclass, field

# ============================================================
# ALLOWED VALUES (constants for validation)
# ============================================================

VALID_MACRO_SCORES: tuple[int, ...] = (-5, -3, -1, 0, 1, 3, 5)
VALID_PROMO_INTENSITY: tuple[int, ...] = (-5, -3, 0, 3, 5)

MACRO_FACTORS: tuple[str, ...] = ("military_situation", "tax_policy", "economic_recovery_funding")

# Initial impact matrix: percentage points per one score point
# Matrix coefficients are percentage points, NOT decimal percentages
# Example: military_situation score of +1 -> +0.8 pp market demand change
DEFAULT_IMPACT_MATRIX: dict[str, dict[str, float]] = {
    "military_situation": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
    "tax_policy": {"market_demand": 0.5, "marketing_effectiveness": 0.0},
    "economic_recovery_funding": {"market_demand": 0.8, "marketing_effectiveness": 0.0},
}

# Sensitivity parameter ranges
DEMAND_SENSITIVITY_RANGE: tuple[float, float] = (0.20, 0.90)
MARKETING_SENSITIVITY_RANGE: tuple[float, float] = (0.10, 0.50)
INTERACTION_K_RANGE: tuple[float, float] = (0.10, 0.50)
PROMO_SENSITIVITY_RANGE: tuple[float, float] = (0.10, 0.50)

# Market Demand and Marketing Effectiveness ranges
MARKET_DEMAND_RANGE: tuple[float, float] = (-0.10, 0.10)
MARKETING_EFFECTIVENESS_RANGE: tuple[float, float] = (-0.10, 0.10)

# Promotional budget deviation ranges
# Lower bound -1.0 allows Scenario Budget = 0 (baseline * (1 - 1.0) = 0)
# Upper bound +1.0 is a reasonable initial limit; can be extended if justified
BUDGET_DEVIATION_RANGE: tuple[float, float] = (-1.0, 1.0)  # -100% to +100%

# Promo intensity conversion coefficient
DEFAULT_INTENSITY_CONVERSION_COEFF: float = 0.02
INTENSITY_CONVERSION_COEFF_RANGE: tuple[float, float] = (0.001, 0.10)


# ============================================================
# VALIDATION HELPERS
# ============================================================

def _validate_macro_score(value: int, factor_name: str) -> None:
    """Validate a single macro factor score."""
    # Reject bool explicitly (bool is subclass of int in Python)
    if isinstance(value, bool):
        raise ValueError(
            f"{factor_name} score must be a numeric value, not boolean"
        )
    if value not in VALID_MACRO_SCORES:
        raise ValueError(
            f"Invalid {factor_name} score: {value}. "
            f"Allowed values: {VALID_MACRO_SCORES}"
        )


def _validate_promo_intensity(value: int) -> None:
    """Validate promotional intensity value."""
    # Reject bool explicitly (bool is subclass of int in Python)
    if isinstance(value, bool):
        raise ValueError(
            "Promotional intensity must be a numeric value, not boolean"
        )
    if value not in VALID_PROMO_INTENSITY:
        raise ValueError(
            f"Invalid promotional intensity: {value}. "
            f"Allowed values: {VALID_PROMO_INTENSITY}"
        )


def _validate_range(value: float, min_val: float, max_val: float, param_name: str) -> None:
    """Validate a float value is within range."""
    # Reject bool explicitly (bool is subclass of int in Python)
    if isinstance(value, bool):
        raise ValueError(
            f"{param_name} must be a numeric value, not boolean"
        )
    # Reject NaN and infinity
    if not math.isfinite(value):
        raise ValueError(
            f"{param_name} must be a finite number, got {value}"
        )
    if not (min_val <= value <= max_val):
        raise ValueError(
            f"{param_name} must be in [{min_val}, {max_val}], got {value}"
        )


def _validate_impact_matrix(matrix: dict[str, dict[str, float]]) -> None:
    """Validate impact matrix structure and values."""
    if set(matrix.keys()) != set(MACRO_FACTORS):
        raise ValueError(
            f"Impact matrix must have exactly these factors: {MACRO_FACTORS}. "
            f"Got: {list(matrix.keys())}"
        )
    for factor, coeffs in matrix.items():
        if set(coeffs.keys()) != {"market_demand", "marketing_effectiveness"}:
            raise ValueError(
                f"Factor '{factor}' must have 'market_demand' and 'marketing_effectiveness' keys. "
                f"Got: {list(coeffs.keys())}"
            )
        for key, val in coeffs.items():
            # Reject bool explicitly (bool is subclass of int in Python)
            if isinstance(val, bool):
                raise ValueError(
                    f"Impact matrix coefficient '{factor}.{key}' must be a numeric value, not boolean"
                )
            if not isinstance(val, (int, float)):
                raise ValueError(
                    f"Impact matrix coefficient '{factor}.{key}' must be numeric, got {type(val)}"
                )
            # Reject NaN and infinity
            if not math.isfinite(val):
                raise ValueError(
                    f"Impact matrix coefficient '{factor}.{key}' must be a finite number, got {val}"
                )


def _validate_quarterly_scores(scores: dict) -> None:
    """Validate quarterly macro scores structure with (year, quarter) tuple keys."""
    for key, factor_scores in scores.items():
        if not (isinstance(key, tuple) and len(key) == 2):
            raise ValueError(
                f"Quarterly key must be (year, quarter) tuple, got {key!r}"
            )
        year, quarter = key
        if isinstance(year, bool) or not isinstance(year, int) or year <= 0:
            raise ValueError(f"Year must be positive int, got {year!r}")
        if isinstance(quarter, bool) or not isinstance(quarter, int) or not (1 <= quarter <= 4):
            raise ValueError(f"Quarter must be 1-4, got {quarter!r}")
        if not isinstance(factor_scores, dict):
            raise ValueError(f"Quarter {key} scores must be a dict")
        for factor, score in factor_scores.items():
            if factor not in MACRO_FACTORS:
                raise ValueError(f"Unknown macro factor: {factor}")
            _validate_macro_score(score, factor)


def _validate_monthly_overrides(overrides: dict[str, dict[str, int]]) -> None:
    """Validate monthly macro overrides structure (YYYY-MM format)."""
    month_pattern = re.compile(r"^\d{4}-\d{2}$")
    for month_str, factor_scores in overrides.items():
        if not month_pattern.match(month_str):
            raise ValueError(f"Monthly override key must be YYYY-MM format, got '{month_str}'")
        # Validate month is a valid calendar month (1-12)
        try:
            month_num = int(month_str[5:7])
        except (ValueError, IndexError):
            raise ValueError(f"Monthly override key must be YYYY-MM format, got '{month_str}'") from None
        if not (1 <= month_num <= 12):
            raise ValueError(f"Invalid month in monthly override: {month_num} (must be 1-12)")
        if not isinstance(factor_scores, dict):
            raise ValueError(f"Month {month_str} scores must be a dict")
        for factor, score in factor_scores.items():
            if factor not in MACRO_FACTORS:
                raise ValueError(f"Unknown macro factor: {factor}")
            _validate_macro_score(score, factor)


# ============================================================
# DATACLASSES
# ============================================================

@dataclass(frozen=True)
class MacroConfig:
    """
    Macroeconomic factor configuration.

    Three factors with scores from {-5, -3, -1, 0, +1, +3, +5}.
    Zero means no material change relative to Base assumptions.

    Quarterly scores keyed by (year, quarter) tuple with optional monthly overrides (YYYY-MM).
    Monthly overrides take precedence over quarterly values.
    """

    # Quarterly scores: (year, quarter) -> {factor: score}
    quarterly_scores: dict[tuple[int, int], dict[str, int]] = field(default_factory=dict)

    # Monthly overrides: "YYYY-MM" -> {factor: score}
    monthly_overrides: dict[str, dict[str, int]] = field(default_factory=dict)

    # Editable impact matrix: percentage points per score point
    impact_matrix: dict[str, dict[str, float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_IMPACT_MATRIX)
    )

    def __post_init__(self) -> None:
        # Use object.__setattr__ because frozen=True
        object.__setattr__(self, "quarterly_scores", dict(self.quarterly_scores))
        object.__setattr__(self, "monthly_overrides", dict(self.monthly_overrides))
        # Deep copy to ensure nested dicts are independent
        object.__setattr__(self, "impact_matrix", copy.deepcopy(self.impact_matrix))

        _validate_quarterly_scores(self.quarterly_scores)
        _validate_monthly_overrides(self.monthly_overrides)
        _validate_impact_matrix(self.impact_matrix)

    def get_factor_score(self, factor: str, year: int, quarter: int, month: str | None = None) -> int:
        """
        Get effective score for a factor.

        Monthly override takes precedence over quarterly value.
        Returns 0 if not specified.

        Args:
            factor: Macro factor name
            year: Year (e.g., 2026, 2027)
            quarter: Quarter 1-4
            month: Optional "YYYY-MM" for monthly override precedence
        """
        # Check monthly override first
        if month and month in self.monthly_overrides:
            if factor in self.monthly_overrides[month]:
                return self.monthly_overrides[month][factor]
        # Fall back to year-quarter
        if (year, quarter) in self.quarterly_scores:
            if factor in self.quarterly_scores[(year, quarter)]:
                return self.quarterly_scores[(year, quarter)][factor]
        return 0

    def calculate_market_demand_impact(self, year: int, quarter: int, month: str | None = None) -> float:
        """
        Calculate market demand impact in percentage points.

        Sum over factors: score * impact_matrix[factor]["market_demand"]
        """
        total = 0.0
        for factor in MACRO_FACTORS:
            score = self.get_factor_score(factor, year, quarter, month)
            total += score * self.impact_matrix[factor]["market_demand"]
        return total

    def calculate_marketing_effectiveness_impact(self, year: int, quarter: int, month: str | None = None) -> float:
        """
        Calculate marketing effectiveness impact in percentage points.

        Sum over factors: score * impact_matrix[factor]["marketing_effectiveness"]
        Currently all coefficients are 0.0 in default matrix.
        """
        total = 0.0
        for factor in MACRO_FACTORS:
            score = self.get_factor_score(factor, year, quarter, month)
            total += score * self.impact_matrix[factor]["marketing_effectiveness"]
        return total


@dataclass(frozen=True)
class PromoConfig:
    """
    Promotional configuration.

    Uses existing synthetic marketing_budget as baseline promotional budget proxy.
    NOTE: This is a modeling assumption - general marketing budget is not the same
    as separately observed promotional spending.

    Budget deviation: percentage change from baseline (e.g., 0.15 = +15%).
    Promo intensity: discrete values from {-5, -3, 0, +3, +5}.
    IntensityRatio = 1 + conversion_coeff * intensity
    """

    budget_deviation: float = 0.0  # e.g., 0.15 for +15%, -0.15 for -15%
    intensity: int = 0  # From VALID_PROMO_INTENSITY
    conversion_coeff: float = DEFAULT_INTENSITY_CONVERSION_COEFF

    def __post_init__(self) -> None:
        _validate_range(self.budget_deviation, *BUDGET_DEVIATION_RANGE, "budget_deviation")
        _validate_promo_intensity(self.intensity)
        _validate_range(
            self.conversion_coeff, *INTENSITY_CONVERSION_COEFF_RANGE, "conversion_coeff"
        )

    @property
    def intensity_ratio(self) -> float:
        """Calculate intensity ratio: 1 + conversion_coeff * intensity."""
        return 1.0 + self.conversion_coeff * self.intensity

    @property
    def intensity_change_pct(self) -> float:
        """Intensity change as percentage (e.g., 0.06 for +6%)."""
        return self.conversion_coeff * self.intensity


@dataclass(frozen=True)
class SensitivityConfig:
    """
    Sensitivity parameters for scenario adjustments.

    All parameters must be within their allowed ranges.
    """

    demand_sensitivity: float = 0.55
    marketing_sensitivity: float = 0.30
    interaction_k: float = 0.25
    promo_sensitivity: float = 0.25

    def __post_init__(self) -> None:
        _validate_range(self.demand_sensitivity, *DEMAND_SENSITIVITY_RANGE, "demand_sensitivity")
        _validate_range(
            self.marketing_sensitivity, *MARKETING_SENSITIVITY_RANGE, "marketing_sensitivity"
        )
        _validate_range(self.interaction_k, *INTERACTION_K_RANGE, "interaction_k")
        _validate_range(self.promo_sensitivity, *PROMO_SENSITIVITY_RANGE, "promo_sensitivity")


@dataclass(frozen=True)
class ScenarioConfig:
    """
    Complete scenario configuration.

    Combines macro, promotional, and sensitivity configurations.
    Market Demand and Marketing Effectiveness can be manually overridden
    independently of macro-derived values.
    """

    name: str = "base"

    # Macroeconomic configuration
    macro: MacroConfig = field(default_factory=MacroConfig)

    # Promotional configuration
    promo: PromoConfig = field(default_factory=PromoConfig)

    # Sensitivity parameters
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)

    # Manual overrides (independent of macro calculations)
    # Market Demand: range [-0.10, +0.10], None means use macro-derived
    market_demand_override: float | None = None

    # Marketing Effectiveness: range [-0.10, +0.10], None means use macro-derived (currently 0)
    marketing_effectiveness_override: float | None = None

    def __post_init__(self) -> None:
        # Validate overrides if provided (finite, numeric, not boolean)
        # Range validation is deferred to calculate_macro_impact where clipping is applied
        if self.market_demand_override is not None:
            if isinstance(self.market_demand_override, bool):
                raise ValueError(
                    "market_demand_override must be a numeric value, not boolean"
                )
            if not isinstance(self.market_demand_override, (int, float)):
                raise ValueError(
                    f"market_demand_override must be a numeric value, got {type(self.market_demand_override).__name__}"
                )
            if not math.isfinite(self.market_demand_override):
                raise ValueError(
                    f"market_demand_override must be a finite number, got {self.market_demand_override}"
                )
        if self.marketing_effectiveness_override is not None:
            if isinstance(self.marketing_effectiveness_override, bool):
                raise ValueError(
                    "marketing_effectiveness_override must be a numeric value, not boolean"
                )
            if not isinstance(self.marketing_effectiveness_override, (int, float)):
                raise ValueError(
                    f"marketing_effectiveness_override must be a numeric value, got {type(self.marketing_effectiveness_override).__name__}"
                )
            if not math.isfinite(self.marketing_effectiveness_override):
                raise ValueError(
                    f"marketing_effectiveness_override must be a finite number, got {self.marketing_effectiveness_override}"
                )

    def get_market_demand(self, year: int, quarter: int, month: str | None = None) -> float:
        """
        Get effective market demand adjustment.

        Returns override if set (clipped to [-0.10, +0.10]), otherwise calculates from macro scores (clipped).
        Result is in decimal (e.g., 0.05 for +5%), NOT percentage points.
        """
        if self.market_demand_override is not None:
            # Apply clipping to override value
            return max(-0.10, min(0.10, self.market_demand_override))
        # Macro impact is in percentage points, convert to decimal and clip
        pp_impact = self.macro.calculate_market_demand_impact(year, quarter, month)
        return max(-0.10, min(0.10, pp_impact / 100.0))

    def get_marketing_effectiveness(self, year: int, quarter: int, month: str | None = None) -> float:
        """
        Get effective marketing effectiveness adjustment.

        Returns override if set (clipped to [-0.10, +0.10]), otherwise calculates from macro scores (clipped).
        Result is in decimal (e.g., 0.05 for +5%), NOT percentage points.
        """
        if self.marketing_effectiveness_override is not None:
            # Apply clipping to override value
            return max(-0.10, min(0.10, self.marketing_effectiveness_override))
        # Macro impact is in percentage points, convert to decimal and clip
        pp_impact = self.macro.calculate_marketing_effectiveness_impact(year, quarter, month)
        return max(-0.10, min(0.10, pp_impact / 100.0))


# ============================================================
# INITIAL SCENARIO TEMPLATES
# ============================================================

def create_optimistic_scenario() -> ScenarioConfig:
    """Create Optimistic scenario with approved initial values."""
    return ScenarioConfig(
        name="optimistic",
        macro=MacroConfig(),  # All factors at zero (no predefined optimistic macro scores)
        promo=PromoConfig(
            budget_deviation=0.15,   # +15%
            intensity=3,             # +3 -> +6% intensity change
            conversion_coeff=0.02,
        ),
        sensitivity=SensitivityConfig(
            demand_sensitivity=0.80,
            marketing_sensitivity=0.45,
            interaction_k=0.40,
            promo_sensitivity=0.40,
        ),
        market_demand_override=None,
        marketing_effectiveness_override=0.0,
    )


def create_base_scenario() -> ScenarioConfig:
    """Create Base scenario with approved initial values."""
    return ScenarioConfig(
        name="base",
        macro=MacroConfig(),  # All factors at zero
        promo=PromoConfig(
            budget_deviation=0.0,    # 0%
            intensity=0,             # 0 -> 0% intensity change
            conversion_coeff=0.02,
        ),
        sensitivity=SensitivityConfig(
            demand_sensitivity=0.55,
            marketing_sensitivity=0.30,
            interaction_k=0.25,
            promo_sensitivity=0.25,
        ),
        market_demand_override=None,
        marketing_effectiveness_override=0.0,
    )


def create_pessimistic_scenario() -> ScenarioConfig:
    """Create Pessimistic scenario with approved initial values."""
    return ScenarioConfig(
        name="pessimistic",
        macro=MacroConfig(),  # All factors at zero (no predefined pessimistic macro scores)
        promo=PromoConfig(
            budget_deviation=-0.15,  # -15%
            intensity=-3,            # -3 -> -6% intensity change
            conversion_coeff=0.02,
        ),
        sensitivity=SensitivityConfig(
            demand_sensitivity=0.20,
            marketing_sensitivity=0.10,
            interaction_k=0.10,
            promo_sensitivity=0.10,
        ),
        market_demand_override=None,
        marketing_effectiveness_override=0.0,
    )


# Convenience dictionary of all default scenarios
DEFAULT_SCENARIOS: dict[str, ScenarioConfig] = {
    "optimistic": create_optimistic_scenario(),
    "base": create_base_scenario(),
    "pessimistic": create_pessimistic_scenario(),
}


def get_scenario(name: str) -> ScenarioConfig:
    """Get a default scenario by name."""
    if name not in DEFAULT_SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {name}. Available: {list(DEFAULT_SCENARIOS.keys())}"
        )
    return DEFAULT_SCENARIOS[name]
