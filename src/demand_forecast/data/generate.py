"""
Synthetic data generation for Demand Forecasting project (Phase 2).

Generates realistic monthly revenue data for a hypothetical $20M manufacturer
with piecewise trend, explicit seasonality, ROAS-based marketing,
Ukrainian calendar with wartime rules, and natural outliers.

Business Assumptions (Approved Specification):
- Historical period: January 2019 – October 2026 (94 months)
- Forecast period: November 2026 – December 2027 (14 months)
- Reference: January 2022 = t=0, base revenue = $1,600,000
- Piecewise trend with 4 phases and exact reference values
- Explicit 12-value seasonal profile (zero-sum)
- Gross-margin trajectory (monthly profile, annual repeat)
- Promotions: Mar, Jun, Sep, Nov (15% of trend)
- Marketing: Deterministic piecewise, ROAS=2.0 (scenarios 1.8/2.2)
- Ukrainian calendar: Pre-war excludes holidays; wartime no exclusion
- Working-day effect: 2% elasticity, reference 21.67
- Natural outliers: 2% monthly, ±3× noise_sigma (dynamic, noise_sigma = trend * 0.04)
- Target variable: total_revenue
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecast.config import DataConfig, config


@dataclass(frozen=True)
class GenerationMetadata:
    """Metadata about the generated dataset."""

    n_observations: int
    date_range: tuple
    annual_totals: dict
    quality_issues_enabled: bool
    duplicate_row_index: list | None = None
    missing_marketing_indices: list | None = None
    outlier_index: int | None = None
    random_seed: int = 42
    # Phase 2 additions
    n_historical_months: int = 94
    n_forecast_months: int = 14
    reference_date: str = "2022-01-01"
    trend_phases: list[dict] | None = None
    seasonal_adjustments: dict[int, float] | None = None
    gross_margin_profile: dict[int, float] | None = None


# ============================================================
# UKRAINIAN CALENDAR HELPERS
# ============================================================

UKRAINIAN_FIXED_HOLIDAYS = {
    1: [1, 7],  # New Year, Orthodox Christmas
    3: [8],  # International Women's Day
    5: [1, 9],  # Labor Day, Victory Day
    6: [28],  # Constitution Day
    7: [15],  # Statehood Day
    8: [24],  # Independence Day
    10: [14],  # Defenders Day
    12: [25],  # Catholic Christmas
}

WARTIME_START = pd.Timestamp("2022-02-24")


def calculate_orthodox_easter(year: int) -> pd.Timestamp:
    """
    Proper Julian-calendar Orthodox Easter calculation (Meeus Julian algorithm),
    converted to Gregorian calendar.

    Algorithm: Meeus "Astronomical Algorithms" Chapter 33 (Julian Easter)
    Then convert Julian date to Gregorian by adding the appropriate offset.

    Known Orthodox Easter dates (Gregorian) for validation:
    - 2019: April 28
    - 2020: April 19
    - 2021: May 2
    - 2022: April 24
    """
    # Julian calendar Easter calculation (Meeus algorithm for Julian calendar)
    a = year % 4
    b = year % 7
    c = year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month = (d + e + 114) // 31
    day = ((d + e + 114) % 31) + 1

    # This gives Julian calendar date. Convert to Gregorian.
    # For years 1900-2099, Julian is 13 days behind Gregorian.
    julian_date = pd.Timestamp(year=year, month=month, day=day)
    gregorian_date = julian_date + pd.Timedelta(days=13)

    return gregorian_date


def calculate_ukrainian_working_days(
    year: int, month: int, cfg: DataConfig
) -> tuple[int, bool, int]:
    """
    APPROVED RULES:
    - Pre-war (before 2022-02-24): Mon-Fri, EXCLUDING fixed + movable official UA holidays.
      Weekend holiday treatment (MODELING ASSUMPTION):
      A public holiday falling on Saturday or Sunday does not reduce the working-day count
      and is not transferred to another weekday.
    - Wartime (2022-02-24 onward): Mon-Fri, WITHOUT excluding holidays.
    - NO curfew adjustment.
    Returns: (working_days, is_wartime, holiday_count)
    """
    is_wartime = (year > 2022) or (year == 2022 and month >= 2)

    first_day = pd.Timestamp(year=year, month=month, day=1)
    if month == 12:
        last_day = pd.Timestamp(year=year + 1, month=1, day=1) - pd.Timedelta(days=1)
    else:
        last_day = pd.Timestamp(year=year, month=month + 1, day=1) - pd.Timedelta(days=1)

    dates = pd.date_range(first_day, last_day, freq="D")
    working_days = sum(1 for d in dates if d.weekday() < 5)
    holiday_count = 0

    if not is_wartime:
        # Collect fixed holidays in this month
        holiday_dates = []
        for day in cfg.ukrainian_fixed_holidays.get(month, []):
            holiday_dates.append(pd.Timestamp(year=year, month=month, day=day))

        # Add movable: Orthodox Easter, Pentecost
        easter = calculate_orthodox_easter(year)
        pentecost = easter + pd.Timedelta(days=49)
        if easter.month == month:
            holiday_dates.append(easter)
        if pentecost.month == month:
            holiday_dates.append(pentecost)

        # Exclude ONLY weekday holidays. Weekend holidays = no reduction.
        for hd in holiday_dates:
            if hd.weekday() < 5:
                working_days -= 1
                holiday_count += 1

    return working_days, is_wartime, holiday_count


# ============================================================
# CORE COMPONENT CALCULATIONS
# ============================================================


def calculate_piecewise_trend(dates: pd.DatetimeIndex, cfg: DataConfig) -> np.ndarray:
    """
    Piecewise linear trend with EXACT approved boundaries and reference values.

    Phases (inclusive start, inclusive end):
    1. Growth:   2019-01 to 2022-01  (37 months)  slope = +5,000
    2. Decline:  2022-02 to 2024-09  (32 months)  slope = -17,500
    3. Recovery: 2024-10 to 2026-10  (25 months)  slope = +16,000
    4. Forecast: 2026-11 to 2027-12  (14 months)  slope = +5,000

    Continuity enforced at: 2022-01/2022-02, 2024-09/2024-10, 2026-10/2026-11

    Reference values (MUST match):
    - 2019-01: 1,420,000
    - 2022-01: 1,600,000  (t=0)
    - 2024-09: 1,040,000
    - 2026-10: 1,440,000
    - 2027-12: 1,510,000
    """
    ref_date = pd.Timestamp(cfg.reference_date)  # 2022-01-01
    t_months = (dates.year - ref_date.year) * 12 + (dates.month - ref_date.month)

    phases = cfg.trend_phases
    intercepts = {}

    for i, phase in enumerate(phases):
        phase_start = pd.Timestamp(phase["start"] + "-01")
        phase_end = pd.Timestamp(phase["end"] + "-01") + pd.offsets.MonthEnd(1)

        if i == 0:
            # Growth phase: reference date (Jan 2022, t=0) is at the END of this phase.
            # Trend at t=0 should equal base_revenue_at_reference = 1,600,000.
            # trend(t) = intercept + slope * t
            # At t=0: trend = intercept = 1,600,000
            intercepts[phase["name"]] = cfg.base_revenue_at_reference
        else:
            # Continuity from previous phase end
            prev_phase = phases[i - 1]
            prev_end = pd.Timestamp(prev_phase["end"] + "-01") + pd.offsets.MonthEnd(1)
            prev_end_t = (prev_end.year - ref_date.year) * 12 + (prev_end.month - ref_date.month)
            prev_value = intercepts[prev_phase["name"]] + prev_phase["slope"] * prev_end_t
            intercepts[phase["name"]] = prev_value - phase["slope"] * prev_end_t

    trend = np.zeros(len(dates))
    for phase in phases:
        phase_start = pd.Timestamp(phase["start"] + "-01")
        phase_end = pd.Timestamp(phase["end"] + "-01") + pd.offsets.MonthEnd(1)
        mask = (dates >= phase_start) & (dates <= phase_end)
        trend[mask] = intercepts[phase["name"]] + phase["slope"] * t_months[mask]

    # Verification assertions
    jan_2019_idx = np.where((dates.year == 2019) & (dates.month == 1))[0][0]
    jan_2022_idx = np.where((dates.year == 2022) & (dates.month == 1))[0][0]
    sep_2024_idx = np.where((dates.year == 2024) & (dates.month == 9))[0][0]
    oct_2026_idx = np.where((dates.year == 2026) & (dates.month == 10))[0][0]
    dec_2027_idx = np.where((dates.year == 2027) & (dates.month == 12))[0][0]

    assert abs(trend[jan_2019_idx] - 1_420_000) < 1, f"Jan 2019 trend: {trend[jan_2019_idx]}"
    assert abs(trend[jan_2022_idx] - 1_600_000) < 1, f"Jan 2022 trend: {trend[jan_2022_idx]}"
    assert abs(trend[sep_2024_idx] - 1_040_000) < 1, f"Sep 2024 trend: {trend[sep_2024_idx]}"
    assert abs(trend[oct_2026_idx] - 1_440_000) < 1, f"Oct 2026 trend: {trend[oct_2026_idx]}"
    assert abs(trend[dec_2027_idx] - 1_510_000) < 1, f"Dec 2027 trend: {trend[dec_2027_idx]}"

    return trend


def calculate_seasonal_component(dates: pd.DatetimeIndex, cfg: DataConfig) -> np.ndarray:
    """Explicit lookup from approved 12-value table. Zero-sum verified."""
    # Verify zero-sum at config load
    assert abs(sum(cfg.seasonal_adjustments.values())) < 1e-9
    return np.array([cfg.seasonal_adjustments[d.month] for d in dates])


def calculate_promo_effect(
    trend: np.ndarray, dates: pd.DatetimeIndex, cfg: DataConfig
) -> np.ndarray:
    """15% of baseline trend during promo months (Mar, Jun, Sep, Nov)."""
    promo_indicator = np.array(
        [1 if d.month in cfg.promo_months else 0 for d in dates], dtype=np.float64
    )
    return trend * cfg.promo_lift_pct * promo_indicator


def calculate_marketing_budget(dates: pd.DatetimeIndex, cfg: DataConfig) -> np.ndarray:
    """
    Deterministic piecewise marketing budget. NO RANDOM NOISE.
    Each phase: budget = base + trend * months_since_phase_start
    """
    budget = np.zeros(len(dates))

    for phase in cfg.marketing_phases:
        phase_start = pd.Timestamp(phase["start"] + "-01")
        phase_end = pd.Timestamp(phase["end"] + "-01") + pd.offsets.MonthEnd(1)
        mask = (dates >= phase_start) & (dates <= phase_end)

        phase_dates = dates[mask]
        months_in_phase = np.arange(len(phase_dates))
        budget[mask] = phase["base"] + phase["trend"] * months_in_phase

    # Floor at 1000
    budget = np.maximum(budget, 1000)
    return budget


def calculate_marketing_effect(
    marketing_budget: np.ndarray, cfg: DataConfig, roas: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Linear ROAS model: revenue_increment = marketing_budget × ROAS
    Returns: (revenue_increment, roas_array)
    """
    if roas is None:
        roas = cfg.base_roas  # 2.0

    revenue_increment = marketing_budget * roas
    roas_arr = np.full_like(marketing_budget, roas)

    return revenue_increment, roas_arr


def calculate_working_day_effect(
    trend: np.ndarray, working_days: np.ndarray, cfg: DataConfig
) -> np.ndarray:
    """trend × 0.02 × (wd - 21.67) / 21.67"""
    return (
        trend
        * cfg.working_day_elasticity
        * (working_days - cfg.reference_working_days)
        / cfg.reference_working_days
    )


def generate_noise_with_natural_outliers(
    n_obs: int,
    cfg: DataConfig,
    is_historical: np.ndarray | None = None,
    noise_sigma: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    APPROVED:
    - 2% independent monthly probability (historical only)
    - Magnitude: ±3 × noise_sigma (DYNAMIC, noise_sigma = trend * 0.04 per observation)
    - Random direction (50/50 positive/negative)
    - Multiple outliers per year allowed
    - NOT a mixture distribution
    - Forecast period: no noise, no natural outliers

    Returns: (noise, natural_outlier_flag, natural_outlier_effect)
    - noise: combined noise (base + outlier effect) for historical, zeros for forecast
    - natural_outlier_flag: 1 if natural outlier injected, 0 otherwise
    - natural_outlier_effect: the added outlier magnitude (±3×noise_sigma), 0 if no outlier
    """
    np.random.seed(cfg.random_seed + 100)

    noise = np.zeros(n_obs)
    natural_outlier_flag = np.zeros(n_obs, dtype=int)
    natural_outlier_effect = np.zeros(n_obs)

    if is_historical is None:
        # Default: all historical (backward compatibility)
        is_historical = np.ones(n_obs, dtype=bool)

    if noise_sigma is None:
        # Default: use config.noise_std for all (backward compatibility)
        noise_sigma = np.full(n_obs, cfg.noise_std)

    historical_mask = is_historical
    n_hist = historical_mask.sum()

    if n_hist > 0:
        # Generate base noise for historical months only
        # Base noise uses config.noise_std (50,000) as the standard deviation
        base_noise = np.random.normal(0, cfg.noise_std, n_hist)
        noise[historical_mask] = base_noise

        # Generate natural outliers for historical months only
        outlier_mask_hist = np.random.random(n_hist) < cfg.outlier_prob
        n_outliers = outlier_mask_hist.sum()

        if n_outliers > 0:
            # Get the noise_sigma values for the outlier months
            hist_indices = np.where(historical_mask)[0]
            outlier_indices = hist_indices[outlier_mask_hist]
            outlier_noise_sigma = noise_sigma[outlier_indices]

            # Magnitude = 3 × noise_sigma (dynamic per observation)
            signs = np.random.choice([-1, 1], size=n_outliers)
            magnitudes = 3 * outlier_noise_sigma * signs

            natural_outlier_flag[outlier_indices] = 1
            natural_outlier_effect[outlier_indices] = magnitudes
            noise[outlier_indices] += magnitudes

    return noise, natural_outlier_flag, natural_outlier_effect


def calculate_gross_profit_and_romi(
    revenue_increment: np.ndarray,
    marketing_budget: np.ndarray,
    dates: pd.DatetimeIndex,
    cfg: DataConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Gross margin varies by month per approved profile.
    Gross profit = revenue_increment × gross_margin(month)
    COGS = revenue_increment × (1 - gross_margin)
    ROMI = (revenue_increment - marketing_budget - COGS) / marketing_budget
    Marketing efficiency = revenue_increment / marketing_budget (same as ROAS)
    Profit margin = (revenue_increment - marketing_budget - COGS) / revenue_increment
    """
    gross_margins = np.array([cfg.gross_margin_profile[d.month] for d in dates])
    gross_profit = revenue_increment * gross_margins
    cogs = revenue_increment * (1 - gross_margins)

    romi = (revenue_increment - marketing_budget - cogs) / marketing_budget
    marketing_efficiency = revenue_increment / marketing_budget  # = ROAS
    profit_margin = (revenue_increment - marketing_budget - cogs) / revenue_increment

    return gross_profit, romi, marketing_efficiency, profit_margin


def _assign_trend_phase(dates: pd.DatetimeIndex, cfg: DataConfig) -> np.ndarray:
    """Assign trend phase label to each date."""
    phases = []
    for d in dates:
        if d <= pd.Timestamp("2022-01-31"):
            phases.append("growth")
        elif d <= pd.Timestamp("2024-09-30"):
            phases.append("decline")
        elif d <= pd.Timestamp("2026-10-31"):
            phases.append("recovery")
        else:
            phases.append("forecast")
    return np.array(phases)


# ============================================================
# MAIN GENERATION FUNCTIONS
# ============================================================


def generate_clean_data(cfg: DataConfig) -> tuple[pd.DataFrame, GenerationMetadata]:
    """
    Generate clean dataset per APPROVED spec.
    Period: Jan 2019 – Dec 2027 (108 months = 94 historical + 14 forecast)
    Target variable: total_revenue (historical only; NaN for forecast)
    """
    np.random.seed(cfg.random_seed)

    dates = pd.date_range(start=cfg.historical_start_date, end=cfg.forecast_end_date, freq=cfg.freq)
    n_obs = len(dates)
    assert n_obs == 108, f"Expected 108 months, got {n_obs}"

    # Historical/forecast split mask
    is_historical = dates <= pd.Timestamp(cfg.historical_end_date)
    is_forecast = dates > pd.Timestamp(cfg.historical_end_date)
    n_historical = is_historical.sum()
    n_forecast = is_forecast.sum()
    assert n_historical == 94, f"Expected 94 historical months, got {n_historical}"
    assert n_forecast == 14, f"Expected 14 forecast months, got {n_forecast}"

    # 1. Piecewise Trend
    trend = calculate_piecewise_trend(dates, cfg)

    # 2. Noise sigma (dynamic: trend * 0.04)
    noise_sigma = trend * 0.04

    # 3. Seasonal
    seasonal = calculate_seasonal_component(dates, cfg)

    # 4. Promotion
    promo_effect = calculate_promo_effect(trend, dates, cfg)
    promo_indicator = np.array([1 if d.month in cfg.promo_months else 0 for d in dates])

    # 5. Marketing Budget (deterministic)
    marketing_budget = calculate_marketing_budget(dates, cfg)

    # 6. Marketing Effect (ROAS = 2.0)
    marketing_revenue_inc, roas = calculate_marketing_effect(marketing_budget, cfg)

    # 7. Ukrainian Working Days
    wd_data = [calculate_ukrainian_working_days(d.year, d.month, cfg) for d in dates]
    working_days = np.array([wd[0] for wd in wd_data])
    is_wartime = np.array([wd[1] for wd in wd_data])
    holiday_count = np.array([wd[2] for wd in wd_data])

    # 8. Working-Day Effect
    wd_effect = calculate_working_day_effect(trend, working_days, cfg)

    # 9. Noise + Natural Outliers (historical only, using dynamic noise_sigma)
    noise, natural_outlier_flag, natural_outlier_effect = generate_noise_with_natural_outliers(
        n_obs, cfg, is_historical=is_historical, noise_sigma=noise_sigma
    )

    # 10. Total Revenue (historical only; NaN for forecast)
    total_revenue = np.full(n_obs, np.nan)
    total_revenue[is_historical] = (
        trend[is_historical]
        + seasonal[is_historical]
        + promo_effect[is_historical]
        + marketing_revenue_inc[is_historical]
        + wd_effect[is_historical]
        + noise[is_historical]
    )
    total_revenue[is_historical] = np.maximum(
        total_revenue[is_historical], cfg.base_revenue_at_reference * 0.1
    )

    # 11. Forecast Signal (deterministic scenario signal for ALL months)
    # This is NOT observed revenue and NOT an ML model prediction.
    # It is the sum of deterministic components: trend + seasonality + promo + marketing + wd_effect.
    forecast_signal = (
        trend
        + seasonal
        + promo_effect
        + marketing_revenue_inc
        + wd_effect
    )

    # 12. Gross Profit & ROMI (using gross_margin_profile)
    gross_profit, romi, marketing_eff, profit_margin = calculate_gross_profit_and_romi(
        marketing_revenue_inc, marketing_budget, dates, cfg
    )

    # Build DataFrame — MASTER DATASET COLUMNS
    df = pd.DataFrame(
        {
            # Identity
            "date": dates,
            "month": dates.month,
            "year": dates.year,
            "is_historical": is_historical.astype(int),
            "is_forecast": is_forecast.astype(int),
            # Target (historical only; NaN for forecast)
            "total_revenue": total_revenue,
            # Marketing
            "marketing_budget": marketing_budget,
            "roas": roas,
            "marketing_efficiency": marketing_eff,  # = ROAS
            # Promotion
            "promotion": promo_indicator.astype(int),
            # Calendar
            "working_days_ua": working_days,
            "is_wartime": is_wartime.astype(int),
            "holiday_count": holiday_count,
            # Profit metrics
            "gross_profit": gross_profit,
            "gross_margin": np.array([cfg.gross_margin_profile[d.month] for d in dates]),
            "romi": romi,
            "profit_margin": profit_margin,
            # Components (for decomposition/analysis)
            "trend_component": trend,
            "seasonal_component": seasonal,
            "promo_component": promo_effect,
            "marketing_component": marketing_revenue_inc,
            "working_day_component": wd_effect,
            "noise_component": noise,
            # Noise sigma (dynamic per observation: trend * 0.04)
            "noise_sigma": noise_sigma,
            # Natural outlier transparency
            "natural_outlier_flag": natural_outlier_flag,
            "natural_outlier_effect": natural_outlier_effect,
            # Forecast signal (deterministic scenario signal, NOT observed revenue)
            "forecast_signal": forecast_signal,
            # Trend phase indicator
            "trend_phase": _assign_trend_phase(dates, cfg),
        }
    )

    # Annual totals (historical only)
    hist_mask = is_historical
    annual_totals = df[hist_mask].groupby("year")["total_revenue"].sum().to_dict()

    metadata = GenerationMetadata(
        n_observations=n_obs,
        date_range=(dates[0], dates[-1]),
        annual_totals=annual_totals,
        quality_issues_enabled=False,
        random_seed=cfg.random_seed,
        n_historical_months=int(n_historical),
        n_forecast_months=int(n_forecast),
        reference_date=cfg.reference_date,
        trend_phases=cfg.trend_phases,
        seasonal_adjustments=cfg.seasonal_adjustments,
        gross_margin_profile=cfg.gross_margin_profile,
    )

    return df, metadata


def introduce_quality_issues(
    df_clean: pd.DataFrame, cfg: DataConfig
) -> tuple[pd.DataFrame, GenerationMetadata]:
    """
    Create corrupted dataset with DOCUMENTED artificial defects.
    Clean data retains natural outliers.
    Corrupted adds (deterministic indices using seed 43):
    """
    np.random.seed(cfg.random_seed + 1)  # Seed 43
    df = df_clean.copy()

    # Documented defect indices (reproducible)
    # Duplicate rows: indices 12 and 67 (exact copies appended)
    duplicate_indices = [12, 67]
    for idx in duplicate_indices:
        dup_row = df.iloc[[idx]].copy()
        df = pd.concat([df, dup_row], ignore_index=True)

    # Missing marketing_budget: indices 23, 45, 89
    missing_indices = [23, 45, 89]
    df.loc[missing_indices, "marketing_budget"] = np.nan

    # Injected anomalous revenue: index 34 (November 2021), direction=positive
    # Magnitude = 5 × noise_sigma (DYNAMIC, uses selected observation's noise_sigma = trend * 0.04)
    # For index 34 (Nov 2021): trend = $1,590,000, noise_sigma = $63,600, anomaly = +$318,000
    # Corrupted value = original clean total_revenue + anomaly_magnitude
    # Selection and direction are deterministic (documented in code)
    anomalous_idx = 34
    noise_sigma_at_idx = df.loc[anomalous_idx, "noise_sigma"]
    anomaly_magnitude = 5 * noise_sigma_at_idx  # 5 * 63,600 = 318,000
    df.loc[anomalous_idx, "total_revenue"] += anomaly_magnitude

    metadata = GenerationMetadata(
        n_observations=len(df),
        date_range=(df["date"].min(), df["date"].max()),
        annual_totals=df.groupby("year")["total_revenue"].sum().to_dict(),
        quality_issues_enabled=True,
        duplicate_row_index=duplicate_indices,
        missing_marketing_indices=missing_indices,
        outlier_index=anomalous_idx,
        random_seed=cfg.random_seed,
        n_historical_months=94,
        n_forecast_months=14,
        reference_date=cfg.reference_date,
        trend_phases=cfg.trend_phases,
        seasonal_adjustments=cfg.seasonal_adjustments,
        gross_margin_profile=cfg.gross_margin_profile,
    )

    return df, metadata


def generate_and_save_data(
    output_dir: Path, include_quality_issues: bool = False
) -> tuple[pd.DataFrame, GenerationMetadata]:
    """
    Generate data and save to parquet files.

    Args:
        output_dir: Directory to save files
        include_quality_issues: Whether to also save a version with quality issues

    Returns:
        Tuple of (clean DataFrame, clean metadata)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate clean data
    df_clean, meta_clean = generate_clean_data(config.data)

    # Save clean data
    clean_path = output_dir / "demand_clean.parquet"
    df_clean.to_parquet(clean_path, index=False)
    print(f"Clean data saved to: {clean_path}")  # noqa: T201
    print(f"  Observations: {meta_clean.n_observations}")  # noqa: T201
    print(f"  Date range: {meta_clean.date_range[0].date()} to {meta_clean.date_range[1].date()}")  # noqa: T201
    print(f"  Historical: {meta_clean.n_historical_months}, Forecast: {meta_clean.n_forecast_months}")  # noqa: T201
    print("  Annual totals (historical):")  # noqa: T201
    for year, total in meta_clean.annual_totals.items():
        print(f"    {year}: ${total:,.0f}")  # noqa: T201

    if include_quality_issues:
        # Generate data with quality issues
        df_dirty, meta_dirty = introduce_quality_issues(df_clean, config.data)

        # Save dirty data
        dirty_path = output_dir / "demand_with_issues.parquet"
        df_dirty.to_parquet(dirty_path, index=False)
        print(f"\nData with quality issues saved to: {dirty_path}")  # noqa: T201
        print(f"  Observations: {meta_dirty.n_observations} (includes 2 duplicates)")  # noqa: T201
        print("  Quality issues:")  # noqa: T201
        print(f"    Duplicate rows at indices: {meta_dirty.duplicate_row_index}")  # noqa: T201
        print(f"    Missing marketing_budget at indices: {meta_dirty.missing_marketing_indices}")  # noqa: T201
        print(f"    Anomalous revenue at index: {meta_dirty.outlier_index}")  # noqa: T201

    return df_clean, meta_clean


if __name__ == "__main__":
    # Run directly to generate data
    data_dir = Path(config.paths.data_raw)
    generate_and_save_data(data_dir, include_quality_issues=True)
