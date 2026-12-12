"""Generate a realistic 2-year daily Onion trading dataset for Karnataka mandis.

Covers Hubballi, Gadag, and Haveri from 2025-01-01 to 2026-12-12, modeling
seasonal Kharif gluts, monsoon lean periods, Sunday market closures, and a
December 2026 unseasonal rain panic-dump arbitrage scenario.
"""

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42
START_DATE = "2025-01-01"
END_DATE = "2026-12-12"
OUTPUT_PATH = Path("./processed_data/karnataka_onion_clean.csv")

MANDI_CONFIG = {
    "Hubballi": {
        "base_arrivals": 500.0,
        "price_offset": -40.0,
        "rain_factor": 1.05,
        "volatility_scale": 1.0,
    },
    "Gadag": {
        "base_arrivals": 120.0,
        "price_offset": 45.0,
        "rain_factor": 0.72,  # Rain-shadow belt east of Hubballi
        "volatility_scale": 0.9,
    },
    "Haveri": {
        "base_arrivals": 120.0,
        "price_offset": 15.0,
        "rain_factor": 1.0,
        "volatility_scale": 0.95,
    },
}

# Monthly seasonal factors:
# - Jul-Sep: Monsoon lean period (low arrivals, ₹3,200-₹4,800/quintal)
# - Oct-Dec: Kharif harvest glut (high arrivals, ₹900-₹1,400/quintal)
# - Jan-Mar: Late Kharif / Rabi arrival taper (moderate arrivals, ₹1,300-₹2,100)
# - Apr-Jun: Summer storage & pre-monsoon tightening (₹2,000-₹3,100)
MONTHLY_ARRIVAL_MULT = {
    1: 1.05,
    2: 0.98,
    3: 0.92,
    4: 0.85,
    5: 0.78,
    6: 0.72,
    7: 0.58,
    8: 0.52,
    9: 0.62,
    10: 1.52,
    11: 1.75,
    12: 1.65,
}

MONTHLY_MODAL_PRICE = {
    1: 1550.0,
    2: 1720.0,
    3: 1920.0,
    4: 2220.0,
    5: 2550.0,
    6: 2920.0,
    7: 3650.0,
    8: 4350.0,
    9: 3900.0,
    10: 1260.0,
    11: 1080.0,
    12: 1180.0,
}

# Monthly rainfall probabilities & gamma parameters (North Karnataka profile)
MONTHLY_RAIN_PROB = {
    1: 0.03,
    2: 0.03,
    3: 0.06,
    4: 0.16,
    5: 0.28,
    6: 0.58,
    7: 0.78,
    8: 0.74,
    9: 0.62,
    10: 0.36,
    11: 0.12,
    12: 0.04,
}

MONTHLY_RAIN_MEAN_MM = {
    1: 2.5,
    2: 3.0,
    3: 5.0,
    4: 10.0,
    5: 15.0,
    6: 18.0,
    7: 25.0,
    8: 22.0,
    9: 19.0,
    10: 16.0,
    11: 9.0,
    12: 4.0,
}


def smooth_monthly_curve(dates: pd.DatetimeIndex, monthly_map: dict[int, float]) -> np.ndarray:
    """Interpolate monthly anchor values smoothly to daily resolution."""
    anchors = []
    for year in sorted(dates.year.unique()):
        for month in range(1, 13):
            anchors.append((pd.Timestamp(year=year, month=month, day=15), monthly_map[month]))
    # Pad edges for seamless boundary interpolation
    anchors.insert(0, (pd.Timestamp(year=dates.year.min() - 1, month=12, day=15), monthly_map[12]))
    anchors.append((pd.Timestamp(year=dates.year.max() + 1, month=1, day=15), monthly_map[1]))

    anchor_days = np.array([(d - dates[0]).days for d, _ in anchors], dtype=float)
    anchor_vals = np.array([v for _, v in anchors], dtype=float)
    target_days = np.array([(d - dates[0]).days for d in dates], dtype=float)
    return np.interp(target_days, anchor_days, anchor_vals)


def generate_correlated_noise(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Generate AR(1) autocorrelated Gaussian noise."""
    noise = np.zeros(n, dtype=float)
    innovation_std = sigma * np.sqrt(max(1e-8, 1.0 - phi**2))
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + rng.normal(0.0, innovation_std)
    return noise


def generate_rainfall(
    rng: np.random.Generator,
    dates: pd.DatetimeIndex,
    rain_factor: float,
    regional_wet_signal: np.ndarray,
) -> np.ndarray:
    """Simulate daily rainfall in mm with regional correlation and seasonal intensity."""
    n = len(dates)
    rainfall = np.zeros(n, dtype=float)
    for i, dt in enumerate(dates):
        m = dt.month
        prob = np.clip(MONTHLY_RAIN_PROB[m] * (0.7 + 0.6 * regional_wet_signal[i]), 0.01, 0.95)
        if rng.random() < prob:
            mean_mm = MONTHLY_RAIN_MEAN_MM[m] * rain_factor
            # Gamma distribution gives realistic skewed daily rainfall totals
            val = rng.gamma(shape=1.4, scale=mean_mm / 1.4)
            rainfall[i] = round(float(np.clip(val, 0.2, 65.0)), 1)
    return rainfall


def generate_mandi_series(
    rng: np.random.Generator,
    dates: pd.DatetimeIndex,
    mandi: str,
    cfg: dict,
    regional_price_shock: np.ndarray,
    regional_wet_signal: np.ndarray,
) -> pd.DataFrame:
    """Generate daily arrivals, prices, rainfall, and derived features for one mandi."""
    n = len(dates)
    day_of_week = dates.day_of_week.to_numpy()
    is_sunday = day_of_week == 6
    # Slight intra-week pattern: Monday/Saturday slightly busier in APMC yards
    weekday_mult = np.array([1.08, 1.02, 0.98, 0.96, 1.00, 1.06, 0.0])[day_of_week]

    arrival_curve = smooth_monthly_curve(dates, MONTHLY_ARRIVAL_MULT)
    price_curve = smooth_monthly_curve(dates, MONTHLY_MODAL_PRICE)

    rainfall = generate_rainfall(rng, dates, cfg["rain_factor"], regional_wet_signal)

    # Autocorrelated local fluctuations
    arrival_ar = generate_correlated_noise(rng, n, phi=0.55, sigma=0.14)
    price_ar = generate_correlated_noise(rng, n, phi=0.78, sigma=0.06 * cfg["volatility_scale"])

    # Compute raw trading-day arrivals
    raw_arrivals = (
        cfg["base_arrivals"]
        * arrival_curve
        * weekday_mult
        * np.exp(arrival_ar + rng.normal(0.0, 0.07, n))
    )
    # Heavy rain during normal season slightly dampens road transport to mandis
    rain_dampening = np.where(rainfall > 20.0, np.clip(1.0 - (rainfall - 20.0) * 0.004, 0.78, 1.0), 1.0)
    raw_arrivals *= rain_dampening

    # Compute baseline modal price driven by season, regional shock, and local supply imbalance
    supply_ratio = raw_arrivals / np.maximum(1.0, cfg["base_arrivals"] * arrival_curve * np.where(is_sunday, 1.0, weekday_mult))
    supply_price_effect = np.power(np.clip(supply_ratio, 0.5, 1.8), -0.35)

    modal_price = (
        (price_curve + cfg["price_offset"])
        * (1.0 + 0.65 * regional_price_shock + price_ar)
        * supply_price_effect
    )

    # Enforce seasonal price regimes cleanly (before crisis override)
    months = dates.month.to_numpy()
    lean_mask = np.isin(months, [7, 8, 9])
    glut_mask = np.isin(months, [10, 11, 12])
    modal_price = np.where(lean_mask, np.clip(modal_price, 3200.0, 4800.0), modal_price)
    modal_price = np.where(glut_mask, np.clip(modal_price, 900.0, 1400.0), modal_price)

    # --- Pre-crisis tightening & Dec 5-12, 2026 Unseasonal Rain Crisis Scenario ---
    # Late Nov / early Dec 2026 experiences localized supply tightness in northern Karnataka
    # (delayed late-Kharif lifting) pushing prices up toward ₹2,200-₹2,650 before the rain hit.
    pre_crisis_mask = (dates >= pd.Timestamp("2026-11-26")) & (dates <= pd.Timestamp("2026-12-04"))
    crisis_mask = (dates >= pd.Timestamp("2026-12-05")) & (dates <= pd.Timestamp("2026-12-12"))

    if mandi == "Hubballi":
        # Pre-crisis Hubballi trades in the ₹2,150-₹2,420 range with normal ~460-520 t/day arrivals
        pre_idx = np.where(pre_crisis_mask)[0]
        if len(pre_idx) > 0:
            ramp = np.linspace(1550.0, 2380.0, len(pre_idx)) + rng.normal(0.0, 35.0, len(pre_idx))
            modal_price[pre_idx] = ramp
            raw_arrivals[pre_idx] = rng.uniform(440.0, 520.0, len(pre_idx))

        # Crisis: 2026-12-05 to 2026-12-12 -> 45mm+ heavy unseasonal rain, panic-dump 950+ t/day,
        # crashing Modal_Price down to ₹1,150/quintal (Sundays still 0 arrivals)
        c_idx = np.where(crisis_mask)[0]
        rainfall[c_idx] = np.round(rng.uniform(47.5, 76.0, len(c_idx)), 1)
        raw_arrivals[c_idx] = rng.uniform(965.0, 1180.0, len(c_idx))
        # Sharp crash from ₹1,620 on day 1 down to ~₹1,150 across the panic dump
        crash_targets = np.array([1540.0, 1380.0, 1240.0, 1175.0, 1150.0, 1145.0, 1155.0, 1150.0])
        jitter = rng.uniform(-12.0, 12.0, len(c_idx))
        jitter[-1] = 0.0  # Land cleanly around ₹1,150 on 2026-12-12
        modal_price[c_idx] = crash_targets[: len(c_idx)] + jitter

    elif mandi == "Gadag":
        # Gadag (60 km east, rain-shadow) has low local arrivals and high prices (~₹2,650/q)
        pre_idx = np.where(pre_crisis_mask)[0]
        if len(pre_idx) > 0:
            ramp = np.linspace(1700.0, 2580.0, len(pre_idx)) + rng.normal(0.0, 30.0, len(pre_idx))
            modal_price[pre_idx] = ramp
            raw_arrivals[pre_idx] = rng.uniform(68.0, 92.0, len(pre_idx))

        c_idx = np.where(crisis_mask)[0]
        rainfall[c_idx] = np.round(rng.uniform(0.0, 8.5, len(c_idx)), 1)
        raw_arrivals[c_idx] = rng.uniform(62.0, 88.0, len(c_idx))
        gadag_targets = np.array([2610.0, 2630.0, 2655.0, 2665.0, 2645.0, 2650.0, 2660.0, 2650.0])
        jitter = rng.uniform(-15.0, 15.0, len(c_idx))
        jitter[-1] = 0.0  # Land cleanly at ₹2,650 on 2026-12-12
        modal_price[c_idx] = gadag_targets[: len(c_idx)] + jitter

    else:  # Haveri
        pre_idx = np.where(pre_crisis_mask)[0]
        if len(pre_idx) > 0:
            ramp = np.linspace(1550.0, 2240.0, len(pre_idx)) + rng.normal(0.0, 30.0, len(pre_idx))
            modal_price[pre_idx] = ramp
            raw_arrivals[pre_idx] = rng.uniform(85.0, 110.0, len(pre_idx))

        c_idx = np.where(crisis_mask)[0]
        rainfall[c_idx] = np.round(rng.uniform(18.0, 34.0, len(c_idx)), 1)
        raw_arrivals[c_idx] = rng.uniform(115.0, 155.0, len(c_idx))
        haveri_targets = np.array([2180.0, 2120.0, 2040.0, 1980.0, 1950.0, 1930.0, 1940.0, 1920.0])
        modal_price[c_idx] = haveri_targets[: len(c_idx)] + rng.uniform(-20.0, 20.0, len(c_idx))

    # Enforce zero market arrivals on Sundays; carry forward prior trading day's modal price
    arrivals = np.where(is_sunday, 0.0, np.round(raw_arrivals, 1))
    for i in range(n):
        if is_sunday[i] and i > 0:
            modal_price[i] = modal_price[i - 1]

    modal_price = np.round(modal_price, 0).astype(int)

    # Derive realistic Min_Price and Max_Price around Modal_Price
    # Wider spread during wet/panic-dump periods due to moisture-damaged lots
    spread_factor = np.where(rainfall > 35.0, 0.22, 0.14)
    min_ratio = np.clip(1.0 - spread_factor - rng.uniform(0.01, 0.05, n), 0.65, 0.94)
    max_ratio = np.clip(1.0 + spread_factor * 0.95 + rng.uniform(0.01, 0.05, n), 1.06, 1.32)

    min_price = np.round(modal_price * min_ratio, 0).astype(int)
    max_price = np.round(modal_price * max_ratio, 0).astype(int)
    # Guarantee strict ordering Min_Price <= Modal_Price <= Max_Price
    min_price = np.minimum(min_price, modal_price - 20)
    max_price = np.maximum(max_price, modal_price + 20)

    # Carry forward Sunday Min/Max prices from Saturday for clean continuity
    for i in range(n):
        if is_sunday[i] and i > 0:
            min_price[i] = min_price[i - 1]
            max_price[i] = max_price[i - 1]

    df = pd.DataFrame(
        {
            "Date": dates,
            "Mandi": mandi,
            "Arrivals_Tonnes": arrivals,
            "Min_Price": min_price,
            "Max_Price": max_price,
            "Modal_Price": modal_price,
            "Rainfall_mm": rainfall,
        }
    )

    # 7D_Price_Volatility: Rolling 7-day Coefficient of Variation (%) of Modal_Price
    roll_mean = df["Modal_Price"].rolling(window=7, min_periods=1).mean()
    roll_std = df["Modal_Price"].rolling(window=7, min_periods=1).std(ddof=0).fillna(0.0)
    df["7D_Price_Volatility"] = np.round((roll_std / roll_mean) * 100.0, 2)

    # Arrival_Surge_Pct: % change vs trailing 30-day active (non-Sunday) average arrivals
    active_arrivals = df["Arrivals_Tonnes"].where(df["Arrivals_Tonnes"] > 0.0)
    trailing_30d_baseline = (
        active_arrivals.rolling(window=30, min_periods=1)
        .mean()
        .shift(1)
        .bfill()
    )
    surge_pct = np.where(
        df["Arrivals_Tonnes"] == 0.0,
        0.0,
        ((df["Arrivals_Tonnes"] - trailing_30d_baseline) / trailing_30d_baseline) * 100.0,
    )
    df["Arrival_Surge_Pct"] = np.round(surge_pct, 2)

    return df


def build_dataset() -> pd.DataFrame:
    """Build and combine the 2-year dataset for all three Karnataka mandis."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    n = len(dates)

    # Shared macro regional shocks across neighboring Karnataka districts
    regional_price_shock = generate_correlated_noise(rng, n, phi=0.88, sigma=0.07)
    regional_wet_signal = np.clip(0.5 + generate_correlated_noise(rng, n, phi=0.75, sigma=0.28), 0.0, 1.0)

    frames = [
        generate_mandi_series(rng, dates, mandi, cfg, regional_price_shock, regional_wet_signal)
        for mandi, cfg in MANDI_CONFIG.items()
    ]

    full_df = pd.concat(frames, ignore_index=True)
    full_df["Date"] = full_df["Date"].dt.strftime("%Y-%m-%d")
    full_df = full_df.sort_values(["Date", "Mandi"]).reset_index(drop=True)
    return full_df[
        [
            "Date",
            "Mandi",
            "Arrivals_Tonnes",
            "Min_Price",
            "Max_Price",
            "Modal_Price",
            "Rainfall_mm",
            "7D_Price_Volatility",
            "Arrival_Surge_Pct",
        ]
    ]


def main() -> None:
    df = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(df):,} rows to {OUTPUT_PATH.as_posix()}\n")

    # Verify average trading-day scale per mandi
    trading = df[df["Arrivals_Tonnes"] > 0]
    scale_summary = trading.groupby("Mandi")["Arrivals_Tonnes"].agg(["mean", "max"]).round(1)
    print("Average Trading-Day Arrivals (Tonnes/day):")
    print(scale_summary.to_string())
    print()

    # Print last 10 days for Hubballi and Gadag to verify the arbitrage opportunity
    last_10_dates = sorted(df["Date"].unique())[-10:]
    subset = df[df["Date"].isin(last_10_dates) & df["Mandi"].isin(["Hubballi", "Gadag"])].copy()
    subset = subset.sort_values(["Date", "Mandi"])

    print("Last 10 Days Verification (Hubballi vs Gadag Arbitrage Opportunity):")
    print(subset.to_string(index=False))

    # Show daily arbitrage spread on the last 10 days
    pivot_modal = subset.pivot(index="Date", columns="Mandi", values="Modal_Price")
    pivot_modal["Spread_Gadag_minus_Hubballi"] = pivot_modal["Gadag"] - pivot_modal["Hubballi"]
    print("\nDaily Modal Price Spread (₹/Quintal):")
    print(pivot_modal.to_string())


if __name__ == "__main__":
    main()
