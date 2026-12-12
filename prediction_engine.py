"""Real crop price & volatility prediction engine backed by karnataka_31districts_clean.csv."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import DATA_CSV_PATH


def load_market_data() -> pd.DataFrame:
    """Load actual historical APMC market records."""
    df = pd.read_csv(DATA_CSV_PATH)
    df["Date_dt"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Category", "Commodity", "District", "Date_dt"]).reset_index(drop=True)


def _predict_series(grp: pd.DataFrame, volatility_threshold_pct: float = 8.0) -> dict[str, Any]:
    """Fit a Ridge regression model on historical trading days to predict next-day price & trend."""
    g = grp.sort_values("Date_dt").copy()
    g["Trend_14d"] = g["Modal_Price"].rolling(14, min_periods=3).mean().bfill()
    g["Price_Gap"] = g["Modal_Price"] - g["Trend_14d"]
    g["Vol_7d_Pct"] = (
        g["Modal_Price"].rolling(7, min_periods=2).std().fillna(0.0) / g["Modal_Price"].clip(lower=1.0)
    ) * 100.0

    active = g[g["Arrivals_Tonnes"] > 0].copy()
    active["Next_Price"] = active["Modal_Price"].shift(-1)
    active["Delta_P"] = active["Next_Price"] - active["Modal_Price"]
    fit_df = active.dropna(subset=["Delta_P", "Price_Gap", "Arrival_Surge_Pct", "Rainfall_mm"])

    latest_row = g.iloc[-1]
    current_price = float(latest_row["Modal_Price"])
    latest_date = pd.Timestamp(latest_row["Date_dt"])
    prediction_date = (latest_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    if len(fit_df) >= 5:
        X = fit_df[["Price_Gap", "Arrival_Surge_Pct", "Rainfall_mm"]].to_numpy(dtype=float)
        y = fit_df["Delta_P"].to_numpy(dtype=float)
        model = Ridge(alpha=1.0)
        model.fit(X, y)
        x_latest = np.array(
            [[
                float(latest_row["Price_Gap"]),
                float(latest_row["Arrival_Surge_Pct"]),
                float(latest_row["Rainfall_mm"]),
            ]]
        )
        predicted_delta = float(model.predict(x_latest)[0])
        # Constrain single-day step to realistic APMC circuit bounds (+/- 15%)
        predicted_delta = float(np.clip(predicted_delta, -0.15 * current_price, 0.15 * current_price))
    else:
        predicted_delta = 0.0

    predicted_price = round(max(400.0, current_price + predicted_delta), 0)
    pct_change = ((predicted_price - current_price) / max(1.0, current_price)) * 100.0
    vol_7d_pct = round(float(latest_row["Vol_7d_Pct"]), 2)

    if pct_change >= 1.5:
        trend = "Increase"
    elif pct_change <= -1.5:
        trend = "Decrease"
    else:
        trend = "Stable"

    is_volatile = (abs(pct_change) >= volatility_threshold_pct) or (vol_7d_pct >= volatility_threshold_pct)

    return {
        "crop": str(latest_row["Commodity"]),
        "category": str(latest_row["Category"]),
        "district": str(latest_row["District"]),
        "market": f"{latest_row['District']} APMC",
        "current_price": int(round(current_price)),
        "predicted_price": int(predicted_price),
        "pct_change": round(pct_change, 2),
        "trend": trend,
        "vol_7d_pct": vol_7d_pct,
        "is_volatile": bool(is_volatile),
        "arrival_surge_pct": float(latest_row["Arrival_Surge_Pct"]),
        "rainfall_mm": float(latest_row["Rainfall_mm"]),
        "role": str(latest_row["Role"]),
        "prediction_date": prediction_date,
        "based_on_date": latest_date.strftime("%Y-%m-%d"),
    }


def get_prediction_for_farmer(
    crop: str,
    district: str,
    volatility_threshold_pct: float = 8.0,
) -> dict[str, Any] | None:
    """Compute actual next-day prediction for a specific crop and district."""
    df = load_market_data()
    sub = df[(df["Commodity"] == crop) & (df["District"] == district)]
    if sub.empty:
        return None
    return _predict_series(sub, volatility_threshold_pct=volatility_threshold_pct)


def get_all_latest_predictions(
    volatility_threshold_pct: float = 8.0,
    crop: str | None = None,
) -> list[dict[str, Any]]:
    """Compute predictions for all (or filtered) crop-district pairs from real data."""
    df = load_market_data()
    if crop:
        df = df[df["Commodity"] == crop]
    results = []
    for (_, _), grp in df.groupby(["Commodity", "District"]):
        results.append(_predict_series(grp, volatility_threshold_pct=volatility_threshold_pct))
    return results
