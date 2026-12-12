import os
import numpy as np
import pandas as pd

os.makedirs("processed_data", exist_ok=True)
np.random.seed(42)

dates = pd.date_range(start="2026-01-01", end="2026-12-12", freq="D")

# Seasonal curves across Jan-Dec 2026:
# - Jul-Sep: Monsoon supply dips (low arrivals, elevated lean-month prices)
# - Oct-Dec: Kharif harvest gluts (high arrivals, softer baseline prices)
SEASONAL_PRICE_MULT = {
    1: 0.90, 2: 0.93, 3: 0.97,
    4: 1.03, 5: 1.09, 6: 1.15,
    7: 1.26, 8: 1.36, 9: 1.29,
    10: 0.86, 11: 0.84, 12: 0.92,
}
SEASONAL_ARR_MULT = {
    1: 1.08, 2: 1.02, 3: 0.98,
    4: 0.88, 5: 0.82, 6: 0.76,
    7: 0.62, 8: 0.56, 9: 0.66,
    10: 1.32, 11: 1.38, 12: 1.28,
}
MONSOON_RAIN_PROB = {
    1: 0.03, 2: 0.03, 3: 0.06,
    4: 0.16, 5: 0.28, 6: 0.55,
    7: 0.76, 8: 0.72, 9: 0.60,
    10: 0.32, 11: 0.10, 12: 0.04,
}

# All 31 Districts of Karnataka
DISTRICTS = {
    "Bagalkot": {"lat": 16.1691, "lon": 75.6615, "zone": "North", "base_arr": 210},
    "Ballari": {"lat": 15.1394, "lon": 76.9214, "zone": "North", "base_arr": 260},
    "Belagavi": {"lat": 15.8497, "lon": 74.4977, "zone": "North", "base_arr": 420},
    "Bengaluru Rural": {"lat": 13.2846, "lon": 77.6078, "zone": "South", "base_arr": 290},
    "Bengaluru Urban": {"lat": 12.9716, "lon": 77.5946, "zone": "South", "base_arr": 650},
    "Bidar": {"lat": 17.9104, "lon": 77.5199, "zone": "North", "base_arr": 180},
    "Chamarajanagar": {"lat": 11.9261, "lon": 76.9437, "zone": "South", "base_arr": 140},
    "Chikkaballapur": {"lat": 13.4355, "lon": 77.7315, "zone": "South", "base_arr": 240},
    "Chikkamagaluru": {"lat": 13.3161, "lon": 75.7720, "zone": "Central", "base_arr": 160},
    "Chitradurga": {"lat": 14.2251, "lon": 76.3980, "zone": "Central", "base_arr": 310},
    "Dakshina Kannada": {"lat": 12.8438, "lon": 75.2479, "zone": "Coastal", "base_arr": 220},
    "Davanagere": {"lat": 14.4644, "lon": 75.9218, "zone": "Central", "base_arr": 340},
    "Dharwad (Hubballi)": {"lat": 15.3647, "lon": 75.1240, "zone": "North", "base_arr": 520},
    "Gadag": {"lat": 15.4315, "lon": 75.6355, "zone": "North", "base_arr": 190},
    "Hassan": {"lat": 13.0033, "lon": 76.1004, "zone": "South", "base_arr": 280},
    "Haveri": {"lat": 14.7951, "lon": 75.3991, "zone": "North", "base_arr": 175},
    "Kalaburagi": {"lat": 17.3297, "lon": 76.8343, "zone": "North", "base_arr": 380},
    "Kodagu": {"lat": 12.4244, "lon": 75.7382, "zone": "South", "base_arr": 110},
    "Kolar": {"lat": 13.1362, "lon": 78.1291, "zone": "South", "base_arr": 490},
    "Koppal": {"lat": 15.3547, "lon": 76.1548, "zone": "North", "base_arr": 185},
    "Mandya": {"lat": 12.5218, "lon": 76.8951, "zone": "South", "base_arr": 230},
    "Mysuru": {"lat": 12.2958, "lon": 76.6394, "zone": "South", "base_arr": 410},
    "Raichur": {"lat": 16.2120, "lon": 77.3439, "zone": "North", "base_arr": 250},
    "Ramanagara": {"lat": 12.7159, "lon": 77.2814, "zone": "South", "base_arr": 170},
    "Shivamogga": {"lat": 13.9299, "lon": 75.5681, "zone": "Central", "base_arr": 260},
    "Tumakuru": {"lat": 13.3379, "lon": 77.1173, "zone": "South", "base_arr": 300},
    "Udupi": {"lat": 13.3409, "lon": 74.7421, "zone": "Coastal", "base_arr": 150},
    "Uttara Kannada": {"lat": 14.7937, "lon": 74.6869, "zone": "Coastal", "base_arr": 145},
    "Vijayapura": {"lat": 16.8302, "lon": 75.7100, "zone": "North", "base_arr": 330},
    "Vijayanagara": {"lat": 15.2689, "lon": 76.3909, "zone": "North", "base_arr": 195},
    "Yadgir": {"lat": 16.7700, "lon": 77.1376, "zone": "North", "base_arr": 165},
}

# 45 Total Commodities (15 Vegetables, 15 Pulses, 15 Oilseeds)
CROPS = {
    "Vegetables": {
        "Onion": {"base": 3300, "shelf": "5–7 Days (High Spoilage Risk)", "surplus": ["Gadag", "Chitradurga", "Vijayapura"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Dakshina Kannada"]},
        "Tomato": {"base": 1850, "shelf": "48–72 Hours (Ultra-Perishable)", "surplus": ["Kolar", "Chikkaballapur", "Gadag"], "deficit": ["Dharwad (Hubballi)", "Udupi", "Kalaburagi"]},
        "Potato": {"base": 1400, "shelf": "15–30 Days (Cold Storage Viable)", "surplus": ["Hassan", "Haveri", "Belagavi"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Mysuru"]},
        "Green Chilli": {"base": 3800, "shelf": "3–4 Days (Perishable)", "surplus": ["Haveri", "Gadag", "Ballari"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Mysuru"]},
        "Brinjal (Eggplant)": {"base": 2200, "shelf": "4–5 Days (Perishable)", "surplus": ["Belagavi", "Mandya", "Koppal"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
        "Okra (Bhindi)": {"base": 2900, "shelf": "2–3 Days (Ultra-Perishable)", "surplus": ["Kolar", "Tumakuru", "Haveri"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Kalaburagi"]},
        "Cabbage": {"base": 1350, "shelf": "7–10 Days (Moderate)", "surplus": ["Belagavi", "Chikkaballapur", "Hassan"], "deficit": ["Raichur", "Ballari", "Dakshina Kannada"]},
        "Cauliflower": {"base": 2400, "shelf": "5–7 Days (Perishable)", "surplus": ["Belagavi", "Bengaluru Rural", "Hassan"], "deficit": ["Kalaburagi", "Udupi", "Dharwad (Hubballi)"]},
        "Carrot": {"base": 3100, "shelf": "10–14 Days (Cold Storage Viable)", "surplus": ["Chikkaballapur", "Kolar", "Belagavi"], "deficit": ["Dharwad (Hubballi)", "Kalaburagi", "Dakshina Kannada"]},
        "Beans (French)": {"base": 3600, "shelf": "3–4 Days (Perishable)", "surplus": ["Hassan", "Chikkamagaluru", "Kolar"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Ballari"]},
        "Capsicum (Bell Pepper)": {"base": 4200, "shelf": "5–7 Days (High Value)", "surplus": ["Kolar", "Chikkaballapur", "Belagavi"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Mysuru"]},
        "Cucumber": {"base": 1600, "shelf": "3–5 Days (Perishable)", "surplus": ["Mandya", "Tumakuru", "Haveri"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
        "Drumstick (Moringa)": {"base": 4500, "shelf": "4–6 Days (High Demand)", "surplus": ["Chitradurga", "Bagalkot", "Koppal"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Dharwad (Hubballi)"]},
        "Beetroot": {"base": 2100, "shelf": "12–15 Days (Moderate)", "surplus": ["Belagavi", "Kolar", "Hassan"], "deficit": ["Kalaburagi", "Raichur", "Dharwad (Hubballi)"]},
        "Bitter Gourd (Karela)": {"base": 3200, "shelf": "4–5 Days (Perishable)", "surplus": ["Haveri", "Belagavi", "Mandya"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
    },
    "Pulses": {
        "Tur / Arhar (Red Gram)": {"base": 7600, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Kalaburagi", "Yadgir", "Bidar"], "deficit": ["Gadag", "Bengaluru Urban", "Dakshina Kannada"]},
        "Green Gram (Moong)": {"base": 7450, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Gadag", "Haveri", "Bagalkot"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Mysuru"]},
        "Bengal Gram (Chana)": {"base": 6500, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Vijayapura", "Gadag", "Raichur"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Shivamogga"]},
        "Black Gram (Urad)": {"base": 8100, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Bidar", "Kalaburagi", "Belagavi"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Mysuru"]},
        "Horse Gram (Kulthi)": {"base": 5200, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Chitradurga", "Tumakuru", "Chamarajanagar"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Udupi"]},
        "Cowpea (Alasande / Lobia)": {"base": 6800, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Mysuru", "Mandya", "Haveri"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Dakshina Kannada"]},
        "Field Bean (Avarekai)": {"base": 7200, "shelf": "150+ Days (Dry Storable)", "surplus": ["Bengaluru Rural", "Ramanagara", "Kolar"], "deficit": ["Bengaluru Urban", "Mysuru", "Dharwad (Hubballi)"]},
        "Lentil (Masoor Dal)": {"base": 6900, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Bidar", "Kalaburagi", "Vijayapura"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
        "Moth Bean (Matki)": {"base": 6400, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Bagalkot", "Vijayapura", "Koppal"], "deficit": ["Dharwad (Hubballi)", "Bengaluru Urban", "Belagavi"]},
        "Peas (Dry Vatana)": {"base": 5800, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Belagavi", "Dharwad (Hubballi)", "Hassan"], "deficit": ["Bengaluru Urban", "Kalaburagi", "Dakshina Kannada"]},
        "Kabuli Chana (White Chickpea)": {"base": 9200, "shelf": "180+ Days (High Value Storable)", "surplus": ["Vijayapura", "Kalaburagi", "Gadag"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Mysuru"]},
        "Rajma (Red Kidney Bean)": {"base": 8900, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Belagavi", "Chikkamagaluru", "Hassan"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Dakshina Kannada"]},
        "Split Tur Dal (Processed)": {"base": 11200, "shelf": "180+ Days (Milled Pulse)", "surplus": ["Kalaburagi", "Yadgir", "Raichur"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Mysuru"]},
        "Split Moong Dal (Processed)": {"base": 9800, "shelf": "180+ Days (Milled Pulse)", "surplus": ["Gadag", "Bagalkot", "Bidar"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
        "Split Urad Dal (Processed)": {"base": 10600, "shelf": "180+ Days (Milled Pulse)", "surplus": ["Bidar", "Kalaburagi", "Belagavi"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Mysuru"]},
    },
    "Oilseeds": {
        "Groundnut (Gejje)": {"base": 6900, "shelf": "120+ Days (Dry Storage Viable)", "surplus": ["Gadag", "Ballari", "Chitradurga"], "deficit": ["Dharwad (Hubballi)", "Davanagere", "Bengaluru Urban"]},
        "Sunflower Seed": {"base": 6950, "shelf": "120+ Days (Dry Storage Viable)", "surplus": ["Raichur", "Koppal", "Bagalkot"], "deficit": ["Gadag", "Davanagere", "Dharwad (Hubballi)"]},
        "Soyabean": {"base": 7100, "shelf": "150+ Days (MSP-Anchored)", "surplus": ["Bidar", "Belagavi", "Haveri"], "deficit": ["Dharwad (Hubballi)", "Davanagere", "Bengaluru Urban"]},
        "Sesame (Til / Ellu)": {"base": 12400, "shelf": "180+ Days (High Value Oilseed)", "surplus": ["Kalaburagi", "Mandya", "Mysuru"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Dakshina Kannada"]},
        "Castor Seed": {"base": 6100, "shelf": "180+ Days (Industrial Oilseed)", "surplus": ["Raichur", "Koppal", "Chitradurga"], "deficit": ["Davanagere", "Dharwad (Hubballi)", "Bengaluru Urban"]},
        "Safflower (Kusube)": {"base": 5850, "shelf": "180+ Days (Dry Storage Viable)", "surplus": ["Vijayapura", "Kalaburagi", "Gadag"], "deficit": ["Dharwad (Hubballi)", "Davanagere", "Bengaluru Urban"]},
        "Niger Seed (Gurellu)": {"base": 7650, "shelf": "150+ Days (Dry Storage Viable)", "surplus": ["Bidar", "Haveri", "Chikkamagaluru"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Mysuru"]},
        "Mustard (Sasive)": {"base": 5950, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Belagavi", "Bagalkot", "Gadag"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Udupi"]},
        "Linseed (Agase / Flax)": {"base": 6450, "shelf": "180+ Days (Dry Storage Viable)", "surplus": ["Vijayapura", "Bidar", "Yadgir"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Mysuru"]},
        "Copra (Dry Coconut)": {"base": 11800, "shelf": "180+ Days (MSP-Anchored)", "surplus": ["Tumakuru", "Hassan", "Chitradurga"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Kalaburagi"]},
        "Ball Copra (Tiptur)": {"base": 13200, "shelf": "180+ Days (High Value Storable)", "surplus": ["Tumakuru", "Hassan", "Mandya"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Dharwad (Hubballi)"]},
        "Cottonseed (Kapas Seed)": {"base": 3650, "shelf": "120+ Days (Oil Mill Demand)", "surplus": ["Raichur", "Ballari", "Haveri"], "deficit": ["Davanagere", "Gadag", "Dharwad (Hubballi)"]},
        "Groundnut Kernel (Shelled)": {"base": 9400, "shelf": "120+ Days (Export / Oil Grade)", "surplus": ["Chitradurga", "Ballari", "Gadag"], "deficit": ["Bengaluru Urban", "Dharwad (Hubballi)", "Dakshina Kannada"]},
        "White Sesame (Bili Ellu)": {"base": 13500, "shelf": "180+ Days (Export Grade Oilseed)", "surplus": ["Mandya", "Mysuru", "Kalaburagi"], "deficit": ["Bengaluru Urban", "Dakshina Kannada", "Udupi"]},
        "Rapeseed / Toria": {"base": 5700, "shelf": "180+ Days (Warehouse Storable)", "surplus": ["Bagalkot", "Vijayanagara", "Koppal"], "deficit": ["Davanagere", "Dharwad (Hubballi)", "Bengaluru Urban"]},
    },
}

# Validate all 45 crops and district names
assert sum(len(v) for v in CROPS.values()) == 45
for cat, crop_dict in CROPS.items():
    assert len(crop_dict) == 15, f"Expected 15 crops in {cat}"
    for crop, cfg in crop_dict.items():
        for d in cfg["surplus"] + cfg["deficit"]:
            assert d in DISTRICTS, f"Unknown district {d} in {crop}"

records = []

for category, crop_dict in CROPS.items():
    for crop, cfg in crop_dict.items():
        for dist, d_cfg in DISTRICTS.items():
            is_surplus = dist in cfg["surplus"]
            is_deficit = dist in cfg["deficit"]

            if dist == "Dharwad (Hubballi)" and crop == "Onion":
                target_price = 4500
            elif dist == "Gadag" and crop == "Onion":
                target_price = 2500
            elif is_surplus:
                target_price = round(cfg["base"] * np.random.uniform(0.76, 0.84))
            elif is_deficit:
                target_price = round(cfg["base"] * np.random.uniform(1.18, 1.30))
            else:
                target_price = round(cfg["base"] * np.random.uniform(0.95, 1.05))

            for d in dates:
                m = d.month
                is_sunday = d.weekday() == 6
                days_from_end = (pd.Timestamp("2026-12-12") - d).days

                if days_from_end <= 14:
                    progress = (14 - days_from_end) / 14.0
                    if is_surplus:
                        price = target_price * (1.22 - 0.22 * progress) + np.random.normal(0, target_price * 0.015)
                        arr_mult = 1.0 + 0.75 * progress
                        rain = round(35.0 * progress, 1) if category == "Vegetables" else 0.0
                    elif is_deficit:
                        price = target_price * (0.86 + 0.14 * progress) + np.random.normal(0, target_price * 0.015)
                        arr_mult = max(0.4, 1.0 - 0.40 * progress)
                        rain = 0.0
                    else:
                        price = target_price + np.random.normal(0, target_price * 0.02)
                        arr_mult = 1.0
                        rain = 0.0
                else:
                    # Realistic Jan-Dec 2026 seasonal baseline (monsoon Jul-Sep spikes, Oct-Dec gluts)
                    s_price = SEASONAL_PRICE_MULT[m]
                    s_arr = SEASONAL_ARR_MULT[m]
                    price = target_price * s_price * np.random.uniform(0.95, 1.05)
                    arr_mult = s_arr * np.random.uniform(0.88, 1.12)
                    if np.random.random() < MONSOON_RAIN_PROB[m]:
                        rain = round(float(np.random.uniform(2.0, 32.0 if m in (7, 8, 9) else 14.0)), 1)
                    else:
                        rain = 0.0

                arrivals = 0.0 if is_sunday else round(d_cfg["base_arr"] * arr_mult * np.random.uniform(0.9, 1.1), 1)
                modal_price = max(400, round(price))

                records.append(
                    {
                        "Date": d.strftime("%Y-%m-%d"),
                        "Category": category,
                        "Commodity": crop,
                        "District": dist,
                        "Zone": d_cfg["zone"],
                        "Lat": d_cfg["lat"],
                        "Lon": d_cfg["lon"],
                        "Arrivals_Tonnes": arrivals,
                        "Modal_Price": modal_price,
                        "Rainfall_mm": rain,
                        "Shelf_Life": cfg["shelf"],
                        "Role": "SURPLUS" if is_surplus else ("DEFICIT" if is_deficit else "BALANCED"),
                    }
                )

df = pd.DataFrame(records).sort_values(["Category", "Commodity", "District", "Date"]).reset_index(drop=True)
df["14D_Avg_Arr"] = df.groupby(["Commodity", "District"])["Arrivals_Tonnes"].transform(
    lambda x: x.replace(0, np.nan).rolling(14, min_periods=1).mean().ffill().fillna(100)
)
df["Arrival_Surge_Pct"] = (((df["Arrivals_Tonnes"] - df["14D_Avg_Arr"]) / df["14D_Avg_Arr"]) * 100).round(1)
df.loc[df["Arrivals_Tonnes"] == 0, "Arrival_Surge_Pct"] = 0.0
df = df.drop(columns=["14D_Avg_Arr"])

df.to_csv("processed_data/karnataka_31districts_clean.csv", index=False)
print(
    f"Generated processed_data/karnataka_31districts_clean.csv with {len(df):,} rows "
    f"({df['Commodity'].nunique()} commodities × {df['District'].nunique()} districts × {df['Date'].nunique()} days)!"
)
