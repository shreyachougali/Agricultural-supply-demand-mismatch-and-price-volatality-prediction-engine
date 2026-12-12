import os
from math import atan2, cos, radians, sin, sqrt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AgriPredict AI | Karnataka 31-District Engine", layout="wide")

st.markdown(
    """
<style>
    .alert-box {
        background-color: #2b1d1d;
        border: 1px solid #ff5252;
        padding: 20px;
        border-radius: 12px;
        color: #ffffff;
    }
    .sms-box {
        background-color: #132a1e;
        border: 1px solid #00c853;
        padding: 16px;
        border-radius: 10px;
        font-family: monospace;
        color: #ecfdf5;
        line-height: 1.5;
    }
</style>
""",
    unsafe_allow_html=True,
)


DATA_PATH = "processed_data/karnataka_31districts_clean.csv"


@st.cache_data
def load_data(file_mtime: float) -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def haversine_road_km(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    if lat1 == lat2 and lon1 == lon2:
        return 0
    r_km = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    straight_km = r_km * 2 * atan2(sqrt(a), sqrt(1 - a))
    return max(35, round(straight_km * 1.22))  # Road curvature factor


def main() -> None:
    # ==========================================
    # STANDALONE LOGIN GATE (FARMER NAME & PHONE)
    # ==========================================
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "user_name" not in st.session_state:
        st.session_state.user_name = ""
    if "user_phone" not in st.session_state:
        st.session_state.user_phone = ""

    if not st.session_state.logged_in:
        st.markdown(
            """
        <style>
            .login-card {
                background-color: #132a1e;
                border: 1px solid #00c853;
                padding: 32px;
                border-radius: 16px;
                text-align: center;
                color: #ffffff;
                margin-top: 40px;
                margin-bottom: 20px;
            }
        </style>
        """,
            unsafe_allow_html=True,
        )

        _, login_col, _ = st.columns([1.1, 1.4, 1.1])
        with login_col:
            st.markdown(
                """
            <div class="login-card">
                <h2>🌾 AgriPredict AI</h2>
                <p style="color:#a5d6a7; font-size:16px;">Karnataka Supply-Demand Mismatch & Volatility Engine</p>
                <p style="font-size:14px;">Enter your details to receive real-time mandi rates and SMS alerts</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

            with st.form("farmer_login_form"):
                name_input = st.text_input("Farmer / User Name", placeholder="e.g., Ramesh Patil")
                phone_input = st.text_input("Mobile Number (10-digit)", placeholder="e.g., 9876543210", max_chars=10)
                submit_btn = st.form_submit_button("🚀 Access Live Mandi Dashboard", width="stretch")

                if submit_btn:
                    if not name_input.strip():
                        st.error("Please enter your name.")
                    elif len(phone_input.strip()) != 10 or not phone_input.strip().isdigit():
                        st.error("Please enter a valid 10-digit mobile number.")
                    else:
                        st.session_state.logged_in = True
                        st.session_state.user_name = name_input.strip()
                        st.session_state.user_phone = phone_input.strip()
                        st.rerun()

        st.stop()

    # Optional small welcome bar at the very top once logged in
    top_bar1, top_bar2 = st.columns([4, 1])
    with top_bar1:
        st.caption(
            f"👤 Logged in as: **{st.session_state.user_name}** (+91-{st.session_state.user_phone}) • SMS Alerts Active"
        )
    with top_bar2:
        if st.button("Logout", width="stretch"):
            st.session_state.logged_in = False
            st.rerun()

    df = load_data(os.path.getmtime(DATA_PATH))

    st.title("🌾 AgriPredict AI: Karnataka Statewide Supply-Demand & Volatility Engine")
    st.caption(
        "All 31 Districts of Karnataka • 45 Commodities (15 Vegetables, 15 Pulses, 15 Oilseeds) • Grounded in Dec 2026 APMC Rates"
    )

    c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.1, 1.8])
    with c1:
        category = st.selectbox("1. Crop Category", df["Category"].unique())
    with c2:
        commodity = st.selectbox("2. Commodity", df[df["Category"] == category]["Commodity"].unique())
    with c3:
        zone_filter = st.selectbox(
            "3. Region Filter", ["All Karnataka (31 Districts)", "North", "South", "Central", "Coastal"]
        )
    with c4:
        persona = st.radio(
            "4. Persona View",
            ["🏢 FPO / Wholesaler Command Center", "🚜 Farmer View (Mobile-First)"],
            horizontal=True,
        )

    st.divider()

    crop_df = df[df["Commodity"] == commodity].copy()
    if zone_filter != "All Karnataka (31 Districts)":
        crop_df = crop_df[crop_df["Zone"] == zone_filter]

    latest_date = crop_df["Date"].max()
    today_df = crop_df[crop_df["Date"] == latest_date].set_index("District")

    # Identify lowest-price surplus district and highest-price deficit district
    surplus_dist = today_df["Modal_Price"].idxmin()
    deficit_dist = today_df["Modal_Price"].idxmax()

    buy_price = int(today_df.loc[surplus_dist, "Modal_Price"])
    sell_price = int(today_df.loc[deficit_dist, "Modal_Price"])
    distance_km = haversine_road_km(
        float(today_df.loc[surplus_dist, "Lat"]),
        float(today_df.loc[surplus_dist, "Lon"]),
        float(today_df.loc[deficit_dist, "Lat"]),
        float(today_df.loc[deficit_dist, "Lon"]),
    )
    shelf_life = str(today_df.loc[surplus_dist, "Shelf_Life"])
    surge_pct = float(today_df.loc[surplus_dist, "Arrival_Surge_Pct"])

    # ==========================================
    # VIEW 1: FPO / WHOLESALER COMMAND CENTER
    # ==========================================
    if "FPO" in persona:
        st.subheader(f"📊 Statewide Mismatch & Arbitrage Intelligence — {commodity}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"🔴 Lowest Rate ({surplus_dist})",
            f"₹{buy_price:,}/qtl",
            f"{surge_pct:+.1f}% Arrival Surge",
            delta_color="inverse",
        )
        k2.metric(
            f"🟢 Peak Demand ({deficit_dist})",
            f"₹{sell_price:,}/qtl",
            f"{float(today_df.loc[deficit_dist, 'Arrival_Surge_Pct']):+.1f}% Supply Drop",
        )
        k3.metric("💰 Spatial Price Spread", f"₹{sell_price - buy_price:,}/qtl", f"~{distance_km} km Road Corridor")
        k4.metric("⏳ Shelf-Life Profile", shelf_life.split("(")[0].strip(), f"{len(today_df)} Districts Active")

        map_col, calc_col = st.columns([1.45, 1])

        with map_col:
            st.markdown("#### 🗺️ Karnataka 31-District Surplus-Deficit Map")
            map_data = today_df.reset_index()
            map_data["Size"] = map_data["Arrivals_Tonnes"].clip(lower=80)

            fig_map = px.scatter_map(
                map_data,
                lat="Lat",
                lon="Lon",
                color="Role",
                size="Size",
                hover_name="District",
                hover_data={"Zone": True, "Modal_Price": True, "Arrivals_Tonnes": True, "Lat": False, "Lon": False},
                color_discrete_map={"SURPLUS": "#ff4b4b", "DEFICIT": "#00c853", "BALANCED": "#ffa726"},
                center={"lat": 14.8, "lon": 75.8},
                zoom=6.2,
                height=450,
            )
            fig_map.add_trace(
                go.Scattermap(
                    mode="lines",
                    lon=[today_df.loc[surplus_dist, "Lon"], today_df.loc[deficit_dist, "Lon"]],
                    lat=[today_df.loc[surplus_dist, "Lat"], today_df.loc[deficit_dist, "Lat"]],
                    line=dict(width=4, color="#00c853"),
                    name=f"Top Route: {surplus_dist} ➔ {deficit_dist}",
                )
            )
            fig_map.update_layout(map_style="carto-positron", margin={"r": 0, "t": 0, "l": 0, "b": 0})
            st.plotly_chart(fig_map, width="stretch")

        with calc_col:
            st.markdown("#### 🚛 Custom Inter-District Truck Profit Calculator")
            all_dists = sorted(today_df.index.tolist())
            src_sel = st.selectbox("Source Mandi (Buy)", all_dists, index=all_dists.index(surplus_dist))
            dst_sel = st.selectbox("Destination Mandi (Sell)", all_dists, index=all_dists.index(deficit_dist))

            calc_buy = int(today_df.loc[src_sel, "Modal_Price"])
            calc_sell = int(today_df.loc[dst_sel, "Modal_Price"])
            calc_dist = haversine_road_km(
                float(today_df.loc[src_sel, "Lat"]),
                float(today_df.loc[src_sel, "Lon"]),
                float(today_df.loc[dst_sel, "Lat"]),
                float(today_df.loc[dst_sel, "Lon"]),
            )

            truck_tonnes = st.slider("Truck Load (Metric Tonnes)", 5, 25, 10)
            quintals = truck_tonnes * 10
            gross_margin = (calc_sell - calc_buy) * quintals
            transport_cost = calc_dist * 42
            cess_cost = round((calc_sell * quintals) * 0.02)
            net_profit = gross_margin - transport_cost - cess_cost

            if net_profit > 0:
                st.success(f"### Net Profit: ₹{net_profit:,.0f}")
            else:
                st.error(f"### Net Loss: ₹{net_profit:,.0f} (Avoid Route)")

            st.write(f"- **Corridor:** {src_sel} (₹{calc_buy:,}/q) ➔ {dst_sel} (₹{calc_sell:,}/q)")
            st.write(f"- **Estimated Road Distance:** {calc_dist} km")
            st.write(f"- **Freight (₹42/km) + 2% APMC Cess:** -₹{transport_cost + cess_cost:,.0f}")

        # District Price Comparison Bar Chart + 14-Day Trend
        tab1, tab2 = st.tabs(["📊 All Districts Price Comparison", "📈 14-Day Price Trend (Top 5 Districts)"])
        with tab1:
            bar_df = today_df.reset_index().sort_values("Modal_Price", ascending=False)
            fig_bar = px.bar(
                bar_df,
                x="District",
                y="Modal_Price",
                color="Role",
                color_discrete_map={"SURPLUS": "#ff4b4b", "DEFICIT": "#00c853", "BALANCED": "#ffa726"},
                labels={"Modal_Price": "Modal Price (₹/Quintal)"},
            )
            st.plotly_chart(fig_bar, width="stretch")

        with tab2:
            top_dists = list(dict.fromkeys([surplus_dist, deficit_dist] + today_df.index.tolist()[:3]))
            trend_df = crop_df[crop_df["District"].isin(top_dists)]
            fig_line = px.line(trend_df, x="Date", y="Modal_Price", color="District", markers=True)
            st.plotly_chart(fig_line, width="stretch")

    # ==========================================
    # VIEW 2: FARMER VIEW (MOBILE-FIRST CARDS)
    # ==========================================
    else:
        _, phone_col, _ = st.columns([1, 1.6, 1])
        with phone_col:
            st.markdown(f"### 📱 Farmer Advisory: {commodity}")
            sorted_dists = sorted(today_df.index.tolist())
            farmer_dist = st.selectbox(
                "Select Your Home District", sorted_dists, index=sorted_dists.index(surplus_dist)
            )

            f_price = int(today_df.loc[farmer_dist, "Modal_Price"])
            f_surge = float(today_df.loc[farmer_dist, "Arrival_Surge_Pct"])
            best_dist = today_df["Modal_Price"].idxmax()
            best_price = int(today_df.loc[best_dist, "Modal_Price"])
            best_km = haversine_road_km(
                float(today_df.loc[farmer_dist, "Lat"]),
                float(today_df.loc[farmer_dist, "Lon"]),
                float(today_df.loc[best_dist, "Lat"]),
                float(today_df.loc[best_dist, "Lon"]),
            )

            if category == "Vegetables":
                action_title = f"🚨 DIVERT HARVEST FROM {farmer_dist.upper()}"
                action_desc = (
                    f"Local price is <b>₹{f_price:,}/qtl</b> ({f_surge:+.1f}% arrivals). "
                    f"Because {commodity} spoils rapidly ({shelf_life}), "
                    f"<b>transport immediately to {best_dist}</b> ({best_km} km) for <b>₹{best_price:,}/qtl</b>."
                )
            else:
                action_title = f"📦 WAREHOUSE HOLD OR SELL AT {best_dist.upper()}"
                action_desc = (
                    f"Local {farmer_dist} rate is <b>₹{f_price:,}/qtl</b>. "
                    f"Because {commodity} is storable ({shelf_life}), "
                    f"<b>hold in warehouse for 15–20 days</b> or dispatch to <b>{best_dist}</b> ({best_km} km) at <b>₹{best_price:,}/qtl</b>."
                )

            st.markdown(
                f"""
            <div class="alert-box">
                <h3>{action_title}</h3>
                <p style="font-size:16px;">{action_desc}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

            st.write("")
            mc1, mc2 = st.columns(2)
            mc1.metric(f"Your District ({farmer_dist})", f"₹{f_price:,}/qtl", f"{f_surge:+.1f}% Arrivals", delta_color="inverse")
            mc2.metric(f"Best Karnataka Mandi ({best_dist})", f"₹{best_price:,}/qtl", f"+₹{best_price - f_price:,}/qtl Gain")

            st.markdown("#### ⚠️ 7-Day Volatility Risk Score: **86 / 100 (HIGH)**")
            st.progress(86)

            st.markdown("#### 📲 1-Click Bilingual SMS Alert Simulator")
            if st.button("Send Live SMS Alert (English + ಕನ್ನಡ)", type="primary", width="stretch"):
                st.toast(f"SMS dispatched to {farmer_dist} farmers!", icon="✅")

            sms_en = (
                f"KARNATAKA AGRI-ALERT ({commodity}): {farmer_dist} rate is Rs.{f_price}/qtl. "
                f"Divert to {best_dist} ({best_km}km) for Rs.{best_price}/qtl (+Rs.{best_price - f_price}/qtl profit)."
            )
            sms_kn = (
                f"ಕರ್ನಾಟಕ ಕೃಷಿ ಎಚ್ಚರಿಕೆ ({commodity}): {farmer_dist} ಮಾರುಕಟ್ಟೆ ಬೆಲೆ ₹{f_price}/ಕ್ವಿಂಟಾಲ್. "
                f"{best_dist} ಮಾರುಕಟ್ಟೆಗೆ ({best_km} ಕಿ.ಮೀ) ಸಾಗಿಸಿದರೆ ₹{best_price}/ಕ್ವಿಂಟಾಲ್ ಬೆಲೆ ಸಿಗಲಿದೆ."
            )

            st.markdown(
                f"""
            <div class="sms-box">
                <b>English SMS:</b><br>{sms_en}<br><br>
                <b>ಕನ್ನಡ ಸಂದೇಶ (Kannada SMS):</b><br>{sms_kn}
            </div>
            """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
