"""
app.py
========
Streamlit dashboard for the AI-Powered Freight Forecasting & Charter
Optimization system (India East Coast dry-bulk chartering).

Run with:
    streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import load_all
from src.forecasting import build_route_feature_table
from src.direct_forecast import forecast_direct_route as forecast_route
from src.market_signal import get_market_signal, get_all_signals
from src.vessel_port import VESSEL_SPECS, check_compatibility, compatibility_matrix
from src.optimizer import (
    total_logistics_cost, spot_vs_contract, recommend_vessel, plan_multi_voyage_charter
)
from src.recommendation_engine import get_executive_recommendation

st.set_page_config(page_title="East Coast India Freight AI", layout="wide", page_icon="🚢")


@st.cache_data(show_spinner="Loading workbook data...")
def get_data():
    return load_all()


@st.cache_data(show_spinner="Checking trained models...")
def models_exist():
    return os.path.exists(os.path.join(os.path.dirname(__file__), "models", "direct", "metrics.pkl"))


data = get_data()
routes_df = data["routes_freight"]
route_options = routes_df.drop_duplicates("Route_ID")[["Route_ID", "Route_Name"]]
route_label_map = dict(zip(route_options["Route_Name"], route_options["Route_ID"]))

st.title("🚢 AI-Powered Freight Forecasting & Charter Optimization")
st.caption("India East Coast dry-bulk chartering — ML freight prediction, vessel–port compatibility, "
           "congestion risk, market-entry signals & multi-voyage cost optimization")

if not models_exist():
    st.warning(
        "⚠️ No trained forecasting models found. Please run `python -m src.direct_forecast --train` "
        "from the project root before using this dashboard, then refresh this page."
    )
    st.stop()

tabs = st.tabs([
    "🎯 Executive Recommendation", "📈 Freight Forecast", "🎯 Market Signal (BUY/WAIT)",
    "⚓ Vessel–Port Compatibility", "💰 Spot vs Contract", "🧭 Vessel Recommendation",
    "🗓️ Multi-Voyage Planner", "🌍 All Routes Overview", "📊 Global Market Context"
])

# ---------------------------------------------------------------- Tab 0: Executive Recommendation
with tabs[0]:
    st.subheader("Executive Recommendation")
    st.caption("Everything a charterer needs on one screen — forecast, timing, vessel, contract, "
               "risk, and the dollar impact of the recommendation — each number traceable to a "
               "validated component elsewhere in this app.")

    c1, c2, c3 = st.columns(3)
    with c1:
        exec_route_name = st.selectbox("Trade route", route_options["Route_Name"], key="exec_route")
    with c2:
        exec_qty = st.number_input("Cargo qty per voyage (MT)", min_value=10000, max_value=200000,
                                    value=75000, step=5000, key="exec_qty")
    with c3:
        exec_voyages = st.slider("Number of voyages", 1, 12, 4, key="exec_voyages")
    exec_route_id = route_label_map[exec_route_name]

    rec = get_executive_recommendation(exec_route_id, cargo_qty_mt=exec_qty,
                                        n_voyages=exec_voyages, data=data)

    signal_color = {"FIX NOW": "green", "WAIT": "red", "MONITOR": "orange"}.get(rec["signal"], "orange")
    st.markdown(f"## Signal: :{signal_color}[**{rec['signal']}**]  "
                f"·  Confidence: **{rec['confidence_label']}** ({rec['confidence_pct']}%)")
    st.info(rec["signal_rationale"])

    fc_df = pd.DataFrame(rec["forecast"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(fc_df["Month"]) + list(fc_df["Month"])[::-1],
        y=list(fc_df["CI_90pct_USD_Per_MT"]) + list(fc_df["CI_10pct_USD_Per_MT"])[::-1],
        fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(color="rgba(0,0,0,0)"),
        name="~80% confidence interval", hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(x=fc_df["Month"], y=fc_df["Forecast_Freight_Rate_USD_Per_MT"],
                              mode="lines+markers", name="Forecast ($/MT)", line=dict(color="#1f77b4")))
    fig.update_layout(title="Exact Freight Forecast, 1-6 Months", xaxis_title="Month",
                       yaxis_title="Freight Rate (USD/MT)", height=350)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recommended Vessel", rec["recommended_vessel"]["vessel_class"] if rec["recommended_vessel"] else "n/a")
    c2.metric("Recommended Contract", rec["recommended_contract_type"])
    c3.metric("Max Contract Savings", f"${rec['max_contract_savings_usd']:,.0f}")
    c4.metric("P(rate rises next month)", f"{rec['probability_increase_next_month']*100:.0f}%")

    st.markdown("#### 💵 Financial Impact")
    st.success(rec["financial_impact"]["framing"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Current Rate", f"${rec['financial_impact']['current_rate_usd_per_mt']}/MT")
    c2.metric("Next-Month Forecast", f"${rec['financial_impact']['next_month_forecast_usd_per_mt']}/MT")
    c3.metric("Total Expected Impact", f"${rec['financial_impact']['total_expected_impact_usd']:,.0f}")

    st.markdown("#### 📜 Contract Type Comparison")
    contract_df = pd.DataFrame(rec["contract_comparison"])
    st.dataframe(contract_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ⚠️ Risk Alerts")
        for r in rec["risk_alerts"]:
            icon = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(r["severity"], "⚪")
            st.write(f"{icon} **{r['type']}** — {r['message']}")
    with c2:
        st.markdown("#### 🔍 Top Factors Driving This Forecast")
        st.caption("Real SHAP-based feature attribution — not a generic importance ranking.")
        for d in rec["top_forecast_drivers"]:
            arrow = "🔺" if d["direction"] == "UP" else "🔻"
            st.write(f"{arrow} **{d['label']}** ({d['value']:+.4f}) — "
                     f"{d['direction']} by ${abs(d['shap_contribution_usd_per_mt']):.3f}/MT")

    st.caption("⚠️ The forecast (MAPE) is validated on ~150 out-of-sample months. The BUY/WAIT/"
               "FIX-NOW timing *decision* built on it has only been checked against a much smaller "
               "sample of actual historical calls — see README section 5.1's business-outcome audit "
               "before treating this as a proven trading strategy.")

# ---------------------------------------------------------------- Tab 1: Forecast
with tabs[1]:
    st.subheader("Route Freight-Rate Forecast")
    col1, col2 = st.columns([2, 1])
    with col1:
        route_name = st.selectbox("Select trade route", route_options["Route_Name"], key="fc_route")
    with col2:
        months_ahead = st.slider("Forecast horizon (months)", 1, 12, 6, key="fc_months")
    route_id = route_label_map[route_name]

    hist = build_route_feature_table(route_id, data).dropna(subset=["Freight_Rate_USD_Per_MT"])
    fc = forecast_route(route_id, months_ahead=months_ahead, data=data)

    import pickle
    metrics_path = os.path.join(os.path.dirname(__file__), "models", "direct", "metrics.pkl")
    with open(metrics_path, "rb") as f:
        all_metrics = pickle.load(f)
    val = all_metrics.get(route_id, {}).get("validation", {})

    st.info("ℹ️ This forecast uses a **dedicated model per horizon** (1-6 months out), each "
            "trained to predict the *change* from today's rate rather than the absolute level. "
            "Validated out-of-sample to beat naive persistence on all 8 routes — see the panel "
            "below for the numbers, and README section 5.1 for the full investigation.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Month"], y=hist["Freight_Rate_USD_Per_MT"],
                              mode="lines", name="Historical Freight Rate", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fc["Month"], y=fc["Forecast_Freight_Rate_USD_Per_MT"],
                              mode="lines+markers", name="Forecast (validated)",
                              line=dict(color="#d62728", dash="dash")))
    fig.add_trace(go.Scatter(
        x=list(fc["Month"]) + list(fc["Month"])[::-1],
        y=list(fc["CI_90pct_USD_Per_MT"]) + list(fc["CI_10pct_USD_Per_MT"])[::-1],
        fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(color="rgba(0,0,0,0)"),
        name="~80% confidence interval", hoverinfo="skip"
    ))
    fig.update_layout(xaxis_title="Month", yaxis_title="Freight Rate (USD/MT)", height=450,
                       legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Spot Rate", f"${hist['Freight_Rate_USD_Per_MT'].iloc[-1]:.2f}/MT")
    c2.metric(f"Forecast in {months_ahead}mo", f"${fc['Forecast_Freight_Rate_USD_Per_MT'].iloc[-1]:.2f}/MT")
    c3.metric("Model MAPE (validated)", f"{val.get('model_only_MAPE_pct', 'n/a')}%",
              help="Out-of-sample MAPE from walk-forward backtesting. Compare to naive MAPE.")
    c4.metric("P(rate rises next month)", f"{fc['Probability_Increase_vs_Today'].iloc[0]*100:.0f}%",
              help="Empirical probability, from this route's historical forecast-error distribution.")

    with st.expander("📊 Honest accuracy — model vs. naive baseline (walk-forward backtest)"):
        st.caption(
            "This forecast is validated with a genuine walk-forward backtest: a dedicated model per "
            "horizon is retrained at every step using only data available at that point, and compared "
            "against naive persistence (\"next month = this month\") on data never used to build or "
            "tune the models."
        )
        c1, c2 = st.columns(2)
        c1.metric("ML model (shipped)", f"{val.get('model_only_MAPE_pct','n/a')}% MAPE")
        c2.metric("Naive persistence", f"{val.get('naive_MAPE_pct','n/a')}% MAPE")
        if val.get("model_beats_naive", False):
            st.success(
                "✅ The model genuinely beats naive persistence for this route, validated "
                "out-of-sample across two independent test-window splits. See README.md section 5.1 "
                "for the full investigation, including four things tried at an earlier stage that did "
                "NOT help (a single recursive model, feature pruning, heavier blending with naive, "
                "and simple target differencing on their own)."
            )
        else:
            st.warning(
                "For this route, naive persistence currently performs comparably or better — "
                "see README.md section 5.1 for the full investigation."
            )
        st.caption("⚠️ Note: this MAPE is validated on ~130-150 out-of-sample months. The BUY/WAIT "
                   "*decision* built on top of this forecast has only been checked against a much "
                   "smaller number of actual timing calls — see the Market Signal tab and README 5.1's "
                   "business-outcome audit before treating it as a proven trading strategy.")
        st.dataframe(
            fc[["Month", "Forecast_Freight_Rate_USD_Per_MT", "CI_10pct_USD_Per_MT",
                "CI_90pct_USD_Per_MT", "Probability_Increase_vs_Today"]],
            use_container_width=True
        )

# ---------------------------------------------------------------- Tab 2: Market Signal
with tabs[2]:
    st.subheader("Market-Entry Signal: FIX NOW / WAIT / MONITOR")
    route_name2 = st.selectbox("Select trade route", route_options["Route_Name"], key="sig_route")
    horizon2 = st.slider("Signal forecast horizon (months)", 1, 12, 6, key="sig_months")
    route_id2 = route_label_map[route_name2]

    sig = get_market_signal(route_id2, months_ahead=horizon2, data=data)
    display_signal = {"BUY": "FIX NOW", "WAIT": "WAIT", "HOLD / MONITOR": "MONITOR"}[sig["signal"]]

    color = {"BUY": "green", "WAIT": "red", "HOLD / MONITOR": "orange"}[sig["signal"]]
    st.markdown(f"### Signal: :{color}[**{display_signal}**]  (confidence {sig['confidence_pct']}%)")
    st.info(sig["rationale"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Rate", f"${sig['current_rate_usd_per_mt']}/MT")
    c2.metric("6-Month Avg", f"${sig['trailing_6m_avg_usd_per_mt']}/MT")
    c3.metric("12-Month Avg", f"${sig['trailing_12m_avg_usd_per_mt']}/MT")
    c4.metric(f"Forecast @ {horizon2}mo", f"${sig['forecast_end_rate_usd_per_mt']}/MT",
              delta=f"{sig['forecast_trend_pct']}%")
    st.caption(f"Model's empirical probability the rate rises next month: "
               f"**{sig['probability_increase_next_month']*100:.0f}%** &nbsp;|&nbsp; "
               f"Validated forecast MAPE for this route: **{sig['model_backtest_mape_pct']}%** "
               f"(vs. naive persistence — see Forecast tab for the full comparison). "
               f"⚠️ The FIX-NOW/WAIT *decision rule* itself is checked against far fewer historical "
               f"timing calls than the forecast's MAPE — treat this as a decision aid, not a proven "
               f"trading strategy (README section 5.1 has the full business-outcome audit).")

# ---------------------------------------------------------------- Tab 3: Vessel-Port compatibility
with tabs[3]:
    st.subheader("Vessel ↔ Port Compatibility & Congestion Risk")
    ports_df = data["ports"]
    c1, c2 = st.columns(2)
    with c1:
        vessel_class = st.selectbox("Vessel class", list(VESSEL_SPECS.keys()))
    with c2:
        port_name = st.selectbox("Port", ports_df["Port_Name"])

    result = check_compatibility(vessel_class, port_name, ports_df)
    if result["is_compatible"]:
        st.success(f"✅ {vessel_class} CAN safely call at {result['port_name']}")
    else:
        st.error(f"🚫 {vessel_class} CANNOT safely call at {result['port_name']}")
        for v in result["violations"]:
            st.write(f"- {v}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Congestion Risk", result["congestion_risk_level"], f"score {result['congestion_risk_score']}/100")
    c2.metric("Berths (bulk)", result["port_berths"])
    c3.metric("Discharge Rate", f"{result['port_discharge_rate_tpd']:,.0f} TPD")

    with st.expander("Full compatibility matrix (all vessel classes × all ports)"):
        matrix = compatibility_matrix(ports_df)
        pivot = matrix.pivot(index="port_name", columns="vessel_class", values="is_compatible")
        st.dataframe(pivot.style.map(lambda v: "background-color:#c8f7c5" if v else "background-color:#f7c5c5"),
                     use_container_width=True)

# ---------------------------------------------------------------- Tab 4: Spot vs Contract
with tabs[4]:
    st.subheader("Spot Market vs Time-Charter Contract Comparison")
    c1, c2, c3 = st.columns(3)
    with c1:
        route_name3 = st.selectbox("Trade route", route_options["Route_Name"], key="svc_route")
    with c2:
        cargo_qty = st.number_input("Cargo qty per voyage (MT)", min_value=10000, max_value=200000,
                                     value=75000, step=5000)
    with c3:
        n_voyages = st.slider("Number of voyages", 1, 12, 4, key="svc_voyages")

    company_options = ["(latest available fleet)"] + sorted(data["fleet_rates"]["Company_Name"].unique().tolist())
    company = st.selectbox("Benchmark against company fleet rate", company_options)
    company_arg = None if company == "(latest available fleet)" else company

    route_id3 = route_label_map[route_name3]
    comp = spot_vs_contract(route_id3, cargo_qty, n_voyages, data, company_name=company_arg)

    c1, c2 = st.columns(2)
    c1.metric("Spot Market Total Cost", f"${comp['spot_total_cost_usd']:,.0f}")
    c2.metric("Time-Charter Total Cost", f"${comp['time_charter_total_cost_usd']:,.0f}")

    st.success(f"✅ Recommended strategy: **{comp['recommended_strategy']}** "
               f"(estimated savings ${comp['estimated_savings_usd']:,.0f})")

    with st.expander("Details"):
        st.write(f"Forecast spot rates (USD/MT) per voyage: {comp['spot_forecast_rates_usd_per_mt']}")
        st.write(f"Time-charter rate: ${comp['time_charter_rate_usd_per_day']:,.0f}/day over "
                 f"{comp['time_charter_total_days']} total days")

# ---------------------------------------------------------------- Tab 5: Vessel recommendation
with tabs[5]:
    st.subheader("Optimal Vessel Class Recommendation")
    c1, c2 = st.columns(2)
    with c1:
        route_name4 = st.selectbox("Trade route", route_options["Route_Name"], key="rec_route")
    with c2:
        cargo_qty4 = st.number_input("Cargo qty (MT)", min_value=10000, max_value=200000,
                                      value=75000, step=5000, key="rec_qty")
    route_id4 = route_label_map[route_name4]
    rec_df = recommend_vessel(route_id4, cargo_qty4, data)
    st.dataframe(rec_df, use_container_width=True)
    best = rec_df[rec_df["port_compatible"]].iloc[0] if rec_df["port_compatible"].any() else None
    if best is not None:
        st.success(f"🏆 Best compatible option: **{best['vessel_class']}** "
                    f"(congestion risk: {best['congestion_risk']}, est. cost ${best['est_total_landed_cost_usd']:,.0f})")
    else:
        st.warning("No fully compatible vessel class found for this route's destination port.")

# ---------------------------------------------------------------- Tab 6: Multi-voyage planner
with tabs[6]:
    st.subheader("Multi-Voyage Charter Planner")
    c1, c2, c3 = st.columns(3)
    with c1:
        route_name5 = st.selectbox("Trade route", route_options["Route_Name"], key="plan_route")
    with c2:
        cargo_qty5 = st.number_input("Cargo qty per voyage (MT)", min_value=10000, max_value=200000,
                                      value=75000, step=5000, key="plan_qty")
    with c3:
        n_voy5 = st.slider("Number of voyages to plan", 1, 12, 4, key="plan_voyages")

    route_id5 = route_label_map[route_name5]
    plan = plan_multi_voyage_charter(route_id5, cargo_qty5, n_voy5, data)

    st.info(f"Overall signal: **{plan['overall_market_signal']}** — {plan['overall_signal_rationale']}")
    c1, c2 = st.columns(2)
    c1.metric("Total Plan Cost", f"${plan['total_plan_cost_usd']:,.0f}")
    c2.metric("Cheapest Voyage Month", f"{plan['cheapest_voyage_month']} "
              f"(${plan['cheapest_voyage_rate_usd_per_mt']}/MT)")

    plan_df = pd.DataFrame(plan["voyage_plan"])
    st.dataframe(plan_df.style.map(
        lambda v: "background-color:#c8f7c5" if v == "FAVOURABLE MONTH" else "background-color:#f7e7c5",
        subset=["timing_cue"]
    ), use_container_width=True)

# ---------------------------------------------------------------- Tab 7: All routes overview
with tabs[7]:
    st.subheader("All Routes — Market Signal Overview")
    horizon7 = st.slider("Forecast horizon (months)", 1, 12, 6, key="all_months")
    all_sig = get_all_signals(months_ahead=horizon7, data=data)
    display_sig = all_sig.copy()
    display_sig["signal"] = display_sig["signal"].map({"BUY": "FIX NOW", "WAIT": "WAIT", "HOLD / MONITOR": "MONITOR"})
    st.dataframe(display_sig, use_container_width=True)

    buy_count = (all_sig["signal"] == "BUY").sum()
    wait_count = (all_sig["signal"] == "WAIT").sum()
    hold_count = (all_sig["signal"] == "HOLD / MONITOR").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("FIX NOW signals", buy_count)
    c2.metric("WAIT signals", wait_count)
    c3.metric("MONITOR signals", hold_count)

# ---------------------------------------------------------------- Tab 8: Global market context
with tabs[8]:
    st.subheader("Global Daily Freight Market Context (2000 – present)")
    st.caption("Genuine daily data from `Global_Freight.xlsx` — used as exogenous drivers "
               "(Baltic Dry Index, bunker price, Capesize benchmark, fleet-active ratio) "
               "in every route's forecasting model, and trend-projected forward instead of "
               "held flat.")
    gdf = data["global_daily_freight"]

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=gdf["Date"], y=gdf["Baltic_Dry_Index_BDI"],
                               mode="lines", name="Baltic Dry Index", line=dict(color="#2ca02c")))
    fig1.update_layout(title="Daily Baltic Dry Index", xaxis_title="Date", yaxis_title="BDI",
                        height=350)
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=gdf["Date"], y=gdf["Dry_Bulk_Capesize_Benchmark_USD_Day"],
                                   mode="lines", name="Capesize Benchmark", line=dict(color="#1f77b4")))
        fig2.update_layout(title="Dry-Bulk Capesize Benchmark (USD/day)", height=320)
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=gdf["Date"], y=gdf["Bunker_Fuel_Price_USD_MT"],
                                   mode="lines", name="Bunker Fuel Price", line=dict(color="#ff7f0e")))
        fig3.update_layout(title="Bunker Fuel Price (USD/MT)", height=320)
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("#### Market Cycles Summary")
    st.dataframe(data["market_cycles"], use_container_width=True)

    with st.expander("Shipping company profiles (context only)"):
        st.dataframe(data["company_profiles"], use_container_width=True)

st.divider()
st.caption("Built for Smart India Hackathon — Reactive spot-based East Coast India bulk chartering, "
           "solved with ML freight forecasting, vessel-port compatibility validation, congestion-risk "
           "scoring, market-entry timing signals, and multi-voyage cost optimization. Forecasting "
           "models trained on daily global freight-market data (2000–present).")
