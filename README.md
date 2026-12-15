# 🚢 AI-Powered Freight Forecasting & Charter Optimization
### East Coast India Dry-Bulk Vessel Chartering

An international-hackathon MVP that replaces reactive, spot-based bulk vessel chartering
on India's East Coast with a validated, explainable, end-to-end decision system: exact
$/MT freight forecasts, a market-timing signal, automatic vessel and contract-type
recommendation, risk alerts, and the dollar impact of following the recommendation — all
on one screen (`app.py`'s **Executive Recommendation** tab).

## MVP checklist — what's real, and what isn't

| Requirement | Status | Where |
|---|---|---|
| Exact freight forecast ($/MT, 1-6 months) | ✅ Built & validated | `direct_forecast.forecast_direct_route` |
| Residual ML (predicts deviation from naive, not the level) | ✅ Built & validated to add real value | `direct_forecast.py` — see section 5.1 |
| Market data as lagged features (BDI, Capesize TCE, bunker, fleet supply) | ✅ Built | `Global_Freight.xlsx` → lag-1 features |
| Market data: commodity prices, import/export demand | ❌ Not built — **no such data in either source workbook** | flagged, not faked — section 5.1 |
| Port data (draft, LOA, beam, berths, congestion, handling rate) | ✅ Built | `vessel_port.py`, from `3_Ports_Master_Deep_Detail` |
| Automatic vessel recommendation (Handysize→Capesize, cargo+port aware) | ✅ Built | `optimizer.recommend_vessel` |
| Market timing → FIX NOW / WAIT / MONITOR | ✅ Built | `market_signal.py` |
| Contract optimization (Spot vs Short-Term vs Multi-Voyage, lowest-cost pick) | ✅ Built | `recommendation_engine.compare_contract_types` |
| Risk alerts (volatility, congestion, bunker, fleet supply) | ✅ Built | `recommendation_engine.get_risk_alerts` |
| Risk alerts: weather/cyclone, geopolitical events | ❌ Not built — **no such data in either source workbook** | flagged, not faked |
| Confidence: forecast range + confidence level | ✅ Built (empirical, from real backtest errors) | `forecast_direct_route`'s CI + `_confidence_label` |
| Explainability (top factors: BDI↑, bunker↑, fleet↓) | ✅ Built with real SHAP values, not generic importances | `direct_forecast.explain_forecast` |
| Financial impact ($/MT and total $ of the recommendation) | ✅ Built | `recommendation_engine.compute_financial_impact` |

> **⚠️ Read section 5.1 before presenting to judges.** This system has been through four
> rounds of external methodology review, each one catching something real: leakage bugs
> (round 1), a modest validated fix (round 2), the actual accuracy unlock — dedicated
> per-horizon residual models, beating naive persistence on all 8 routes by ~5-6% (round
> 3) — and, this round, two genuine bugs in the new features (a zero-width confidence
> interval, and a Multi-Voyage contract type that was silently pricing identical to Spot)
> that were found and fixed before shipping. It also found that the BUY/WAIT *business
> decision* (as opposed to the *forecast* backing it) has not yet been proven to save
> money on a large enough sample to trust. All of this is documented, not hidden, because
> that's what makes the validated ~5-6% result credible.

---

## 1. What this solves

| Problem | Solution module |
|---|---|
| No freight-rate forecasting | `src/direct_forecast.py` — validated per-route, per-horizon residual ML models |
| No optimal market-entry timing | `src/market_signal.py` — FIX NOW / WAIT / MONITOR signal engine |
| No vessel–port compatibility checks | `src/vessel_port.py` — draft/LOA/beam validation + congestion risk |
| No automatic vessel selection | `src/optimizer.py` → `recommend_vessel()` |
| No contract-type optimization | `src/recommendation_engine.py` → `compare_contract_types()` (Spot / Short-Term / Multi-Voyage) |
| No risk visibility | `src/recommendation_engine.py` → `get_risk_alerts()` |
| No forecast explainability | `src/direct_forecast.py` → `explain_forecast()` (real SHAP attribution) |
| No $ translation of a recommendation | `src/recommendation_engine.py` → `compute_financial_impact()` |
| No total-cost visibility | `src/optimizer.py` → `total_logistics_cost()` (freight + Indian import tax) |

All of this is wrapped in an interactive Streamlit dashboard (`app.py`), with the
**Executive Recommendation** tab as the single consolidated view.

There is now a **second, real front end**: `api.py` (a Flask JSON API) plus `frontend/`
(a React + Vite + Tailwind + Recharts single-page app) that renders the exact same
`src/` pipeline as a dark-themed "charter intelligence terminal" — trade-route picker,
live forecast chart, market signal, vessel/port compatibility, cost comparison, a
multi-voyage planner, and a "What If" scenario sandbox, all backed by the trained models,
not mock data. See **section 10** for the full architecture, API reference, and how to
run it.

---

## 2. Project structure

```
maritime_freight_ai/
├── README.md                      <- you are here
├── requirements.txt                <- Python dependencies (incl. flask, flask-cors for the API)
├── train_models.py                 <- one-time / on-data-refresh model training script
├── app.py                          <- Streamlit dashboard (the original "product")
├── api.py                          <- Flask JSON API — wraps src/ for the React frontend (NEW)
├── Dockerfile                      <- container build for the Streamlit app (trains models, runs tests, then `streamlit run app.py`)
├── data/
│   ├── SIH_Data_F.xlsx             <- source workbook (6 sheets, 2000-2026)
│   └── Global_Freight.xlsx         <- daily global freight-market data (2000-present)
├── models/
│   ├── direct/                     <- SHIPPED: 48 per-horizon models (created by train_models.py)
│   ├── model_*.pkl, strategy_*.pkl <- superseded recursive-blend models (src/forecasting.py, kept for reference)
├── src/
│   ├── data_loader.py              <- loads & cleans both workbooks
│   ├── forecasting.py              <- SUPERSEDED recursive-blend forecasting (kept for comparison; see README 5.1)
│   ├── direct_forecast.py          <- SHIPPED: direct per-horizon residual forecasting, algorithm bake-off, SHAP explainability, business-outcome audit
│   ├── recommendation_engine.py    <- SHIPPED: consolidated FIX NOW/WAIT/MONITOR + vessel + contract + risk + $ impact engine
│   ├── market_signal.py            <- FIX NOW / WAIT / MONITOR market-timing engine
│   ├── vessel_port.py              <- vessel-class ↔ port compatibility + congestion risk
│   └── optimizer.py                <- cost calc, spot-vs-contract, vessel pick, multi-voyage plan
├── frontend/                       <- React + Vite + Tailwind v4 + Recharts web app (NEW — see section 10)
│   ├── src/
│   │   ├── MaritimeAI.jsx          <- the entire UI: sidebar, 10 sections, What-If scenario panel
│   │   ├── api.js                  <- thin fetch client for every api.py endpoint
│   │   ├── hooks.js                <- useFetch (data fetching + loading/error state) and useDebouncedValue
│   │   ├── App.jsx                 <- mounts <MaritimeAI />
│   │   └── index.css               <- Tailwind import + dark background reset
│   ├── vite.config.js              <- dev-server proxy: /api/* → http://127.0.0.1:5000
│   └── package.json
├── .claude/
│   └── launch.json                 <- lets the Claude Code browser preview start `npm run dev` in frontend/
├── tests/
│   └── test_pipeline.py            <- smoke tests + leakage/accuracy/bug regression guards for every module
└── outputs/                        <- scratch folder for exported CSVs/reports (empty by default)
```

---

## 3. Requirements

**For the ML pipeline + Streamlit dashboard:**
- Python 3.9+
- pip

Everything else is installed via `requirements.txt`:

```
pandas, numpy, scikit-learn, openpyxl, streamlit, plotly,
xgboost, lightgbm, catboost, shap, flask, flask-cors
```

**Additionally, for the React web app** (`frontend/`, section 10) — optional, only needed
if you want the new dashboard instead of / alongside Streamlit:
- Node.js 18+ and npm (the frontend was built and tested with Node 22 / npm 11)

---

## 4. How to start / test / run (step by step)

### Step 1 — Unzip and enter the project

```bash
unzip maritime_freight_ai.zip
cd maritime_freight_ai
```

### Step 2 — (Recommended) create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Train the forecasting models (one-time)

This reads both workbooks, builds an extended feature table per trade route (lags,
momentum, volatility, cross-market signals), trains a dedicated regularized
GradientBoosting model **per route per forecast horizon** (48 models total), and pickles
them into `models/direct/`.

```bash
python train_models.py
```

Expected output (numbers are illustrative — training is deterministic given the data;
this run retrains each horizon's model at every backtest step, so it takes a couple of
minutes):

```
Loading workbook data from data/SIH_Data_F.xlsx and data/Global_Freight.xlsx ...
Training 48 models (8 routes x 6 horizons), each predicting the residual over
naive persistence, and running the walk-forward backtest against naive...

[RT-AF-01] direct model-only MAPE=3.51%  naive MAPE=3.76%  (147 obs)  ✅ beats naive
...
====================================================================================================
HONEST ACCURACY SUMMARY — shipped model vs. naive, out-of-sample
====================================================================================================
  RT-AF-01    model MAPE= 3.51%   naive MAPE= 3.76%   (✅ beats naive)
  ...
Routes where the shipped model beats naive persistence: 8/8
```

> See README section 5.1 for the full three-round story. Other useful commands:
> `python train_models.py --bakeoff` (compares GradientBoosting/HistGradientBoosting/
> XGBoost/LightGBM/CatBoost on one route), `python train_models.py --business` (the $
> BUY/WAIT outcome audit — read the caveat in section 5.1 first), and
> `python train_models.py --legacy-experiment` (the superseded recursive-blend
> architecture's own variant comparison, kept for reference). Re-run the default
> `train_models.py` any time `data/*.xlsx` is updated.

### Step 5 — Run the automated test suite

```bash
python tests/test_pipeline.py
```

or, if you have `pytest` installed:

```bash
pip install pytest
python -m pytest tests/ -v
```

Expected: `ALL TESTS PASSED ✅` — this exercises data loading, both forecasting
architectures (the shipped direct per-horizon model and the superseded recursive one),
the BUY/WAIT signal engine, vessel-port compatibility, every optimizer function, and
leakage guards for both feature sets.

### Step 6 — Launch the dashboard

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) — open it in your
browser. The app has 9 tabs:

0. **🎯 Executive Recommendation** — the centerpiece: exact $/MT forecast with confidence band, FIX NOW/WAIT/MONITOR signal, recommended vessel, recommended contract type, risk alerts, top SHAP-based forecast drivers, and $ financial impact — all on one screen
1. **📈 Freight Forecast** — pick a route, see historical vs. forecast freight rate chart with a confidence band, plus the honest model-vs-naive validation numbers
2. **🎯 Market Signal (FIX NOW/WAIT/MONITOR)** — the recommendation engine with plain-English rationale and a business-outcome caveat
3. **⚓ Vessel–Port Compatibility** — pick vessel class + port, get pass/fail + congestion risk + a full compatibility heat-map
4. **💰 Spot vs Contract** — compares fixing on the spot market vs a Time-Charter, voyage by voyage
5. **🧭 Vessel Recommendation** — ranks vessel classes by port compatibility, congestion risk, and cost
6. **🗓️ Multi-Voyage Planner** — spreads N voyages across the forecast horizon, with the Multi-Voyage/COA volume discount applied, and tags each month FAVOURABLE/COSTLIER
7. **🌍 All Routes Overview** — one table with the FIX NOW/WAIT/MONITOR signal for every route at once
8. **📊 Global Market Context** — the daily BDI/Capesize/bunker charts and labelled market eras

> **Prefer a different front end?** Section 10 documents a second UI — a Flask JSON API
> (`api.py`) plus a React/Vite dashboard (`frontend/`) — that renders the same `src/`
> pipeline as a dark "charter intelligence terminal" with a live forecast chart, a
> What-If scenario sandbox, and 10 sections. It runs alongside Streamlit (different ports)
> and needs Node.js in addition to Python. Jump to **section 10** for the full walkthrough.

### Step 7 — (Optional) Use the modules directly in Python / a notebook

```python
from src.data_loader import load_all
from src.direct_forecast import forecast_direct_route, compute_business_outcome, explain_forecast
from src.market_signal import get_market_signal
from src.vessel_port import check_compatibility
from src.optimizer import spot_vs_contract, plan_multi_voyage_charter
from src.recommendation_engine import get_executive_recommendation

data = load_all()

# The single consolidated recommendation (what the Executive Recommendation tab shows)
rec = get_executive_recommendation("RT-AU-01", cargo_qty_mt=75000, n_voyages=4, data=data)
print(rec["signal"], rec["recommended_vessel"], rec["recommended_contract_type"])
print(rec["financial_impact"]["framing"])

# 6-month freight forecast for Hay Point (Aus) -> Paradip, with confidence interval
print(forecast_direct_route("RT-AU-01", months_ahead=6, data=data))

# Top SHAP-based drivers behind the 1-month forecast
print(explain_forecast("RT-AU-01", horizon=1, data=data))

# FIX NOW/WAIT/MONITOR signal
print(get_market_signal("RT-AU-01", months_ahead=6, data=data))

# Can a Capesize vessel call at Haldia?
print(check_compatibility("Capesize", "Haldia", data["ports"]))

# Spot vs contract for 4 voyages of 75,000 MT each
print(spot_vs_contract("RT-AU-01", 75000, 4, data))

# Full multi-voyage plan (with the COA volume discount applied)
print(plan_multi_voyage_charter("RT-AU-01", 75000, 4, data))

# $-savings audit of the FIX-NOW/WAIT rule (read the caveat in README 5.1 first)
print(compute_business_outcome("RT-AU-01", data))
```

Every module also has a `if __name__ == "__main__":` block, so you can run
`python -m src.direct_forecast`, `python -m src.market_signal`, `python -m src.vessel_port`,
or `python -m src.optimizer` directly to see sample output for that module in isolation.

---

## 5. How the AI/ML actually works (for the jury / judges)

### 5.1 Freight-rate forecasting — three rounds of audit, and what's actually shipped

**This section documents three rounds of external review, each one making the system
measurably better or more honest. Read this before presenting the project — especially
the business-outcome caveat near the end.**

**TL;DR of what ships today:** a dedicated GradientBoosting model per route per forecast
horizon (1-6 months), predicting the *residual over naive persistence* rather than the
absolute level, on an extended feature set (lags, momentum, volatility, cross-market
signals). Validated via expanding-window walk-forward backtesting to **beat naive
persistence on all 8 routes**, by a real ~5-6% relative MAPE margin — the strongest and
most consistent result across three rounds of trying to beat a very strong naive baseline.

<details>
<summary><b>Round 1 — leakage & methodology bugs (click to expand)</b></summary>

| Review checkpoint | Verdict | What was done |
|---|---|---|
| 12-month test set too small | 🔴 Confirmed bug | Backtest window increased to 48 months, ~130 rolling origin×horizon observations per route. |
| Random train/test split | 🟢 Was never an issue | Split was always chronological. |
| `Total_Estimated_Voyage_Freight_USD_75kMT` as a feature | 🟢 Was never an issue | Confirmed absent; guarded by tests. |
| Same-month bunker/fleet features | 🔴 Confirmed bug | All exogenous drivers lagged by 1 month (`_lag1` columns). |
| GradientBoosting vs. naive baseline | 🔴 Confirmed gap | Walk-forward backtest added, comparing against naive & seasonal-naive baselines. |

After fixing the two real bugs, the honest result was: naive persistence beat the ML
model at every horizon, on all 8 routes. Not a flattering result, but an honest one.
</details>

<details>
<summary><b>Round 2 — four fixes proposed, two worked (click to expand)</b></summary>

| Suggested fix | Result | Kept? |
|---|---|---|
| Target differencing (predict `y_t - y_{t-1}`) | Made accuracy worse alone (~5.4-6.9% MAPE vs. ~4.4%) | ❌ Reverted (alone) |
| Prune features (drop long lags) | No improvement | ❌ Reverted |
| Increase regularization | Made the raw model alone much worse (~6.9% MAPE) | Kept anyway |
| Blend with baseline | Blending a small, regularized model weight into naive beat naive outright | ✅ Kept |

This got the recursive architecture (`src/forecasting.py`) to a genuine but modest ~3%
relative MAPE improvement over naive, on all 8 routes — the blend was doing all the work,
since the raw model alone was still worse than naive.
</details>

**Round 3 — a longer, more specific list of fixes, tested honestly:**

| Suggested fix | Feasible with our data? | Result |
|---|---|---|
| Residual forecasting (`actual_{t+h} - naive_t`) | ✅ Yes | This is the same idea as Round 2's "target differencing" for h=1, but combined with dedicated per-horizon models (next row) it works — see below. |
| Dedicated per-horizon (H1-H6) models instead of one recursive model | ✅ Yes | **This was the key unlock.** Avoids recursive error compounding entirely — each horizon predicts directly from features known today. |
| Stronger lag/momentum/volatility features | ✅ Yes | Added `lag_2`, 1-3mo and 3-6mo momentum, 12-month rolling volatility, a volatility-regime ratio. |
| Cross-market signals (BDI momentum, freight-vs-BDI, freight-vs-Capesize, fleet-demand imbalance) | ✅ Yes, using what the data has | Added all of these using the Capesize benchmark, BDI, bunker price, and fleet-active ratio already in `Global_Freight.xlsx`. No separate Panamax/Supramax benchmark or USD/INR series exists in either workbook, so those two specific signals were not built — flagged, not faked. |
| Test stronger algorithms (XGBoost, LightGBM, CatBoost, HistGradientBoosting, vs. GradientBoosting) | ✅ Yes, all 5 installed and bench-marked | GradientBoosting and CatBoost were the strongest in a single-split screen; GradientBoosting was chosen for the full walk-forward validation (best result, fastest to retrain at every step). Run `python train_models.py --bakeoff` to see all 5 compared. |
| Ensemble Naive + Residual-ML + a classical time-series model (e.g. SARIMAX), with learned weights | ⚠️ Partially | The Naive+ML blend is implemented and tested (see Round 2). A third SARIMAX leg was scoped but not built — the two-way result was already strong enough, and time-boxing this project meant prioritizing validating what was built over adding a third untested component. Flagged as a real next step, not silently dropped. |
| Nested walk-forward validation (tune on an inner window, test on an untouched outer window) | ✅ Yes, in the form that fits this data size | `direct_backtest` splits its 48-month test window into a SELECTION half and a VALIDATION half never touched by any tuning decision. A full k-fold-nested version was not built — see the honest note on selection-noise below, which is exactly the failure mode nested CV is meant to catch, and which was caught anyway by testing two different split ratios. |
| Directional accuracy | ✅ Yes | Added to `direct_forecast.bake_off` — reported alongside MAPE, not as a replacement for it. |
| Confidence intervals + probability of increase | ✅ Yes | `forecast_direct_route` returns an empirical ~80% interval and a probability-of-increase, built from this route/horizon's own historical out-of-sample error distribution (no separate quantile model needed). |
| Regime-aware weighting (different models/weights per volatility regime) | ⚠️ Partial | A volatility-regime *feature* (`vol_regime_ratio`) was added and is available to the model. Fully separate models per regime were not built — the labelled `Market_Era` feature (added in the previous round) already gives the model regime information; a further split was judged not worth the added complexity without evidence it was needed. |
| External real-world data: port congestion/waiting time, AIS vessel positioning, Indian coal demand/imports, weather/cyclone disruption, USD/INR, vessels under repair/order | ❌ **Not implemented — infeasible with current data** | None of these exist in `SIH_Data_F.xlsx` or `Global_Freight.xlsx`. Fabricating plausible-looking numbers for them would be worse than not having the feature, so they are documented here as real, concrete data-integration opportunities rather than invented. |
| Remove leakage aggressively | ✅ Ongoing | Every new feature added this round is lag-1 or built purely from already-lagged values; guarded by `test_no_leakage_in_direct_features`. |
| Benchmark every improvement against naive | ✅ Yes | This is the discipline the whole three-round audit follows — nothing above is claimed without a naive comparison. |
| Optimize for the actual business outcome, not MAPE alone | ✅ Yes, and the result is a caution, not a victory lap — see below. |

**The winning architecture (`src/direct_forecast.py`), validated on all 8 routes:**

| Route | Direct model MAPE (shipped) | Naive MAPE |
|---|---|---|
| RT-AF-01 | 3.51% | 3.76% |
| RT-AF-02 | 3.56% | 3.75% |
| RT-AU-01 | 3.55% | 3.76% |
| RT-AU-02 | 3.53% | 3.76% |
| RT-ID-01 | 3.56% | 3.76% |
| RT-ID-02 | 3.54% | 3.75% |
| RT-RU-01 | 3.52% | 3.76% |
| RT-US-01 | 3.52% | 3.76% |

That's a genuine ~5-6% relative improvement — better than Round 2's ~3%, and crucially the
raw model now beats naive **on its own**, without needing to be blended with it (blending
was tested again here too — see the "honest note on selection noise" below for why it was
*not* kept this time). Per-horizon, the model wins at 5 of 6 horizons; horizon 6 is a
near-toss-up (6.82% vs. 6.66% on one route's validation split) and is reported as such
rather than hidden.

**Why the direct architecture works where the recursive one didn't:** the old architecture
recursively fed each month's own prediction back in as next month's "known" lag — so any
small error compounds forward for 6 months. The new architecture predicts each horizon
independently, directly from information known *today*. Combined with predicting the
residual (a small number close to zero) instead of the level (a large number the model
has to reproduce exactly), the model has a much easier, more honest job.

**Honest note on selection noise (why this round's blend attempt was dropped):** the same
continuous-blend mechanism from Round 2 was tried again here. With the improved features,
the raw model was strong enough that blending — chosen from a small (~24-observation)
selection sample — actually picked a partial weight that scored *worse* on the separate
validation sample than just trusting the model fully. Testing a different selection/
validation split ratio (70/30 instead of 50/50) confirmed this wasn't a fluke of one split:
the model-alone result was the most consistent option across both configurations tested.
This is a real limitation of tuning any weight on ~150 monthly observations — flagged
rather than hidden, and resolved by shipping the simpler, more consistently-validated
option (no blending) instead of the fancier one.

Run `python train_models.py --bakeoff` to see the 5-algorithm comparison, or
`python -m src.direct_forecast` directly for a full single-route run.

**Business-outcome audit — a genuine caution, not a footnote:**
MAPE improvement doesn't automatically mean money saved. A simple BUY-now/WAIT rule (buy
now unless the model predicts next month's rate will drop by more than 1%) was
backtested against always chartering at today's spot rate, over the same 48-month window,
for all 8 routes:

```
python train_models.py --business
```

Result: the rule recommended waiting only 3 times out of 48 months (rare — this model is
usually not confident enough to override "buy now"), and in this specific historical
window — a generally rising-rate period — **all 3 of those WAIT calls turned out to be
wrong**, costing about 0.28% more than always buying immediately, consistently across all
8 routes (the routes share global macro drivers, so this is one shared event, not 8
independent ones). This is a **very small sample** (3 decisions) compared to the ~150
observations backing the MAPE claim, so it's not strong evidence the timing signal is
useless — but it's also not evidence it works, and the honest, current answer is: **treat
the BUY/WAIT signal as a decision aid grounded in a validated forecast, not as a proven
trading strategy**, until it can be checked against more historical timing decisions than
this dataset's ~4-year test window provides. The dashboard's Market Signal tab now says
this explicitly.

**What ships, concretely:**
- **Data**: monthly per-route freight rate (`5_Routes_Monthly_Freight_Report`), enriched
  with lag-1 monthly-averaged Baltic Dry Index, bunker price, Capesize benchmark, and
  fleet-active ratio from `Global_Freight.xlsx`; lag-1 crude-oil context from
  `SIH_Data_F.xlsx`; and the extended momentum/volatility/cross-market features above.
- **Model**: one GradientBoostingRegressor per route **per forecast horizon** (48 models
  total), heavily regularized, retrained on an expanding window every time
  `train_models.py` runs, predicting the residual over naive persistence.
- **No recursion, no blending**: each horizon's model predicts directly from features
  known today; naive persistence is added back to the predicted residual to get the level.
- **Confidence intervals & directional probability**: built empirically from each route/
  horizon's own historical out-of-sample errors (from the walk-forward backtest), not a
  separate quantile-regression model.
- The superseded recursive-blend architecture still lives in `src/forecasting.py` (its
  own `--legacy-experiment` flag still works) for comparison, but nothing in the app uses
  it anymore.

### 5.2 Market-entry signal (FIX NOW / WAIT / MONITOR)
A transparent, rule-based layer on top of the ML forecast (deliberately *not* a black box,
since a charterer needs to justify the call to management). Internally the code still uses
`BUY`/`HOLD` as the underlying signal names (see `market_signal.py`); the dashboard and
this README display them using standard chartering terminology:

- **FIX NOW** (internally `BUY`) — current spot rate is at/below its trailing 6-month
  average **and** the forecast trend over the chosen horizon is flat-to-rising → charter
  now before it gets pricier.
- **WAIT** — current spot rate is above its trailing 6-month average **and** the forecast
  trend is falling → rates look set to soften, delay the fixture.
- **MONITOR** (internally `HOLD / MONITOR`) — mixed signal (e.g., cheap now but forecast to
  fall further, or expensive now but forecast to keep rising) — the tool surfaces the
  numbers and lets a human decide rather than force a false-confidence call.
- **Confidence score (30-95%)**, with a **High/Medium/Low label**, combines the model's
  empirical probability-of-increase (how far from a coin-flip 50% it sits) with the
  trend/average gap, penalized by the route model's own validated MAPE.

### 5.3 Vessel–port compatibility & congestion risk
- Vessel-class dimensions (DWT, LOA, beam, laden draft) are industry-standard reference
  bands for Handysize / Supramax / Ultramax / Panamax / Kamsarmax / Post-Panamax /
  Capesize / Mini-Cape / Newcastlemax / VLOC (the workbook does not ship a vessel-spec
  sheet, so these widely-published class definitions are used as the vessel side of the
  check — see `VESSEL_SPECS` in `src/vessel_port.py`).
- These are checked against each port's `Max_Draft_m`, `Max_LOA_m`, `Max_Beam_m` from
  `3_Ports_Master_Deep_Detail`, plus the port's own listed `Compatible_Vessels`.
- **Congestion-risk score (0-100)** is a weighted heuristic: fewer bulk berths, slower
  discharge rate (TPD), and larger tidal range (which restricts berthing windows) each
  push the score up; it is bucketed into LOW / MODERATE / HIGH for quick reading.

### 5.4 Explainability — real SHAP attribution, not generic feature importances
`direct_forecast.explain_forecast(route_id, horizon)` runs `shap.TreeExplainer` (exact for
tree ensembles, not an approximation) on the specific horizon's trained model and the
specific feature row used for today's forecast, returning the top 4 features that pushed
*this particular prediction* up or down, each in plain English with its $/MT contribution,
e.g. *"Capesize TCE momentum (3mo): +8.2% — pushing the forecast UP by $2.10/MT."* This is
per-prediction attribution, not a static global ranking — the top drivers can and do change
from route to route and month to month, which is what makes it explainable rather than a
fixed marketing claim.

### 5.5 Executive Recommendation Engine — the consolidated MVP centerpiece
`src/recommendation_engine.py` is a thin orchestration layer: every number it shows comes
from an already-validated function elsewhere in the codebase. It exists to answer one
question — *given everything else in this project, what should I actually do?*

- **`compare_contract_types`**: a genuine three-way comparison of Spot (voyage-by-voyage at
  the forecast rate), Short-Term Time Charter (a company's realized TC rate), and
  Multi-Voyage/COA. **A real bug was found and fixed here**: the first version priced
  Multi-Voyage/COA identically to Spot, because both simply summed the same forecasted
  monthly rates — there was no actual COA-specific pricing. Real Contract-of-Affreightment
  agreements typically carry a modest volume discount vs. spot (the shipowner takes on less
  repositioning/idle risk from a committed multi-voyage booking), so `plan_multi_voyage_charter`
  now applies a documented, configurable `coa_volume_discount_pct` (default 4%, a commonly-cited
  real-world range — **not derived from this project's data**, since neither workbook contains
  actual COA discount figures; set to 0 to disable and compare on pure forecasted spot rates).
- **`get_risk_alerts`**: consolidates the volatility-regime feature, port congestion risk,
  bunker-price momentum, and fleet-supply momentum into a short alert list. Does **not**
  include weather/cyclone or geopolitical alerts — no such data exists in either workbook,
  and a plausible-looking fabricated alert would be worse than no alert at all.
- **`compute_financial_impact`**: translates the 1-month forecast move directly into $/MT
  and total $ for the entered cargo size — framed as "cost of waiting" or "value of fixing
  now." This is a transparent unit conversion of an already-validated forecast, not a new
  claim; see the business-outcome caveat below before treating it as guaranteed savings.
- **A second real bug was found and fixed here**: the empirical confidence interval and
  probability-of-increase in `forecast_direct_route` were silently degenerate (zero-width
  interval, hard 0%/100% probability) because the walk-forward backtest's raw per-horizon
  errors were never actually being saved to `models/direct/metrics.pkl`, so the lookup
  always fell back to "no historical errors available." Fixed by saving the raw backtest
  results and properly grouping them by horizon; confidence intervals now have real,
  horizon-widening width and probabilities vary smoothly instead of snapping to 0 or 1.
  Both bugs are guarded by regression tests (`test_confidence_intervals_have_real_width`,
  `test_contract_types_are_genuinely_distinct`).

**Business-outcome caveat (repeated here because it matters most for this section):** the
Executive Recommendation tab's Financial Impact panel shows what the forecast *implies* in
dollars — it is not a backtested trading strategy. Section 5.1's business-outcome audit
found the underlying FIX NOW/WAIT rule was checked against only 3 historical timing calls,
too few to call it validated. Every dollar figure in this tab is honestly labelled with
that caveat in the dashboard itself.

### 5.6 Charter optimization
- **Total logistics cost** = freight cost (rate × cargo qty) + Indian import tax (percentage
  duties + flat Rs./MT cess, parsed from `6_Tariffs_Taxes_Port_Dues` and matched to the
  route's cargo commodity, converted to USD at a configurable INR/USD rate).
- **Spot vs contract** compares the sum of ML-forecast spot rates across N voyages against
  a Time-Charter period rate (a company's realized `Avg_Realized_Time_Charter_Rate_USD_Day`
  from `4_Company_Fleet_Rates_Monthly`) applied to the same total transit days, and
  recommends whichever is cheaper with the dollar savings shown.
- **Vessel recommendation** ranks every vessel class for a route's destination port by
  port compatibility first, then congestion risk, surfacing the cheapest fully-compatible
  option.
- **Multi-voyage planner** lays out N voyages across the forecast horizon, applies the
  documented COA volume discount (see 5.5), tags each month FAVOURABLE / COSTLIER relative
  to the plan's own average forecast rate, and reports the cheapest month to fix.

---

## 6. Data sources

### `data/SIH_Data_F.xlsx` — 6 sheets, ~2000-2026:

1. `1_Daily_Crude_Bunker_Fuel` — daily country-wise crude oil & bunker fuel prices (used for supplementary Brent/India-basket crude context)
2. `2_Freight_Company_Fixtures` — yearly Baltic Dry Index & shipowner fixture rates (legacy reference, superseded by `Global_Freight.xlsx` for the BDI feature — see below)
3. `3_Ports_Master_Deep_Detail` — 22 global/Indian ports: draft, LOA, beam, berths, discharge rate
4. `4_Company_Fleet_Rates_Monthly` — 8 shipowners/charterers, monthly fleet & TC rates
5. `5_Routes_Monthly_Freight_Report` — 8 trade routes into India's East Coast, monthly freight cost per MT (**this is the forecasting target**)
6. `6_Tariffs_Taxes_Port_Dues` — Indian customs duty / cess reference table

### `data/Global_Freight.xlsx` — 3 sheets, genuine **daily** data 2000 → present:

1. `Daily Freight Time-Series` (9,739 days) — daily Baltic Dry Index, daily bunker fuel price,
   dry-bulk Capesize benchmark rate, container & tanker VLCC benchmark rates, and fleet
   active/idle ratio. This is now the **primary source of exogenous market-driver features**
   for every route's forecasting model (replacing the earlier, coarser yearly-BDI table),
   because it is materially higher frequency and current through today.
2. `Company Profiles` — fleet size, capacity, and market share for 11 major global carriers (context)
3. `Market Cycles Summary` — 5 labelled shipping market eras (e.g. "COVID-19 Disruption
   Supercycle", "Red Sea Crisis & Geopolitical Shift") with era-level averages, shown in the
   dashboard's Global Market Context tab for narrative/jury context.

Both workbooks are merged month-by-month inside `src/forecasting.py::build_route_feature_table()`.

---

## 7. Known simplifications (documented for transparency)

- The validated improvement over naive persistence is real (~5-6% relative MAPE
  reduction, all 8 routes) but modest in absolute terms — this is an honestly-validated,
  incremental improvement over a very strong simple baseline, not a breakthrough
  forecasting engine. Don't oversell it as more than that.
- The FIX-NOW/WAIT *business decision* built on top of the forecast has NOT been shown to
  save money — a backtest of the simplest possible timing rule found it recommended
  waiting only 3 times in 48 months, and lost all 3 times in this specific (rising-rate)
  historical window (see section 5.1's business-outcome audit). Treat it as a decision
  aid grounded in a validated forecast, not a proven trading strategy. The Executive
  Recommendation tab's Financial Impact panel repeats this caveat directly in the UI.
- The Multi-Voyage/COA volume discount (4%, see section 5.5) is a documented, configurable
  assumption based on common real-world practice — it is NOT derived from data in either
  workbook, since neither contains actual COA pricing. Set `coa_volume_discount_pct=0` to
  compare on pure forecasted spot rates instead.
- Six specific real-world data sources were identified as valuable but are **not
  implemented because they don't exist in either source workbook**: port congestion/
  waiting time (beyond the static berth/discharge-rate stats already used), AIS vessel
  positioning, Indian coal demand/imports, commodity prices beyond crude oil, weather/
  cyclone disruption indices, and a live USD/INR series. Adding these would require
  sourcing new data, not just more feature engineering on what's here.
- A third ensemble leg (a classical time-series model like SARIMAX, blended with naive +
  ML) was scoped but not built, in favor of validating the two-way result thoroughly
  within the project's time-box — a genuine next step, not a silently-dropped one.
- Explainability (`explain_forecast`) uses real per-prediction SHAP values, but only for
  the 1-month-ahead horizon in the Executive Recommendation tab by default — the top
  drivers can differ at longer horizons, and `explain_forecast(route_id, horizon)` accepts
  any horizon 1-6 if you want to inspect those directly.
- Exogenous forecast drivers used by the model are lag-1 (last-known-month) values, not
  trend-projected or forecast forward, since the direct per-horizon architecture predicts
  each horizon straight from information known today rather than recursively.
- The market-regime feature (`Market_Era`) reflects whichever regime was current as of
  the forecast origin — the model benefits from knowing the current regime but cannot
  itself predict when a regime will change.
- Vessel specifications are industry-standard reference bands, not a per-vessel registry
  (neither workbook has a vessel-level spec sheet).
- INR/USD FX rate used for tax conversion is a configurable constant (`INR_PER_USD` in
  `src/optimizer.py`) rather than a live rate feed.
- Congestion risk is a transparent rule-based heuristic on available port stats
  (berths, discharge rate, tidal range), not a live AIS/port-call dataset.
- `Global_Freight.xlsx`'s Capesize/container/tanker rates are global benchmarks (not
  specific to the 8 India East Coast routes, and no separate Panamax/Supramax benchmark
  exists in either workbook); they are used as macro-context features that move the
  per-route forecast, not as the forecast target itself.
- The models should be re-trained (`python train_models.py`) as new months of real data
  arrive — both the per-horizon models and their validated accuracy are re-derived from
  scratch each time, not treated as permanent.

---

## 8. Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder (the one containing `app.py`), not from inside `src/` |
| Dashboard shows "No trained forecasting models found" | Run `python train_models.py` first, then refresh the browser |
| `FileNotFoundError: SIH_Data_F.xlsx` | Make sure the workbook is at `data/SIH_Data_F.xlsx` relative to the project root |
| Streamlit opens but port is busy | `streamlit run app.py --server.port 8502` (or any free port) |
| `pip install` fails on a locked-down machine | Try `pip install --user -r requirements.txt` |
| React app shows "Loading Maritime AI…" forever / "Could not reach the backend" | `api.py` isn't running, or isn't reachable at `http://127.0.0.1:5000`. Start it (`python api.py`) and check `curl http://127.0.0.1:5000/api/health`. |
| First request to `/api/executive-recommendation` (or the Recommendation tab) takes 30-60s | Expected on a cold process — `shap` has a slow one-time import/JIT cost. `api.py` imports `shap` eagerly at startup so this happens once during `Loading workbook data...`, not on the first user request; wait for the `Ready.` log line before using the UI. |
| `curl`/browser gets a CORS error hitting `/api/...` | Only relevant if you bypass the Vite proxy (e.g. opening `frontend/dist` directly against a different host). `flask-cors` is enabled for all origins in dev; for a real deployment restrict it and/or serve the built frontend from the same origin as the API. |
| `npm run dev` says port 5173 is in use | Vite's config (`frontend/vite.config.js`) has `strictPort: false`, so it will pick the next free port automatically — check the terminal output for the actual URL. |
| Frontend loads but every section says "Unknown route …" / 400 errors | The API's route IDs (`RT-AF-01`, etc.) come from `data/SIH_Data_F.xlsx`; if you swap in a different workbook with different `Route_ID`s, restart `api.py` so it reloads `/api/meta`. |

---

## 9. Quick one-liner recap

**Streamlit dashboard:**
```bash
pip install -r requirements.txt && python train_models.py && python tests/test_pipeline.py && streamlit run app.py
```

**React web app** (needs the models trained first, then two processes — see section 10):
```bash
pip install -r requirements.txt && python train_models.py
python api.py                              # terminal 1 — Flask API on :5000
cd frontend && npm install && npm run dev  # terminal 2 — Vite dev server, proxies /api to :5000
```

---

## 10. The web app: `api.py` (Flask JSON API) + `frontend/` (React)

This is a second, independent front end for the exact same `src/` pipeline the Streamlit
app uses. Nothing in `src/` was changed to build it — `api.py` is a thin wrapper that
calls the same validated functions (`forecast_direct_route`, `get_market_signal`,
`check_compatibility`, `spot_vs_contract`, `get_executive_recommendation`, …) and returns
their output as JSON instead of rendering it with Streamlit widgets. The React app never
computes a forecast, a signal, or a cost figure itself — every number on screen came from
one of those `src/` functions, over the network, exactly as trained.

### 10.1 Why it exists

Streamlit is great for a single-operator analytical tool but reloads the whole page on
every widget change and is awkward to skin. The React app is a proper single-page app:
instant tab switching, a persistent sidebar with live route/cargo/voyage controls that
apply across every section, a "What If" side panel for sandboxing a scenario without
touching the live dashboard, and full control over the dark "charter terminal" visual
design. It's meant to sit alongside `app.py`, not replace it — same data, same models,
two different audiences (Streamlit for exploring the ML methodology in depth; the React
app for a fast, presentation-ready decision terminal).

### 10.2 Architecture

```
┌─────────────────────────┐        HTTP/JSON, /api/*        ┌───────────────────────────┐
│  frontend/ (React/Vite)  │  ───────────────────────────▶  │  api.py (Flask, port 5000) │
│                           │  ◀───────────────────────────  │                             │
│  MaritimeAI.jsx           │        (Vite dev-server proxy  │  wraps src/data_loader,     │
│  ├─ sidebar (route/cargo/ │         forwards /api/* to     │  src/direct_forecast,       │
│  │  voyages/vessel/port)  │         127.0.0.1:5000 in dev) │  src/market_signal,         │
│  ├─ 10 content sections   │                                 │  src/vessel_port,           │
│  ├─ What-If scenario panel│                                 │  src/optimizer,             │
│  └─ api.js + hooks.js     │                                 │  src/recommendation_engine  │
└─────────────────────────┘                                 └──────────────┬─────────────┘
                                                                             │
                                                              load_all() cached once at
                                                              startup (workbook Excel data);
                                                              models/direct/*.pkl loaded
                                                              per-request by src/direct_forecast
                                                                             │
                                                                             ▼
                                                           data/SIH_Data_F.xlsx,
                                                           data/Global_Freight.xlsx,
                                                           models/direct/*.pkl (48 models)
```

There is no database and no persistent server-side session — every request is
stateless and recomputed from the workbooks + trained models each time (with the
workbook DataFrames cached in a module-level global after the first load, so repeat
requests don't re-read the Excel files).

### 10.3 `api.py` — endpoint reference

All endpoints return JSON. Errors from a bad `route_id`/`vessel`/`port` return
`{"error": "..."}` with HTTP 400; an unexpected server-side exception returns 500 with
the exception message (dev-friendly, not meant for a public deployment as-is).

| Method & path | Query params | Wraps | Returns |
|---|---|---|---|
| `GET /api/health` | — | — | `{status, models_trained}` — used by the frontend's initial connectivity check |
| `GET /api/meta` | — | `data_loader`, `vessel_port.VESSEL_SPECS`, `vessel_port.check_compatibility` | All 8 routes (id, origin, destination, cargo, standard vessel class, distance), all 10 vessel classes (dims), all 22 ports (draft/LOA/beam/berths/discharge/congestion), and the list of fleet companies. Fetched once on load; powers every dropdown in the app. |
| `GET /api/forecast` | `route_id`, `months` (default 6) | `forecasting.build_route_feature_table`, `direct_forecast.forecast_direct_route` | Last 18 months of history + the N-month forecast (with 10th/90th percentile band), current rate, probability the rate rises next month, trailing 6m/12m averages |
| `GET /api/signal` | `route_id`, `months` | `market_signal.get_market_signal` | FIX NOW / WAIT / MONITOR signal, plain-English rationale, current/trailing/forecast rates and trend %, probability of increase |
| `GET /api/all-signals` | `months` | `market_signal.get_all_signals` | The signal above, computed for **all 8 routes** in one call (used by the Market and Route Suggestions tabs) — the slowest endpoint (~8-10s cold, since it re-forecasts every route) |
| `GET /api/vessel-port` | `vessel`, `port` | `vessel_port.check_compatibility` | Pass/fail + which physical constraint (if any) is binding + congestion risk score/level for one vessel-class/port pair |
| `GET /api/port-vessel-matrix` | `port` | `vessel_port.check_compatibility` (looped over all 10 classes) | Compatibility + congestion for every vessel class at one port, in a single call — powers the Ship Suggestions tab |
| `GET /api/cost` | `route_id`, `cargo_qty`, `n_voyages`, `company` (optional) | `optimizer.spot_vs_contract` | Spot-market total vs. Time-Charter total over N voyages, which is cheaper, and by how much |
| `GET /api/recommend-vessel` | `route_id`, `cargo_qty` | `optimizer.recommend_vessel` | Every vessel class ranked by port compatibility then congestion risk then cost, for the route's destination port |
| `GET /api/voyage-plan` | `route_id`, `cargo_qty`, `n_voyages` | `optimizer.plan_multi_voyage_charter` | Month-by-month voyage plan with the COA volume discount applied, each month tagged FAVOURABLE/COSTLIER, total plan cost, cheapest month |
| `GET /api/global-market` | — | `data_loader.load_global_daily_freight` (resampled monthly) | Last 24 months of BDI / Capesize benchmark / bunker price (daily data resampled to monthly averages), plus the labelled market-cycles table and company profiles |
| `GET /api/executive-recommendation` | `route_id`, `cargo_qty`, `n_voyages`, `months` | `recommendation_engine.get_executive_recommendation` | The full consolidated recommendation: forecast, signal, recommended vessel + contract type, contract-type cost comparison, risk alerts, top SHAP forecast drivers, and financial impact framing. **The slowest single-route endpoint** (~7-8s warm, ~50s+ on the very first call of a fresh process) because it runs `explain_forecast`'s SHAP `TreeExplainer` plus several nested forecast calls — see 10.6. |
| `GET /api/scenario` | `route_id`, `cargo_qty`, `n_voyages`, `vessel_class`, `months` | `market_signal.get_market_signal`, `vessel_port.check_compatibility`, `optimizer.spot_vs_contract` | A lighter-weight bundle purpose-built for the **What If** panel: signal + vessel/port compatibility (correctly resolved against the route's *destination* port — see 10.7) + spot-vs-contract cost, all in one round trip, without the ~7s SHAP cost of the full executive recommendation |

`api.py` also preloads `load_all()` and eagerly `import shap` at process startup (before
`app.run()`), so the cold-start cost is paid once when you start the server, not on the
first user request — watch for `Loading workbook data...` then `Ready.` in its console
output before opening the frontend.

### 10.4 `frontend/` — how the React app is put together

- **`api.js`** — one `get(path, params)` helper (wraps `fetch`, builds the query string,
  throws on non-2xx with the API's `{error}` message) and one function per endpoint above
  (`api.meta()`, `api.forecast(routeId, months)`, `api.scenario(...)`, etc.). This is the
  *only* file that knows the actual URL paths.
- **`hooks.js`** — two small hooks used everywhere in `MaritimeAI.jsx`:
  - `useFetch(fetchFn, deps, enabled)` — runs `fetchFn()` whenever `deps` change (and
    `enabled` is true), tracks `{data, loading, error}`, and ignores results that arrive
    after a newer request has already started (a `cancelled` flag, not a real `AbortController`
    — fine for a client-only dev tool, not a hard guarantee).
  - `useDebouncedValue(value, delay)` — delays propagating a changing value (e.g. the cargo-qty
    input, or the whole What-If draft object) by `delay` ms, so dragging the Voyages slider
    doesn't fire a new network request on every intermediate step.
- **`MaritimeAI.jsx`** — everything else, in one file (mirroring the single-file React
  component you supplied): small presentational primitives (`ReadOut`, `SignalBadge`,
  `NavItem`, `ChartFrame`, each with a loading/error state), then the main component,
  which:
  1. Fetches `/api/meta` once on mount and uses it to seed the first selected route,
     vessel class (the route's `standard_vessel_class`), and destination port (matched
     from the route's `destination` string against the port list — see 10.7).
  2. Keeps sidebar state (`routeId`, `cargo`, `voyages`, `vesselClass`, `portName`,
     `companyFilter`) that every section reads from — changing the route or cargo qty in
     the sidebar updates the Dashboard, Cost, and Planner tabs together.
  3. Fires one `useFetch` per data need (forecast, signal, cost, recommend-vessel,
     voyage-plan, all-signals, global-market, vessel-port, port-vessel-matrix, executive
     recommendation, What-If scenario), gating the two expensive ones
     (`/api/all-signals`, `/api/executive-recommendation`) so they don't block anything
     else, and debouncing cargo/voyages/What-If-draft so typing or dragging a slider
     doesn't spam the API.
  4. Renders one of 10 sections based on the active sidebar nav item:

| Section | What it shows | Primary endpoint(s) |
|---|---|---|
| **Dashboard** | Current rate, 6-month forecast, recommended vessel, chance rate rises, a combined historical+forecast chart with a shaded confidence band, and the plain-English signal rationale | `/api/forecast`, `/api/signal` |
| **Forecast** | The same chart larger, plus latest spot rate / forecast @ horizon / probability rate rises | `/api/forecast` |
| **Recommendation** | The full executive recommendation: signal, recommended vessel + contract type, financial impact framing, a 3-way contract cost comparison table, risk alerts, and the top SHAP-based forecast drivers | `/api/executive-recommendation` |
| **Vessel & Port** | Pick any vessel class + any port (independent of the selected route), get pass/fail, the binding violation (or "not listed" reason), congestion level, berths, discharge rate | `/api/vessel-port` |
| **Cost** | Spot-market total vs. Time-Charter total for the current route/cargo/voyages, which is cheaper and by how much, plus the TC rate/day and total days assumed; a fleet-company benchmark dropdown | `/api/cost` |
| **Voyage Planner** | A month-by-month table for N voyages across the forecast horizon (spot rate, COA-discounted rate, cost, FAVOURABLE/COSTLIER tag), total plan cost, cheapest month | `/api/voyage-plan` |
| **Market** | A signal table for all 8 routes at once, FIX NOW/MONITOR/WAIT counts, and 24-month BDI / Capesize benchmark / bunker price charts | `/api/all-signals`, `/api/global-market` |
| **Route Suggestions** | All 8 routes ranked (FIX NOW first, then MONITOR, then WAIT, tie-broken by forecast trend) with a one-line reason and a "Use route" button | `/api/all-signals` |
| **Cargo Categories** | Routes grouped by the commodity they carry (coking coal, steam coal, PCI/anthracite, …), with a "Test scenario" shortcut into the What-If panel | derived from `/api/meta` |
| **Ship Suggestions** | Every vessel class ranked for one selected port (best-fit first), with the specific reason a class is excluded | `/api/port-vessel-matrix` |

A **What If** button (top of the sidebar) opens a floating panel where you can change
route, vessel class, cargo quantity, and voyage count independently of the live dashboard,
see the resulting signal/vessel-fit/cost via `/api/scenario`, and either discard it or
**Apply Scenario** to push those values back into the main sidebar state.

### 10.5 Confidence/accuracy display — deliberately removed from the UI

Per an explicit design decision (not a data limitation), the React app does **not** render
`confidence_pct`, `confidence_label`, or `model_backtest_mape_pct` anywhere, even though
`api.py`'s `/api/executive-recommendation` response still includes them (they're just
unused JSON fields — harmless, and left in so the field is there if a future iteration
wants it back). What *is* still shown is **`probability_increase_next_month_pct`** ("chance
rate rises") — that's a market-direction estimate from the forecast, not a claim about
model accuracy, so it was kept. If you want the accuracy/confidence figures back, they're
one line each in `MaritimeAI.jsx`'s Recommendation section and `api.py`'s
`/api/signal`/`/api/executive-recommendation` handlers.

### 10.6 Performance notes

- **First request after starting `api.py` is slow (~25-50s), everything after is fast.**
  `shap`'s import has a real one-time JIT warm-up cost on this stack; `api.py` pays it
  during startup (`import shap` at module level, before `app.run()`) specifically so the
  *first user* doesn't have to wait ~50s on their first click. Wait for `Ready.` in the
  server console before opening the frontend.
- **`/api/executive-recommendation` is the heaviest single-route call (~7-8s warm)** because
  `get_executive_recommendation` internally calls `forecast_direct_route` three times
  (directly, inside `get_market_signal`, and inside `compute_financial_impact`),
  `spot_vs_contract` and `plan_multi_voyage_charter` (each forecasting again), and
  `explain_forecast`'s SHAP `TreeExplainer` — none of that was changed, since the goal was
  to expose the existing validated functions as-is, not to re-architect them for latency.
  The frontend only calls this endpoint when the Recommendation tab is actually open.
- **`/api/all-signals` takes ~8-10s** because it calls `get_market_signal` (which itself
  calls `forecast_direct_route`) once per route, 8 times, sequentially. It's fetched once
  when the Market or Route Suggestions tab is first opened, not on every keystroke.
- The sidebar's cargo-qty input and voyages slider, and the What-If panel's fields, are
  **debounced 400ms** (`useDebouncedValue` in `hooks.js`) before triggering the cost/
  recommend-vessel/voyage-plan/scenario calls, so dragging the slider doesn't fire a new
  request per pixel.
- `api.py`'s dev server runs with `debug=False` and no auto-reloader — Flask's file-watcher
  otherwise triggers spurious restarts (observed here from unrelated changes inside
  installed packages like `cv2`), which drops in-flight requests. Restart the process
  manually after editing `api.py`.

### 10.7 Two real bugs found and fixed while wiring the frontend to real data

- **Destination-port mismatch in the scenario logic.** The original mocked-data component
  this was built from computed a route's port using the route's *origin*, not its
  *destination* — harmless with fake data, but wrong once wired to `check_compatibility`
  against real ports (a vessel's fit is determined by where it's *unloading*, not where it
  loaded). `api.py`'s `_dest_port_name()` helper correctly parses the destination out of
  `"Hay Point (Aus) -> Paradip (India)"`-style route names and is used by both
  `/api/scenario` and the frontend's own `findPortForRoute()` fallback.
- **Blank incompatibility message for "not listed" vessels.** `check_compatibility` can
  mark a vessel class incompatible for two different reasons: it fails a physical draft/
  LOA/beam check (`violations` is non-empty), *or* it simply isn't on the port's own
  `Compatible_Vessels` list even though it fits physically (`listed_as_compatible=False`,
  `violations=[]`). The UI originally always rendered `violations.join("; ")`, producing a
  message that trailed off into nothing for the second case (e.g. Ultramax at Paradip
  Port). Fixed with an `incompatibilityReason()` helper in `MaritimeAI.jsx` that falls back
  to "not listed by the port as a compatible vessel type" when there's no physical
  violation to report; `api.py` now also returns `listed_as_compatible` from `/api/scenario`
  so this case is distinguishable there too.

### 10.8 Known limitations of the web app specifically

- `api.py` runs Flask's built-in development server (`app.run(...)`), which prints its own
  "do not use in production" warning — that's accurate. For a real deployment, put it
  behind a production WSGI server (gunicorn/waitress) and a reverse proxy, and restrict
  `flask-cors` to your actual frontend origin instead of allowing all origins.
- No authentication, no rate limiting, no request logging beyond Flask's default access
  log — this is a local analytical tool, not a hardened multi-tenant service.
- State is entirely client-side and in-memory; refreshing the browser resets the sidebar
  back to the first route and default cargo/voyage values (nothing is persisted).
- The frontend has no automated test suite of its own (unlike `src/`, which is covered by
  `tests/test_pipeline.py`); it was verified by exercising every one of the 10 sections and
  the What-If panel against the live API in a browser during development.
- `vite.config.js`'s dev proxy hardcodes the API at `http://127.0.0.1:5000`; a production
  build (`npm run build` → static files in `frontend/dist/`) would need an `VITE_API_BASE`
  environment variable pointed at wherever `api.py` is actually deployed (`api.js` already
  reads `import.meta.env.VITE_API_BASE`, defaulting to same-origin `/api/...` if unset).

  ## Author
  Prince Tiwari 
