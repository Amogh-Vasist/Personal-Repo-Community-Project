import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from aqi_data import aqi_category, aqi_from_pm, aqi_subindices
from realtime_engine import run_realtime_spatial_prediction
from stgnn import explain

st.set_page_config(page_title="Bengaluru Spatial AQI (ST-GNN)", layout="wide")
st.title("Bengaluru Spatio-Temporal GNN: AQI at Unmonitored Areas")

COLORS = {"Good": "#00b050", "Satisfactory": "#92d050", "Moderate": "#ffd966", "Poor": "#ff9900",
          "Very Poor": "#ff0000", "Severe": "#990000", "n/a": "#999999"}


def _token() -> str:
    try:
        return st.secrets["DATA_GOV_API_KEY"]
    except Exception:                                   # no secrets.toml
        return os.environ.get("DATA_GOV_API_KEY", "")


@st.cache_resource(ttl=900, show_spinner="Fetching live data and running the model ...")
def get_state(token: str):
    return run_realtime_spatial_prediction(token)


token = _token()
if not token:
    st.error("Set DATA_GOV_API_KEY (st.secrets or environment): your personal data.gov.in API key.")
    st.stop()
try:
    S = get_state(token)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

systems, win, mean, std, obs = S["systems"], S["win"], S["pred_mean"], S["pred_std"], S["obs"]
mode = S["value_mode"]
n_mon = sum(s.is_monitored for s in systems)
n_fresh = int(sum(S["fresh"][s.index] for s in systems if s.is_monitored))

st.caption(f"Window ends {S['grid'][-1]:%Y-%m-%d %H:%M} UTC | hourly data, refreshed every 15 min | value mode: {mode}")
if st.sidebar.button("Force refresh"):
    st.cache_resource.clear()
    st.rerun()
if n_fresh < 6:
    st.warning(f"Only {n_fresh}/{n_mon} stations reported in the last 3 hours - estimates are low-confidence.")
if np.mean([S["coverage"][s.index] for s in systems if s.is_monitored]) < 0.5:
    st.warning("The 24h history store is still filling (mean station coverage < 50%). "
               "Run `python realtime_engine.py` in the background, or backfill the store.")
for n in S["notes"]:
    st.sidebar.caption(f"Data note: {n}")

st.sidebar.header("Target area")
unmon = [s.index for s in systems if not s.is_monitored]
sel = st.sidebar.selectbox("Unmonitored area", unmon, format_func=lambda i: systems[i].name)

p25, p10 = mean[sel, 2], mean[sel, 3]
aqi = float(aqi_from_pm(p25, p10, mode))
lo = float(aqi_from_pm(max(p25 - std[sel, 2], 0), max(p10 - std[sel, 3], 0), mode))
hi = float(aqi_from_pm(p25 + std[sel, 2], p10 + std[sel, 3], mode))
a25, a10 = aqi_subindices(p25, p10, mode)
out_col = 2 if a25 >= a10 else 3                       # explain the dominant pollutant's head

c1, c2, c3 = st.columns(3)
c1.metric("Target area", systems[sel].name)
c2.metric("Estimated 24h AQI", f"{aqi:.0f}", delta=aqi_category(aqi), delta_color="off")
c3.metric("Stations reporting (last 3h)", f"{n_fresh} / {n_mon}")
st.caption(f"Model spread (MC-dropout) {lo:.0f}-{hi:.0f}. PM2.5 ~{p25:.0f}, PM10 ~{p10:.0f}. "
           "The spread flags model uncertainty; it is not a calibrated confidence interval.")

left, right = st.columns([1.15, 1.0])
with left:
    st.subheader("Network map")
    rows = []
    for s in systems:
        if s.is_monitored and np.isfinite(S["obs_aqi"][s.index]):
            v, kind = float(S["obs_aqi"][s.index]), "Monitored (observed 24h)"
        elif s.is_monitored:
            v, kind = float(aqi_from_pm(mean[s.index, 2], mean[s.index, 3], mode)), "Monitored, no recent data (model estimate)"
        else:
            v, kind = float(aqi_from_pm(mean[s.index, 2], mean[s.index, 3], mode)), "Unmonitored (model estimate)"
        rows.append({"Location": s.name, "lat": s.lat, "lon": s.lon, "Status": kind, "AQI": round(v),
                     "Category": aqi_category(v), "color": COLORS[aqi_category(v)]})
    df = pd.DataFrame(rows)
    st.map(df, latitude="lat", longitude="lon", color="color", size=120)
    st.dataframe(df[["Location", "Status", "AQI", "Category"]], use_container_width=True, hide_index=True)

with right:
    st.subheader(f"Why {systems[sel].name}?")
    ex = explain(S["bundle"]["model"], systems, sel, win, S["edge_index"], S["edge_attr"], out_col)
    st.caption("Integrated-gradients on standardised inputs, for the dominant pollutant "
               f"({'PM2.5' if out_col == 2 else 'PM10'} 24h). Explains the model, not the atmosphere.")
    st.markdown("**1. Which stations' readings mattered**")
    st.bar_chart(pd.Series(ex["station_attribution_pct"]))
    st.markdown("**2. Which inputs mattered**")
    st.bar_chart(pd.Series(ex["feature_attribution_pct"]))
    st.markdown("**3. Which hours mattered**")
    st.bar_chart(pd.Series(ex["temporal_attribution_pct"]))

if os.path.exists("train_report.json"):
    with st.expander("Validation report (from train.py)"):
        st.json(json.load(open("train_report.json")))
