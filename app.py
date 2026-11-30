import importlib.util
import os
import pandas as pd
from realtime_engine import run_realtime_spatial_prediction
import streamlit as st

_v1_path = os.path.join(os.path.dirname(__file__), "v1.0.py")
_spec = importlib.util.spec_from_file_location("v1_0", _v1_path)
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

explain_node_prediction = v1.explain_node_prediction
aqi_category = v1.aqi_category


st.set_page_config(page_title="Bengaluru Live Spatial AQI + XAI", layout="wide")
st.title(
    "Bengaluru Real-Time Spatio-Temporal GNN & Explainable AI (15-Min Live Feed)"
)


@st.cache_resource(ttl=900)  # Automatically refreshes every 15 minutes
def get_live_state():
  return run_realtime_spatial_prediction()



state = get_live_state()
model = state["model"]
systems = state["systems"]
obs_mask = state["obs_mask"]
latest_ts = state["latest_ts"]

st.caption(
    f"Last 15-min CPCB/KSPCB & Weather sync: **{latest_ts.strftime('%Y-%m-%d %H:%M UTC')}** | Auto-refreshes every 15 minutes"
)

if st.sidebar.button("Force Refresh Live Data"):
  st.cache_resource.clear()
  st.rerun()


st.sidebar.header("Target Area Controls")
unmonitored_indices = [s.index for s in systems if not s.is_monitored]
selected_idx = st.sidebar.selectbox(
    "Select Unmonitored Area to Predict & Explain",
    options=unmonitored_indices,
    format_func=lambda idx: systems[idx].name,
)

# Run Explainable AI Attribution from v1.0.py for the selected unmonitored neighborhood
explanation = explain_node_prediction(
    model,
    systems,
    selected_idx,
    state["static_seq"],
    state["dynamic_seq"],
    obs_mask,
    state["edge_index"],
    state["base_edge_attr"],
    state["static_names"],
    state["dynamic_names"],
)

pred_val = explanation["predicted_aqi"]
active_stations = int(obs_mask.sum().item())

c1, c2, c3 = st.columns(3)
c1.metric("Target Unmonitored Area", explanation["target_name"])
c2.metric("Predicted Live AQI", f"{pred_val}", delta=aqi_category(pred_val))
c3.metric("Active Live Stations", f"{active_stations} / 14 Reporting")

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
  st.subheader("Spatial Network Map (14 CPCB/KSPCB + Predicted Areas)")
  map_rows = []
  for s in systems:
    is_live = s.is_monitored and float(obs_mask[s.index, 0].item()) > 0.5
    if is_live:
      aqi_val = float(state["target_aqi"][s.index, 0].item())
      sys_type = "Monitored AQMS (Live)"
    elif s.is_monitored:
      aqi_val = float(state["all_preds"][s.index, 0].item())
      sys_type = "Monitored AQMS (Offline -> GNN Predicted)"
    else:
      aqi_val = float(state["all_preds"][s.index, 0].item())
      sys_type = "Predicted (Unmonitored Area)"

    map_rows.append({
        "Location": s.name,
        "lat": s.lat,
        "lon": s.lon,
        "Status": sys_type,
        "AQI": round(aqi_val, 1),
        "Category": aqi_category(aqi_val),
    })

  map_df = pd.DataFrame(map_rows)
  st.map(map_df, latitude="lat", longitude="lon", size=120)
  st.dataframe(
      map_df[["Location", "Status", "AQI", "Category"]],
      use_container_width=True,
      hide_index=True,
  )

with right_col:
  st.subheader(
      f"Explainable AI (Why {explanation['target_name']} = {pred_val} AQI?)"
  )
  st.markdown(
      "**1. Spatial Attribution (Which CPCB/KSPCB Station Drove This?)**"
  )
  st.bar_chart(pd.Series(explanation["station_attribution_pct"]))

  st.markdown(
      "**2. Feature Attribution (Which Weather / Pollutant Mattered Most?)**"
  )
  st.bar_chart(pd.Series(explanation["feature_attribution_pct"]))

  st.markdown("**3. Temporal Attribution (Which 15-Min Step Mattered Most?)**")
  st.bar_chart(pd.Series(explanation["temporal_attribution_pct"]))
