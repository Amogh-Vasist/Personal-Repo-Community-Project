import pandas as pd
from realtime_engine import run_realtime_spatial_prediction
import streamlit as st

st.set_page_config(page_title="Bengaluru Live Spatial AQI", layout="wide")
st.title("Bengaluru Real-Time Spatial AQI Predictor (15-Min Live Feed)")


@st.cache_data(ttl=900)  # Automatically refreshes every 15 minutes
def get_live_predictions():
  return run_realtime_spatial_prediction()


systems, preds, latest_ts = get_live_predictions()

st.caption(
    f"Last 15-min telemetry sync: **{latest_ts.strftime('%Y-%m-%d %H:%M UTC')}** | Auto-refreshes every 15 minutes"
)

if st.button("Force Refresh Now"):
  st.cache_data.clear()
  st.rerun()

df = pd.DataFrame([
    {
        "Location": sys.name,
        "Status": (
            "Monitored (CPCB/KSPCB)"
            if sys.is_monitored
            else "Predicted (Unmonitored Area)"
        ),
        "PM2.5 (µg/m³)": round(float(preds[i]), 1),
        "lat": sys.lat,
        "lon": sys.lon,
    }
    for i, sys in enumerate(systems)
])

col1, col2 = st.columns([1.2, 1])
with col1:
  st.subheader("Unmonitored Neighborhood Predictions")
  st.dataframe(
      df[df["Status"].str.contains("Unmonitored")].drop(columns=["lat", "lon"]),
      use_container_width=True,
  )

  st.subheader("Live 14 CPCB/KSPCB Reference Stations")
  st.dataframe(
      df[df["Status"].str.contains("Monitored")].drop(columns=["lat", "lon"]),
      use_container_width=True,
  )

with col2:
  st.subheader("Bengaluru Spatial Sensor & Grid Map")
  st.map(df, latitude="lat", longitude="lon")
