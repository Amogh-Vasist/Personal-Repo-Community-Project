from datetime import datetime, timedelta, timezone
import math
from model_core import STGNNConfig, SpatioTemporalAQIGNN, build_spatial_topology
import numpy as np
import requests
from stations_config import get_bengaluru_nodes
import streamlit as st
import torch
import torch.nn.functional as F

# Read OpenAQ v3 API key securely from Streamlit Cloud Secrets
OPENAQ_API_KEY = st.secrets["OPENAQ_API_KEY"]


def fetch_live_openaq_bengaluru(systems, window_steps: int = 8):
  """
    Fetches the last `window_steps` (8 x 15 min = 2 hours) of:
      1. Live 15-min weather (Temp, RH, Wind U/V, Pressure) via Open-Meteo for all nodes.
      2. Live CPCB/KSPCB pollutants (PM2.5, PM10, NO2, SO2) via OpenAQ v3 for the 14 stations.
    """
  headers = {"X-API-Key": OPENAQ_API_KEY}
  openaq_base = "https://openaq.org"
  openaq_params = {
      "bbox": "77.45,12.75,77.80,13.15",
      "limit": 100,
  }

  try:
    locations = (
        requests.get(
            openaq_base, headers=headers, params=openaq_params, timeout=15
        )
        .json()
        .get("results", [])
    )
  except Exception:
    locations = []

  # Build 15-minute aligned UTC time grid
  now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
  now = now.replace(minute=(now.minute // 15) * 15)
  timestamps = [
      now - timedelta(minutes=15 * i) for i in reversed(range(window_steps))
  ]

  N, T = len(systems), len(timestamps)
  static_arr = np.zeros((T, N, 7), dtype=np.float32)
  dynamic_arr = np.zeros((T, N, 4), dtype=np.float32)

  # 1. Fetch 15-min Weather for every node (both monitored stations and unmonitored neighborhoods)
  meteo_base = "https://api.open-meteo.com/v1/forecast"
  for idx, sys in enumerate(systems):
    meteo_params = {
        "latitude": sys.lat,
        "longitude": sys.lon,
        "minutely_15": (
            "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure"
        ),
        "past_minutely_15": window_steps,
        "forecast_minutely_15": 1,
        "wind_speed_unit": "ms",
    }
    try:
      w_data = (
          requests.get(meteo_base, params=meteo_params, timeout=10)
          .json()
          .get("minutely_15", {})
      )
    except Exception:
      w_data = {}

    temps = w_data.get("temperature_2m", [25.0] * T)[-T:]
    rhs = w_data.get("relative_humidity_2m", [65.0] * T)[-T:]
    wss = w_data.get("wind_speed_10m", [2.0] * T)[-T:]
    wds = w_data.get("wind_direction_10m", [90.0] * T)[-T:]
    press = w_data.get("surface_pressure", [910.0] * T)[-T:]

    # Pad if API returns fewer steps than requested
    while len(temps) < T:
      temps.insert(0, temps[0] if temps else 25.0)
      rhs.insert(0, rhs[0] if rhs else 65.0)
      wss.insert(0, wss[0] if wss else 2.0)
      wds.insert(0, wds[0] if wds else 90.0)
      press.insert(0, press[0] if press else 910.0)

    for t in range(T):
      wd_rad = math.radians(wds[t])
      wind_u = -wss[t] * math.sin(
          wd_rad
      )  # Index 2 (required by compute_wind_aligned_edges)
      wind_v = -wss[t] * math.cos(
          wd_rad
      )  # Index 3 (required by compute_wind_aligned_edges)
      frac_hr = timestamps[t].hour + timestamps[t].minute / 60.0

      static_arr[t, idx] = [
          (temps[t] - 25.0) / 10.0,
          rhs[t] / 100.0,
          wind_u,
          wind_v,
          (press[t] - 910.0) / 20.0,
          math.sin(2 * math.pi * frac_hr / 24.0),
          math.cos(2 * math.pi * frac_hr / 24.0),
      ]

  # 2. Match nearest OpenAQ CPCB/KSPCB sensor feed to each of the 14 monitored stations
  param_map = {"pm25": 0, "pm10": 1, "no2": 2, "so2": 3}
  for idx, sys in enumerate(systems):
    if not sys.is_monitored:
      continue

    best_loc = None
    best_dist_km = 2.5
    for loc in locations:
      coords = loc.get("coordinates", {})
      dist_km = (
          math.hypot(
              coords.get("latitude", 0.0) - sys.lat,
              coords.get("longitude", 0.0) - sys.lon,
          )
          * 111.0
      )
      if dist_km < best_dist_km:
        best_dist_km = dist_km
        best_loc = loc

    if best_loc:
      for sensor in best_loc.get("sensors", []):
        p_name = sensor.get("parameter", {}).get("name")
        if p_name in param_map:
          val = sensor.get("latest", {}).get("value")
          if val is not None and float(val) >= 0:
            dynamic_arr[:, idx, param_map[p_name]] = float(val) / 100.0

  # 3. Build observation mask & automatically exclude temporarily offline stations
  obs_mask = torch.tensor(
      [[1.0 if s.is_monitored else 0.0] for s in systems], dtype=torch.float32
  )
  for idx, sys in enumerate(systems):
    if sys.is_monitored and dynamic_arr[:, idx, :].sum() == 0:
      obs_mask[idx, 0] = 0.0

  # Transpose arrays from (T, N, F) to (N, T, F) for SpatioTemporalAQIGNN
  static_seq = torch.tensor(np.transpose(static_arr, (1, 0, 2)))
  dynamic_seq = torch.tensor(np.transpose(dynamic_arr, (1, 0, 2)))

  return systems, static_seq, dynamic_seq, obs_mask, timestamps[-1]


def run_realtime_spatial_prediction():
  """
    1. Builds Bengaluru's spatial sensor + unmonitored neighborhood graph.
    2. Pulls live 15-min CPCB/KSPCB + Open-Meteo data.
    3. Self-calibrates the Edge-Conditioned MPNN by masking subsets of active stations.
    4. Predicts live PM2.5 concentrations in unmonitored neighborhoods.
    """
  torch.manual_seed(42)

  systems = get_bengaluru_nodes()
  edge_index, base_edge_attr = build_spatial_topology(
      systems, k_neighbors=5, max_dist_km=35.0
  )
  systems, static_seq, dynamic_seq, obs_mask, latest_ts = (
      fetch_live_openaq_bengaluru(systems)
  )

  # Fallback guard in case all stations are temporarily unreachable
  active_count = int(obs_mask.sum().item())
  if active_count < 2:
    return systems, np.zeros(len(systems), dtype=np.float32), latest_ts

  # Ground-truth live PM2.5 at active stations (scaled by 100.0)
  target_pm25 = dynamic_seq[:, -1, 0:1]

  model = SpatioTemporalAQIGNN(STGNNConfig())
  optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

  # Self-supervised live spatial calibration (~1.5 seconds on CPU)
  model.train()
  for _ in range(60):
    drop_mask = obs_mask * (torch.rand_like(obs_mask) > 0.30).float()
    if drop_mask.sum() < 2:
      continue
    pred = model(static_seq, dynamic_seq, drop_mask, edge_index, base_edge_attr)
    loss = F.mse_loss(pred[obs_mask.bool()], target_pm25[obs_mask.bool()])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  # Inference with all active CPCB/KSPCB stations visible
  model.eval()
  with torch.no_grad():
    final_preds = (
        model(static_seq, dynamic_seq, obs_mask, edge_index, base_edge_attr)
        .squeeze(-1)
        .numpy()
        * 100.0
    )

  # Clamp negative predictions to 0.0 µg/m³
  final_preds = np.clip(final_preds, 0.0, None)
  return systems, final_preds, latest_ts
