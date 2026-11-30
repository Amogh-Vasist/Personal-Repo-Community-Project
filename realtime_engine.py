from datetime import datetime, timedelta, timezone
import importlib.util
import math
import os
import numpy as np
import requests
from stations_config import get_bengaluru_nodes
import streamlit as st
import torch
import torch.nn.functional as F

_v1_path = os.path.join(os.path.dirname(__file__), "v1.0.py")
_spec = importlib.util.spec_from_file_location("v1_0", _v1_path)
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

STGNNConfig = v1.STGNNConfig
SpatioTemporalAQIGNN = v1.SpatioTemporalAQIGNN
build_spatial_topology = v1.build_spatial_topology

WAQI_TOKEN = st.secrets.get("WAQI_TOKEN", "demo")


def fetch_live_cpcb_kspcb_bengaluru(systems, window_steps: int = 8):
  now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
  now = now.replace(minute=(now.minute // 15) * 15)
  timestamps = [
      now - timedelta(minutes=15 * i) for i in reversed(range(window_steps))
  ]

  N, T = len(systems), len(timestamps)
  static_arr = np.zeros((T, N, 7), dtype=np.float32)
  dynamic_arr = np.zeros((T, N, 4), dtype=np.float32)

  lats = np.array([s.lat for s in systems], dtype=np.float32)
  lons = np.array([s.lon for s in systems], dtype=np.float32)
  norm_lat = (lats - lats.mean()) / (lats.std() + 1e-6)
  norm_lon = (lons - lons.mean()) / (lons.std() + 1e-6)

  # 1. Fetch 15-min Wind & Weather Vectors for all 20 nodes
  meteo_base = "https://open-meteo.com"
  for idx, sys in enumerate(systems):
    w_params = {
        "latitude": sys.lat,
        "longitude": sys.lon,
        "minutely_15": (
            "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
        ),
        "past_minutely_15": window_steps,
        "forecast_minutely_15": 1,
        "wind_speed_unit": "ms",
    }
    try:
      w_data = (
          requests.get(meteo_base, params=w_params, timeout=10)
          .json()
          .get("minutely_15", {})
      )
    except Exception:
      w_data = {}

    temps = w_data.get("temperature_2m", [25.0] * T)[-T:]
    rhs = w_data.get("relative_humidity_2m", [65.0] * T)[-T:]
    wss = w_data.get("wind_speed_10m", [2.0] * T)[-T:]
    wds = w_data.get("wind_direction_10m", [90.0] * T)[-T:]

    while len(temps) < T:
      temps.insert(0, temps if temps else 25.0)
      rhs.insert(0, rhs if rhs else 65.0)
      wss.insert(0, wss if wss else 2.0)
      wds.insert(0, wds if wds else 90.0)

    for t in range(T):
      wd_rad = math.radians(wds[t])
      wind_u = -wss[t] * math.sin(wd_rad)
      wind_v = -wss[t] * math.cos(wd_rad)
      frac_hr = timestamps[t].hour + timestamps[t].minute / 60.0

      static_arr[t, idx] = [
          norm_lat[idx],
          norm_lon[idx],
          wind_u,
          wind_v,
          temps[t],
          rhs[t],
          math.sin(2 * math.pi * frac_hr / 24.0),
      ]

  # 2. Fetch Bengaluru CPCB & KSPCB stations via WAQI /map/bounds (no trailing slash!)
  waqi_host = "https://waqi.info"
  found_stations = []
  api_error_msg = None

  try:
    r = requests.get(
        f"{waqi_host}/map/bounds",
        params={"latlng": "12.70,77.40,13.20,77.85", "token": WAQI_TOKEN},
        timeout=12,
    )
    if r.status_code == 200 and r.text.strip():
      data = r.json()
      if data.get("status") == "ok":
        found_stations = data.get("data", [])
      else:
        api_error_msg = str(data.get("data"))
    else:
      api_error_msg = f"HTTP {r.status_code}: {r.text[:120]}"
  except Exception as e:
    api_error_msg = str(e)

  # 3. Match discovered WAQI stations by GPS proximity (< 3.5 km) & pull @uid feed
  for idx, sys in enumerate(systems):
    if not sys.is_monitored:
      continue

    best_uid = None
    best_aqi = 0.0
    best_dist_km = 3.5

    for st_item in found_stations:
      try:
        st_lat = float(st_item.get("lat", 0.0))
        st_lon = float(st_item.get("lon", 0.0))
      except (ValueError, TypeError):
        continue

      dist_km = math.hypot(st_lat - sys.lat, st_lon - sys.lon) * 111.0
      if dist_km < best_dist_km:
        best_dist_km = dist_km
        best_uid = st_item.get("uid")
        try:
          best_aqi = float(st_item.get("aqi", 0.0))
        except (ValueError, TypeError):
          best_aqi = 0.0

    if best_uid is not None:
      if best_aqi > 0:
        dynamic_arr[:, idx, 0] = best_aqi

      try:
        f_resp = requests.get(
            f"{waqi_host}/feed/@{best_uid}/",
            params={"token": WAQI_TOKEN},
            timeout=8,
        )
        if f_resp.status_code == 200 and f_resp.text.strip():
          feed = f_resp.json()
          if feed.get("status") == "ok":
            iaqi = feed.get("data", {}).get("iaqi", {})
            pm25 = float(iaqi.get("pm25", {}).get("v", best_aqi))
            pm10 = float(iaqi.get("pm10", {}).get("v", 0.0))
            no2 = float(iaqi.get("no2", {}).get("v", 0.0))
            so2 = float(iaqi.get("so2", {}).get("v", 0.0))

            dynamic_arr[:, idx, 0] = pm25
            dynamic_arr[:, idx, 1] = pm10
            dynamic_arr[:, idx, 2] = no2
            dynamic_arr[:, idx, 3] = so2
      except Exception:
        pass

  obs_mask = torch.tensor(
      [[1.0 if s.is_monitored else 0.0] for s in systems], dtype=torch.float32
  )
  for idx, sys in enumerate(systems):
    if sys.is_monitored and dynamic_arr[:, idx, :].sum() == 0:
      obs_mask[idx, 0] = 0.0

  if obs_mask.sum().item() == 0 and api_error_msg:
    st.error(f"WAQI API Diagnostic: `{api_error_msg}`")

  static_seq = torch.tensor(np.transpose(static_arr, (1, 0, 2)))
  dynamic_seq = torch.tensor(np.transpose(dynamic_arr, (1, 0, 2)))

  static_names = [
      "Norm_Lat",
      "Norm_Lon",
      "Wind_U",
      "Wind_V",
      "Temp_C",
      "Humidity_Pct",
      "Hour_Sin",
  ]
  dynamic_names = ["PM2.5", "PM10", "NO2", "SO2"]

  return (
      systems,
      static_seq,
      dynamic_seq,
      obs_mask,
      timestamps[-1],
      static_names,
      dynamic_names,
  )


def run_realtime_spatial_prediction():
  torch.manual_seed(42)
  systems = get_bengaluru_nodes()
  edge_index, base_edge_attr = build_spatial_topology(
      systems, k_neighbors=5, max_dist_km=35.0
  )
  (
      systems,
      static_seq,
      dynamic_seq,
      obs_mask,
      latest_ts,
      static_names,
      dynamic_names,
  ) = fetch_live_cpcb_kspcb_bengaluru(systems)

  latest_pm25 = dynamic_seq[:, -1, 0]
  latest_pm10 = dynamic_seq[:, -1, 1]
  target_aqi = torch.maximum(latest_pm25, latest_pm10).unsqueeze(-1)

  cfg = STGNNConfig(
      static_dim=len(static_names), dynamic_dim=len(dynamic_names)
  )
  model = SpatioTemporalAQIGNN(cfg)
  optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

  if int(obs_mask.sum().item()) >= 3:
    model.train()
    for _ in range(60):
      keep_mask = ((torch.rand_like(obs_mask) > 0.33).float()) * obs_mask
      if keep_mask.sum() == 0:
        keep_mask = obs_mask.clone()
      eval_mask = (obs_mask - keep_mask).bool().squeeze(-1)
      if eval_mask.sum() == 0:
        continue

      preds = model(
          static_seq, dynamic_seq, keep_mask, edge_index, base_edge_attr
      )
      loss = F.smooth_l1_loss(preds[eval_mask], target_aqi[eval_mask])
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()

  model.eval()
  with torch.no_grad():
    all_preds = model(
        static_seq, dynamic_seq, obs_mask, edge_index, base_edge_attr
    ).clamp(min=0.0)

  return {
      "model": model,
      "systems": systems,
      "edge_index": edge_index,
      "base_edge_attr": base_edge_attr,
      "static_seq": static_seq,
      "dynamic_seq": dynamic_seq,
      "obs_mask": obs_mask,
      "target_aqi": target_aqi,
      "all_preds": all_preds,
      "latest_ts": latest_ts,
      "static_names": static_names,
      "dynamic_names": dynamic_names,
  }
