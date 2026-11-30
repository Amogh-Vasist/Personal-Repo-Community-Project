from datetime import datetime, timedelta, timezone
import math
from model_core import STGNNConfig, SpatioTemporalAQIGNN, build_spatial_topology
import numpy as np
import requests
from stations_config import get_bengaluru_nodes
import torch
import torch.nn.functional as F

OPENAQ_API_KEY = "YOUR_OPENAQ_V3_KEY"  # Free key from explore.openaq.org


def fetch_live_openaq_bengaluru(
    systems, window_steps=8
):  # 8 steps x 15 min = last 2 hours
  """Fetches the last 2 hours of 15-min readings for all 14 Bengaluru stations."""
  headers = {"X-API-Key": OPENAQ_API_KEY}
  # Bounding box covering all of Bengaluru
  url = "https://openaq.org"
  locations = requests.get(url, headers=headers, timeout=15).json().get("results", [])

  # Create time grid for the last `window_steps` 15-min intervals
  now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
  now = now.replace(minute=(now.minute // 15) * 15)
  timestamps = [
      now - timedelta(minutes=15 * i) for i in reversed(range(window_steps))
  ]

  N, T = len(systems), len(timestamps)
  static_arr = np.zeros((T, N, 7), dtype=np.float32)
  dynamic_arr = np.zeros((T, N, 4), dtype=np.float32)

  # 1. Fetch 15-min Weather (Temp, RH, Wind U/V, Pressure) for every node (monitored + unmonitored)
  for idx, sys in enumerate(systems):
    w_url = (
        f"https://open-meteo.com{sys.lat}&longitude={sys.lon}"
        "&minutely_15=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure"
        "&past_minutely_15=8&forecast_minutely_15=1&wind_speed_unit=ms"
    )
    w_data = requests.get(w_url, timeout=10).json().get("minutely_15", {})
    temps = w_data.get("temperature_2m", [25.0] * T)[-T:]
    rhs = w_data.get("relative_humidity_2m", [65.0] * T)[-T:]
    wss = w_data.get("wind_speed_10m", [2.0] * T)[-T:]
    wds = w_data.get("wind_direction_10m", [90.0] * T)[-T:]
    press = w_data.get("surface_pressure", [910.0] * T)[-T:]

    for t in range(T):
      wd_rad = math.radians(wds[t])
      wind_u = -wss[t] * math.sin(wd_rad)  # Index 2 (required by your code)
      wind_v = -wss[t] * math.cos(wd_rad)  # Index 3 (required by your code)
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

  # 2. Match nearest OpenAQ CPCB/KSPCB sensor feed to each of the 14 monitored nodes
  param_map = {"pm25": 0, "pm10": 1, "no2": 2, "so2": 3}
  for idx, sys in enumerate(systems):
    if not sys.is_monitored:
      continue

    # Find closest OpenAQ station within 2 km
    best_loc = None
    best_dist = 2.0
    for loc in locations:
      coords = loc.get("coordinates", {})
      dist = math.hypot(
          coords.get("latitude", 0) - sys.lat,
          coords.get("longitude", 0) - sys.lon,
      ) * 111.0
      if dist < best_dist:
        best_dist = dist
        best_loc = loc

    if best_loc:
      for sensor in best_loc.get("sensors", []):
        p_name = sensor.get("parameter", {}).get("name")
        if p_name in param_map:
          val = sensor.get("latest", {}).get("value")
          if val is not None:
            # Fill window with latest live reading (and update dynamically each 15-min cycle)
            dynamic_arr[:, idx, param_map[p_name]] = float(val) / 100.0

  # Transpose to (N, T, F)
  static_seq = torch.tensor(np.transpose(static_arr, (1, 0, 2)))
  dynamic_seq = torch.tensor(np.transpose(dynamic_arr, (1, 0, 2)))
  obs_mask = torch.tensor(
      [[1.0 if s.is_monitored else 0.0] for s in systems], dtype=torch.float32
  )

  return systems, static_seq, dynamic_seq, obs_mask, timestamps[-1]
