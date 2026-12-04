"""
realtime_engine.py - INFERENCE ONLY. Loads weights trained by train.py; never trains.

  python realtime_engine.py        # collector loop: polls the live feed every 30 min into the store
                                   # (needs env DATA_GOV_API_KEY). Run it in the background / cron so the
                                   # 24h history window fills with real readings.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch

from aqi_data import PollutantScaler, aqi_from_pm, build_window
from cpcb_source import fetch_live_cpcb
from data_sources import fetch_weather, panel_from_store, update_store
from stations_config import CPCB_STATION_NAMES, get_bengaluru_nodes
from stgnn import STGNN, STGNNConfig, graph_tensors, predict, to_torch

MODEL_PATH = os.environ.get("STGNN_MODEL", "st_gnn_aqi.pt")
STORE_PATH = os.environ.get("STGNN_STORE", "live_store.csv")


def load_bundle(path: str = MODEL_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run `python train.py --history <csv>` first.")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = STGNN(STGNNConfig(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()
    return {"model": model, "in_scaler": PollutantScaler.from_state(ck["in_scaler"]),
            "tgt_scaler": PollutantScaler.from_state(ck["tgt_scaler"]), "elev_mean": ck["elev_mean"],
            "elev_std": ck["elev_std"], "window": ck["window"], "max_dist_km": ck["max_dist_km"],
            "value_mode": ck["value_mode"]}


def run_realtime_spatial_prediction(token: str, mc_samples: int = 24) -> dict:
    systems = get_bengaluru_nodes()
    b = load_bundle()
    edge_index, edge_attr = graph_tensors(systems, b["max_dist_km"])
    T = b["window"]
    grid = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=T, freq="h")

    obs, notes = fetch_live_cpcb(systems, token, CPCB_STATION_NAMES)
    if len(obs):
        update_store(STORE_PATH, obs)
    pol_raw = panel_from_store(STORE_PATH, grid, len(systems))

    try:
        wx = fetch_weather(systems, grid, archive=False)
    except Exception as e:                          # noqa: BLE001
        wx = np.full((T, len(systems), 5), np.nan, np.float32)
        notes.append(f"weather unavailable ({e}) - using climatological defaults, expect lower accuracy")
    if np.isnan(wx).all():
        notes.append("weather is entirely missing - predictions rely on pollutant data only")

    elev = np.array([s.elevation_m for s in systems], np.float32)
    elev_z = (elev - b["elev_mean"]) / b["elev_std"]
    win = to_torch(build_window(pol_raw, wx, list(grid), elev_z, b["in_scaler"], b["tgt_scaler"]))
    mean, std = predict(b["model"], win, edge_index, edge_attr, b["tgt_scaler"], mc_samples)

    obs24 = win["tgt_raw"]                                           # observed now / 24h means (NaN if absent)
    fresh = np.isfinite(pol_raw[-3:, :, 0]).any(0) | np.isfinite(pol_raw[-3:, :, 1]).any(0)
    coverage = np.isfinite(pol_raw[:, :, 0]).mean(0)
    return {"systems": systems, "bundle": b, "grid": grid, "win": win, "edge_index": edge_index,
            "edge_attr": edge_attr, "pred_mean": mean, "pred_std": std, "obs": obs24, "fresh": fresh,
            "coverage": coverage, "notes": notes, "value_mode": b["value_mode"],
            "obs_aqi": aqi_from_pm(obs24[:, 2], obs24[:, 3], b["value_mode"])}


if __name__ == "__main__":
    tok = os.environ["DATA_GOV_API_KEY"]
    nodes = get_bengaluru_nodes()
    while True:
        df, nts = fetch_live_cpcb(nodes, tok, CPCB_STATION_NAMES)
        if len(df):
            update_store(STORE_PATH, df)
        print(pd.Timestamp.now(tz="UTC"), f"stored {len(df)} readings", *nts, sep="\n  ")
        time.sleep(1800)
