"""
train.py - OFFLINE training + honest evaluation (the old app retrained from scratch on a single
snapshot every 15 minutes; training now happens here, once, on history).

Input CSV (long format, hourly or finer; one row per station/time):
    timestamp, station, pm25, pm10, no2, so2          (ug/m3; no2/so2 optional)
  `station` must equal a name in stations_config.py (or give `station_idx`).
  Timestamps: tz-aware, or naive in --tz (default UTC; CPCB exports are usually IST -> --tz Asia/Kolkata).

Usage:
    python train.py --history station_history.csv --out st_gnn_aqi.pt
    python train.py --history station_history.csv --loso-cv      # slow; THE test for unmonitored areas
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from aqi_data import (PollutantScaler, aqi_from_pm, build_window, dist_matrix, idw_predict, mean_predict,
                      target_raw, VALUE_MODE)
from data_sources import fetch_weather
from stations_config import MAX_DIST_KM, get_bengaluru_nodes
from stgnn import STGNN, STGNNConfig, graph_tensors

CONTEXT_COLS = ["pm25", "pm10", "no2", "so2"]


# --------------------------------------------------------------------------- data
def load_history(csv_path: str, systems, tz: str = "UTC"):
    df = pd.read_csv(csv_path)
    ts = pd.to_datetime(df["timestamp"])
    ts = ts.dt.tz_localize(tz) if ts.dt.tz is None else ts
    df["hour"] = ts.dt.tz_convert("UTC").dt.floor("h")
    if "station_idx" not in df:
        df["station_idx"] = df["station"].map({s.name: s.index for s in systems})
        unknown = sorted(df.loc[df["station_idx"].isna(), "station"].astype(str).unique())
        if unknown:
            print("WARNING - unknown station names ignored:", unknown)
        df = df.dropna(subset=["station_idx"])
    df["station_idx"] = df["station_idx"].astype(int)
    for c in CONTEXT_COLS:
        if c not in df:
            df[c] = np.nan
        df.loc[(df[c] < 0) | (df[c] > 2000), c] = np.nan        # basic QC; add flatline/spike filters too
    grid = pd.date_range(df["hour"].min(), df["hour"].max(), freq="h")
    g = df.groupby(["hour", "station_idx"])[CONTEXT_COLS].mean().reset_index()
    pol = np.full((len(grid), len(systems), 4), np.nan, np.float32)
    pol[grid.get_indexer(g["hour"]), g["station_idx"].to_numpy()] = g[CONTEXT_COLS].to_numpy(np.float32)
    return grid, pol


def build_split(ends, pol, wx, grid, elev_z, in_sc, tgt_sc, T):
    ws = [build_window(pol[e - T + 1:e + 1], wx[e - T + 1:e + 1], list(grid[e - T + 1:e + 1]), elev_z, in_sc, tgt_sc)
          for e in ends]
    out = {k: torch.from_numpy(np.stack([w[k] for w in ws])).float()
           for k in ("exo", "wind", "pol", "pol_mask", "target", "target_mask")}
    out["tgt_raw"] = np.stack([w["tgt_raw"] for w in ws])
    return out


def prepare(pol, wx, grid, systems, T=24, stride=3):
    """Chronological 70/15/15 split with a T-hour gap so windows never overlap across splits;
    scalers and elevation stats are fitted on the training period only."""
    Ttot = len(grid)
    a, b = int(0.70 * Ttot), int(0.85 * Ttot)
    ends = {"train": range(T - 1, a, stride),
            "val": range(a + T, b, stride), "test": range(b + T, Ttot, stride)}
    for k, r in ends.items():
        if len(r) < 10:
            raise ValueError(f"Not enough history for the '{k}' split ({len(r)} windows) - need months of hourly data.")
    mon = np.array([s.is_monitored for s in systems])
    elev = np.array([s.elevation_m for s in systems], np.float32)
    elev_mean, elev_std = float(elev[mon].mean()), float(max(elev[mon].std(), 1.0))
    elev_z = (elev - elev_mean) / elev_std
    in_sc = PollutantScaler().fit(pol[:a + 1])
    tgt_sc = PollutantScaler().fit(np.stack([target_raw(pol[e - T + 1:e + 1]) for e in ends["train"]]))
    d = {k: build_split(list(r), pol, wx, grid, elev_z, in_sc, tgt_sc, T) for k, r in ends.items()}
    d.update(in_sc=in_sc, tgt_sc=tgt_sc, elev_mean=elev_mean, elev_std=elev_std)
    return d


# --------------------------------------------------------------------------- training
def sample_hide(pol_mask, monitored, exclude, gen):
    """Per window hide 1..40% of the stations that have data (always leaving >= 3 visible)."""
    B, N = pol_mask.shape[:2]
    avail = (pol_mask.amax(dim=(2, 3)) > 0) & monitored[None, :]
    if exclude is not None:
        avail[:, exclude] = False
    hide = torch.zeros(B, N, dtype=torch.bool)
    for b in range(B):
        idx = torch.nonzero(avail[b]).flatten()
        n = len(idx)
        if n < 4:
            continue
        h = min(int(torch.randint(1, max(2, int(0.4 * n) + 1), (1,), generator=gen)), n - 3)
        hide[b, idx[torch.randperm(n, generator=gen)[:h]]] = True
    return hide


def _metrics(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 3:
        return {"n": int(ok.sum())}
    y, p = y[ok], p[ok]
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"n": int(ok.sum()), "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan")}


@torch.no_grad()
def eval_split(model, data, edge_index, edge_attr, tgt_sc, D, monitored, stations, exclude=None, bs=128):
    """Leave-one-station-out on every window: hide station s alone, predict it from the others.
    Compared with IDW and 'mean of other stations' using the same information."""
    model.eval()
    W, N = data["exo"].shape[:2]
    Y, P, I, M = [], [], [], []
    for s in stations:
        out = []
        for i in range(0, W, bs):
            sl = slice(i, i + bs)
            pm = data["pol_mask"][sl].clone()
            pm[:, s] = 0
            if exclude is not None:
                pm[:, exclude] = 0
            out.append(model(data["exo"][sl], data["pol"][sl], pm, data["wind"][sl], edge_index, edge_attr)[:, s].numpy())
        P.append(tgt_sc.inverse(np.concatenate(out)))
        Y.append(data["tgt_raw"][:, s])
        raw = data["tgt_raw"].copy()
        if exclude is not None:
            raw[:, exclude] = np.nan
        I.append(np.stack([idw_predict(D, raw[w], monitored, s) for w in range(W)]))
        M.append(np.stack([mean_predict(raw[w], monitored, s) for w in range(W)]))
    Y, P, I, M = (np.concatenate(a) for a in (Y, P, I, M))
    res = {}
    for name, pred in (("model", P), ("idw", I), ("mean", M)):
        res[name] = {"PM2.5 24h": _metrics(Y[:, 2], pred[:, 2]), "PM10 24h": _metrics(Y[:, 3], pred[:, 3]),
                     "AQI": _metrics(aqi_from_pm(Y[:, 2], Y[:, 3]), aqi_from_pm(pred[:, 2], pred[:, 3]))}
    return res


def train(cfg, tr, va, edge_index, edge_attr, tgt_sc, D, monitored, exclude=None, epochs=40, bs=32,
          lr=2e-3, wd=1e-3, patience=8, seed=0, verbose=True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = STGNN(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mon_t = torch.from_numpy(monitored)
    val_stations = [int(i) for i in np.flatnonzero(monitored) if i != exclude]
    best, best_state, bad, W = float("inf"), copy.deepcopy(model.state_dict()), 0, tr["exo"].shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(W, generator=gen)
        tot, nb = 0.0, 0
        for i in range(0, W, bs):
            ix = perm[i:i + bs]
            pm = tr["pol_mask"][ix]
            hide = sample_hide(pm, mon_t, exclude, gen)
            pm_in = pm.clone()
            pm_in[hide] = 0
            if exclude is not None:
                pm_in[:, exclude] = 0                          # LOSO-CV: this station is never seen
            lm = tr["target_mask"][ix] * hide.unsqueeze(-1).float()   # loss ONLY on hidden stations
            if lm.sum() == 0:
                continue
            pred = model(tr["exo"][ix], tr["pol"][ix], pm_in, tr["wind"][ix], edge_index, edge_attr)
            loss = (F.smooth_l1_loss(pred, tr["target"][ix], reduction="none") * lm).sum() / lm.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        sched.step()
        score = eval_split(model, va, edge_index, edge_attr, tgt_sc, D, monitored, val_stations, exclude)["model"]["AQI"].get("MAE", float("inf"))
        if verbose and (ep == 1 or ep % 5 == 0):
            print(f"  epoch {ep:02d} | train loss {tot / max(nb, 1):.4f} | val AQI MAE (hidden station) {score:.2f}")
        if score < best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True)
    ap.add_argument("--tz", default="UTC")
    ap.add_argument("--out", default="st_gnn_aqi.pt")
    ap.add_argument("--report", default="train_report.json")
    ap.add_argument("--weather-cache", default="weather_cache.npz")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--loso-cv", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)

    systems = get_bengaluru_nodes()
    grid, pol = load_history(args.history, systems, args.tz)
    print(f"history: {len(grid)} hourly steps, {grid[0]} -> {grid[-1]}")
    cov = np.isfinite(pol[:, :, 0]).mean(0)
    for s in systems:
        if s.is_monitored:
            print(f"  coverage {s.name:<34s} {100 * cov[s.index]:5.1f}%")

    if os.path.exists(args.weather_cache) and len(np.load(args.weather_cache)["grid"]) == len(grid):
        wx = np.load(args.weather_cache)["wx"]
    else:
        print("downloading ERA5 weather from Open-Meteo ...")
        wx = fetch_weather(systems, grid, archive=True)
        np.savez(args.weather_cache, wx=wx, grid=grid.asi8)
    print(f"weather NaN fraction: {np.isnan(wx).mean():.3f}")

    d = prepare(pol, wx, grid, systems, args.window, args.stride)
    edge_index, edge_attr = graph_tensors(systems, MAX_DIST_KM)
    D, monitored = dist_matrix(systems), np.array([s.is_monitored for s in systems])
    cfg = STGNNConfig()
    report = {"value_mode": VALUE_MODE, "window": args.window}

    if args.loso_cv:
        report["loso_cv"] = {}
        for k in np.flatnonzero(monitored):
            print(f"\n[LOSO fold] station never seen in training: {systems[k].name}")
            m_k, _ = train(cfg, d["train"], d["val"], edge_index, edge_attr, d["tgt_sc"], D, monitored,
                           exclude=int(k), epochs=args.epochs, verbose=False)
            report["loso_cv"][systems[k].name] = eval_split(m_k, d["test"], edge_index, edge_attr, d["tgt_sc"], D,
                                                           monitored, [int(k)], exclude=int(k))
        rows = [{"station": n, **{f"{m}": r[m]["AQI"].get("MAE", np.nan) for m in ("model", "idw", "mean")}}
                for n, r in report["loso_cv"].items()]
        tab = pd.DataFrame(rows).set_index("station")
        print("\nAQI MAE per held-out station (lower is better):\n", tab.round(1))
        print("\nmean:", tab.mean().round(2).to_dict())
        report["loso_cv_mean_aqi_mae"] = tab.mean().to_dict()

    print("\n[final model] training on all stations (random station masking) ...")
    model, best = train(cfg, d["train"], d["val"], edge_index, edge_attr, d["tgt_sc"], D, monitored, epochs=args.epochs)
    report["final_test_masked_station"] = eval_split(model, d["test"], edge_index, edge_attr, d["tgt_sc"], D, monitored,
                                                     [int(i) for i in np.flatnonzero(monitored)])
    print("test (later period, each station hidden in turn; optimistic - see --loso-cv):")
    print(json.dumps(report["final_test_masked_station"], indent=1))

    torch.save({"state": model.state_dict(), "cfg": cfg.__dict__, "in_scaler": d["in_sc"].state(),
                "tgt_scaler": d["tgt_sc"].state(), "elev_mean": d["elev_mean"], "elev_std": d["elev_std"],
                "window": args.window, "max_dist_km": MAX_DIST_KM, "value_mode": VALUE_MODE}, args.out)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)
    print(f"saved {args.out} and {args.report}")


if __name__ == "__main__":
    main()
