"""
cpcb_source.py - live CPCB station data through the Government of India Open Government Data
(data.gov.in) API, resource "Real time Air Quality Index from various locations" (CPCB's feed).

Setup (one time):
  1. Register at data.gov.in, copy YOUR key from "My Account" (do not reuse keys from tutorials).
  2. export DATA_GOV_API_KEY=...
  3. python cpcb_source.py --list        # prints the Karnataka/Bengaluru station strings as the feed spells them
  4. Paste those strings into CPCB_STATION_NAMES in stations_config.py.

UNVERIFIED (I could not call the network from my sandbox): exact field names and units. The code
expects records with `station`, `pollutant_id`, `pollutant_avg` (or `avg_value`) and `last_update`
("dd-mm-YYYY HH:MM:SS", IST). Run --list and compare one value with the CPCB CCR dashboard before
trusting it, in particular whether values are ug/m3 (-> VALUE_MODE "concentration") or sub-indices.
The feed is raw field data (CPCB says it may contain abnormal values): QC it, e.g. drop PM > 1000.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from aqi_data import System
from data_sources import _get_json

OGD_URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
_POLL = {"PM2.5": "pm25", "PM10": "pm10", "NO2": "no2", "SO2": "so2"}
COLS = ["station_idx", "obs_time", "pm25", "pm10", "no2", "so2"]


def fetch_ogd_records(api_key: str, state: str = "Karnataka", limit: int = 500) -> List[dict]:
    rows, offset = [], 0
    while True:
        js = _get_json(OGD_URL, {"api-key": api_key, "format": "json", "limit": limit, "offset": offset,
                                 "filters[state]": state}, timeout=30)
        recs = js.get("records", []) or []
        rows += recs
        if len(recs) < limit:
            return rows
        offset += limit


def _parse_time(s) -> pd.Timestamp:
    t = pd.to_datetime(s, format="%d-%m-%Y %H:%M:%S", errors="coerce")
    if pd.isna(t):
        t = pd.to_datetime(s, dayfirst=True, errors="coerce")
    return pd.NaT if pd.isna(t) else t.tz_localize("Asia/Kolkata").tz_convert("UTC")


def fetch_live_cpcb(systems: List[System], api_key: str, station_names: Dict[str, str],
                    max_age_hours: float = 3.0, records: Optional[List[dict]] = None
                    ) -> Tuple[pd.DataFrame, List[str]]:
    """Latest CPCB reading per monitored node. Returns (DataFrame[COLS], notes). Missing/stale
    pollutants stay NaN (never 0). `records` lets you pass pre-fetched data (testing)."""
    recs = records if records is not None else fetch_ogd_records(api_key)
    now = pd.Timestamp.now(tz="UTC")
    by_station: Dict[str, List[dict]] = {}
    for r in recs:
        by_station.setdefault(str(r.get("station", "")).strip(), []).append(r)
    rows, notes = [], []
    for s in systems:
        if not s.is_monitored:
            continue
        key = station_names.get(s.name)
        if not key:
            notes.append(f"{s.name}: no CPCB station string mapped (run `python cpcb_source.py --list`)")
            continue
        rs = by_station.get(key.strip())
        if not rs:
            notes.append(f"{s.name}: '{key}' not found in the feed")
            continue
        vals, times = {c: np.nan for c in _POLL.values()}, []
        for r in rs:
            col = _POLL.get(str(r.get("pollutant_id", "")).strip())
            if col is None:
                continue
            t = _parse_time(r.get("last_update"))
            v = pd.to_numeric(r.get("pollutant_avg", r.get("avg_value")), errors="coerce")
            if pd.isna(t) or now - t > pd.Timedelta(hours=max_age_hours) or not np.isfinite(v):
                continue
            vals[col] = float(v)
            times.append(t)
        if not times:
            notes.append(f"{s.name}: no fresh values (stale or NA) - treated as offline")
            continue
        rows.append({"station_idx": s.index, "obs_time": max(times), **vals})
    return pd.DataFrame(rows, columns=COLS), notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list Bengaluru stations as spelled by the feed")
    ap.add_argument("--key", default=os.environ.get("DATA_GOV_API_KEY", ""))
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("Set DATA_GOV_API_KEY or pass --key")
    recs = fetch_ogd_records(a.key)
    print(f"{len(recs)} records for Karnataka; sample record keys: {sorted(recs[0]) if recs else '-'}")
    seen = {}
    for r in recs:
        if any(w in str(r.get("city", "")).lower() for w in ("bengaluru", "bangalore")):
            e = seen.setdefault(str(r.get("station")), {"pollutants": set(), "last_update": r.get("last_update")})
            e["pollutants"].add(r.get("pollutant_id"))
    for st, e in sorted(seen.items()):
        print(f"{st!r:60s} {sorted(map(str, e['pollutants']))} last_update={e['last_update']}")
