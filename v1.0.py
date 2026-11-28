import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import pandas as pd
    import streamlit as st
    HAS_UI = True
except ImportError:
    HAS_UI = False


# ==============================================================================
# 1. GENERALIZED SYSTEM (NODE) & EDGE CLASSES (PURE PYTHON GRAPH STRUCTURE)
# ==============================================================================
class Edge:
    """Directed spatial link from a source System to a destination System."""
    def __init__(self, from_sys: "System", to_sys: "System"):
        self.from_index: int = from_sys.index
        self.to_index: int = to_sys.index
        self.distance_km, self.bearing_rad = self._compute_geometry(from_sys, to_sys)
        self.bearing_sin: float = math.sin(self.bearing_rad)
        self.bearing_cos: float = math.cos(self.bearing_rad)
        self.delta_elevation: float = to_sys.elevation_m - from_sys.elevation_m

    @staticmethod
    def _compute_geometry(src: "System", dst: "System") -> Tuple[float, float]:
        lat1, lon1 = math.radians(src.lat), math.radians(src.lon)
        lat2, lon2 = math.radians(dst.lat), math.radians(dst.lon)
        dlat, dlon = lat2 - lat1, lon2 - lon1

        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * (math.sin(dlon / 2.0) ** 2)
        dist_km = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))

        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        bearing = math.atan2(y, x)
        return dist_km, bearing

    def __repr__(self) -> str:
        return f"Edge({self.from_index} -> {self.to_index} | {self.distance_km:.1f} km)"


class System:
    """Generalized Spatial System (e.g., CPCB/KSPCB AQMS station or unmonitored grid point)."""
    def __init__(
        self,
        index: int,
        name: str,
        lat: float,
        lon: float,
        elevation_m: float = 900.0,
        is_monitored: bool = True,
    ):
        self.index: int = index
        self.name: str = name
        self.lat: float = lat
        self.lon: float = lon
        self.elevation_m: float = elevation_m
        self.is_monitored: bool = is_monitored
        self.edges: Dict[int, Edge] = {}

    def add_edge(self, neighbour: "System") -> None:
        if neighbour.index != self.index:
            self.edges[neighbour.index] = Edge(self, neighbour)

    def num_edges(self) -> int:
        return len(self.edges)

    def get_edge(self, neighbour_index: int) -> Union[Edge, None]:
        return self.edges.get(neighbour_index, None)


def build_spatial_topology(
    systems: List[System],
    k_neighbors: int = 5,
    max_dist_km: float = 35.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    monitored = [s for s in systems if s.is_monitored]
    src_list, dst_list, attr_list = [], [], []

    for dst in systems:
        candidates = []
        for src in monitored:
            if src.index == dst.index:
                continue
            edge = Edge(src, dst)
            if edge.distance_km <= max_dist_km:
                candidates.append((edge.distance_km, src, edge))

        candidates.sort(key=lambda item: item[0])
        for _, src, edge in candidates[:k_neighbors]:
            src.add_edge(dst)
            src_list.append(src.index)
            dst_list.append(dst.index)
            attr_list.append([
                edge.distance_km / max_dist_km,
                edge.bearing_sin,
                edge.bearing_cos,
                edge.delta_elevation / 100.0,
            ])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    base_edge_attr = torch.tensor(attr_list, dtype=torch.float32)
    return edge_index, base_edge_attr


def compute_wind_aligned_edges(
    base_edge_attr: torch.Tensor,
    edge_index: torch.Tensor,
    latest_static_x: torch.Tensor,
) -> torch.Tensor:
    src = edge_index.select(0, 0)
    wind_u = latest_static_x[src, 2]
    wind_v = latest_static_x[src, 3]
    sin_b = base_edge_attr.select(1, 1)
    cos_b = base_edge_attr.select(1, 2)

    advection = (wind_u * sin_b + wind_v * cos_b).unsqueeze(-1)
    return torch.cat([base_edge_attr, advection], dim=-1)


# ==============================================================================
# 2. SPATIO-TEMPORAL GNN ARCHITECTURE (GRU + EDGE-CONDITIONED MPNN)
# ==============================================================================
@dataclass
class STGNNConfig:
    static_dim: int = 7
    dynamic_dim: int = 4
    edge_dim: int = 5
    hidden_dim: int = 48
    num_mp_layers: int = 2
    dropout: float = 0.1


class EdgeConditionedMPNNLayer(nn.Module):
    """From-scratch Spatial Message Passing layer using native PyTorch index_add_."""
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N, D = h.shape
        src, dst = edge_index.unbind(0)

        e_emb = self.edge_mlp(edge_attr)
        messages = self.msg_mlp(torch.cat([h[src], h[dst], e_emb], dim=-1))

        agg = torch.zeros((N, D), device=h.device, dtype=h.dtype)
        deg = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, messages)
        deg.index_add_(0, dst, torch.ones((src.size(0), 1), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0)

        return self.norm(self.update_mlp(torch.cat([h, agg], dim=-1)))


class SpatioTemporalAQIGNN(nn.Module):
    """
    End-to-End Spatio-Temporal GNN:
      Step A: Node-level GRU encodes T hours of weather + observed pollutants.
      Step B: Edge-Conditioned MPNN propagates pollution across space using wind & distance.
      Step C: Jumping Knowledge fuses local + regional context to predict AQI.
    """
    def __init__(self, cfg: STGNNConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.static_dim + cfg.dynamic_dim + 1

        self.gru = nn.GRU(input_size=in_dim, hidden_size=cfg.hidden_dim, batch_first=True)
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

        self.mp_layers = nn.ModuleList([
            EdgeConditionedMPNNLayer(cfg.hidden_dim, cfg.edge_dim, cfg.dropout)
            for _ in range(cfg.num_mp_layers)
        ])

        jk_in = cfg.hidden_dim * (cfg.num_mp_layers + 1)
        self.head = nn.Sequential(
            nn.Linear(jk_in, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(
        self,
        static_seq: torch.Tensor,
        dynamic_seq: torch.Tensor,
        obs_mask: torch.Tensor,
        edge_index: torch.Tensor,
        base_edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        N, T, _ = static_seq.shape

        mask_3d = obs_mask.unsqueeze(1).expand(N, T, 1)
        visible_dyn = dynamic_seq * mask_3d

        seq_in = torch.cat([static_seq, visible_dyn, mask_3d], dim=-1)
        _, h_last = self.gru(seq_in)
        h = self.temporal_norm(h_last.squeeze(0))

        latest_static = static_seq.select(1, T - 1)
        edge_attr = compute_wind_aligned_edges(base_edge_attr, edge_index, latest_static)

        states = [h]
        for layer in self.mp_layers:
            h = h + layer(h, edge_index, edge_attr)
            states.append(h)

        return self.head(torch.cat(states, dim=-1))


# ==============================================================================
# 3. BUILT-IN EXPLAINABLE AI (XAI: SPATIAL, FEATURE & TEMPORAL ATTRIBUTION)
# ==============================================================================
def explain_node_prediction(
    model: SpatioTemporalAQIGNN,
    systems: List[System],
    target_idx: int,
    static_seq: torch.Tensor,
    dynamic_seq: torch.Tensor,
    obs_mask: torch.Tensor,
    edge_index: torch.Tensor,
    base_edge_attr: torch.Tensor,
    static_names: List[str],
    dynamic_names: List[str],
) -> Dict[str, object]:
    model.eval()
    stat_in = static_seq.clone().detach().requires_grad_(True)
    dyn_in = dynamic_seq.clone().detach().requires_grad_(True)

    preds = model(stat_in, dyn_in, obs_mask, edge_index, base_edge_attr)
    target_pred = preds[target_idx, 0]
    target_pred.backward()

    stat_imp = (stat_in.grad * stat_in).abs()
    dyn_imp = (dyn_in.grad * dyn_in).abs()

    node_scores = stat_imp.sum(dim=(1, 2)) + dyn_imp.sum(dim=(1, 2))
    station_contrib = {}
    total_station_score = 0.0
    for s in systems:
        if s.is_monitored and float(obs_mask[s.index, 0].item()) > 0.5:
            score = float(node_scores[s.index].item())
            station_contrib[s.name] = score
            total_station_score += score
    for k in station_contrib:
        station_contrib[k] = round(100.0 * station_contrib[k] / max(total_station_score, 1e-8), 1)

    feat_scores = {}
    for i, name in enumerate(static_names):
        feat_scores[name] = float(stat_imp.select(2, i).sum().item())
    for i, name in enumerate(dynamic_names):
        feat_scores[name] = float(dyn_imp.select(2, i).sum().item())
    total_feat = max(sum(feat_scores.values()), 1e-8)
    for k in feat_scores:
        feat_scores[k] = round(100.0 * feat_scores[k] / total_feat, 1)

    T = static_seq.size(1)
    hour_scores = (stat_imp.sum(dim=(0, 2)) + dyn_imp.sum(dim=(0, 2))).tolist()
    total_hr = max(sum(hour_scores), 1e-8)
    temporal_scores = {}
    for t in range(T):
        if t < T - 1:
            lbl = f"T-{T - 1 - t}h"
        else:
            lbl = "Now (T)"
        temporal_scores[lbl] = round(100.0 * hour_scores[t] / total_hr, 1)

    sorted_stations = dict(sorted(station_contrib.items(), key=lambda x: -x[1]))
    sorted_features = dict(sorted(feat_scores.items(), key=lambda x: -x[1]))

    return {
        "target_name": systems[target_idx].name,
        "predicted_aqi": round(float(target_pred.item()), 1),
        "station_attribution_pct": sorted_stations,
        "feature_attribution_pct": sorted_features,
        "temporal_attribution_pct": temporal_scores,
    }


def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    return "Severe"
