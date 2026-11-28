import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional UI imports (only needed if you launch the browser dashboard)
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

        # Haversine surface distance (km)
        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * (math.sin(dlon / 2.0) ** 2)
        dist_km = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))

        # Compass bearing from src -> dst (radians)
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
        self.edges: Dict[int, Edge] = {}  # {neighbour_index: Edge}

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
    """
    Links monitored Systems -> all Systems (k-nearest within radius) and converts
    the Python objects into fast PyTorch tensors:
      edge_index: [2, E] (src, dst)
      base_edge_attr: [E, 4] -> [scaled_dist, sin(bearing), cos(bearing), scaled_delta_elev]
    """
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

        # Keep k closest monitored systems feeding into `dst`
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
    base_edge_attr: torch.Tensor,  # [E, 4] -> [dist, sin_b, cos_b, d_elev]
    edge_index: torch.Tensor,      # [2, E]
    latest_static_x: torch.Tensor, # [N, F_static] where cols 2, 3 are wind_u, wind_v
) -> torch.Tensor:
    """Appends dynamic wind-advection alignment to static geometric edge attributes -> [E, 5]."""
    src = edge_index[0]
    wind_u = latest_static_x[src, 2]  # East-West wind component at source station
    wind_v = latest_static_x[src, 3]  # North-South wind component at source station
    sin_b = base_edge_attr[:, 1]
    cos_b = base_edge_attr[:, 2]

    # Dot product between wind vector (u, v) and unit edge direction (sin_b, cos_b)
    advection = (wind_u * sin_b + wind_v * cos_b).unsqueeze(-1)
    return torch.cat([base_edge_attr, advection], dim=-1)


# ==============================================================================
# 2. SPATIO-TEMPORAL GNN ARCHITECTURE (GRU + EDGE-CONDITIONED MPNN)
# ==============================================================================
@dataclass
class STGNNConfig:
    static_dim: int = 7      # [norm_lat, norm_lon, wind_u, wind_v, temp, humidity, hour_sin]
    dynamic_dim: int = 4     # [PM2.5, PM10, NO2, O3]
    edge_dim: int = 5        # [dist, sin_b, cos_b, delta_elev, wind_advection]
    hidden_dim: int = 48     # Compact size for fast 4GB laptop CPU execution
    num_mp_layers: int = 2   # 2 spatial hops across Bengaluru/Karnataka network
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
        src, dst = edge_index[0], edge_index[1]

        # 1. Message computation along directed edges (src -> dst)
        e_emb = self.edge_mlp(edge_attr)
        messages = self.msg_mlp(torch.cat([h[src], h[dst], e_emb], dim=-1))

        # 2. Mean aggregation onto destination nodes via index_add_
        agg = torch.zeros((N, D), device=h.device, dtype=h.dtype)
        deg = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, messages)
        deg.index_add_(0, dst, torch.ones((src.size(0), 1), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0)

        # 3. Node update + LayerNorm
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
        in_dim = cfg.static_dim + cfg.dynamic_dim + 1  # +1 for binary obs_mask

        # Temporal Encoder (GRU over T hours per system)
        self.gru = nn.GRU(input_size=in_dim, hidden_size=cfg.hidden_dim, batch_first=True)
        self.temporal_norm = nn.LayerNorm(cfg.hidden_dim)

        # Spatial Message-Passing Stack
        self.mp_layers = nn.ModuleList([
            EdgeConditionedMPNNLayer(cfg.hidden_dim, cfg.edge_dim, cfg.dropout)
            for _ in range(cfg.num_mp_layers)
        ])

        # Jumping Knowledge Fusion + Prediction Head
        jk_in = cfg.hidden_dim * (cfg.num_mp_layers + 1)
        self.head = nn.Sequential(
            nn.Linear(jk_in, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),  # Predicts AQI
        )

    def forward(
        self,
        static_seq: torch.Tensor,   # [N, T, static_dim]
        dynamic_seq: torch.Tensor,  # [N, T, dynamic_dim]
        obs_mask: torch.Tensor,     # [N, 1] -> 1.0 if monitored & visible, 0.0 if unmonitored/masked
        edge_index: torch.Tensor,   # [2, E]
        base_edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        N, T, _ = static_seq.shape

        # Strictly zero out dynamic pollutant inputs where obs_mask == 0
        mask_3d = obs_mask.unsqueeze(1).expand(N, T, 1)  # [N, T, 1]
        visible_dyn = dynamic_seq * mask_3d

        # Encode T-hour temporal trajectory for every node
        seq_in = torch.cat([static_seq, visible_dyn, mask_3d], dim=-1)  # [N, T, in_dim]
        _, h_last = self.gru(seq_in)                                    # [1, N, hidden_dim]
        h = self.temporal_norm(h_last.squeeze(0))                       # [N, hidden_dim]

        # Build wind-aligned edge attributes for the latest hour
        edge_attr = compute_wind_aligned_edges(base_edge_attr, edge_index, static_seq[:, -1, :])

        # Spatial propagation across hops
        states = [h]
        for layer in self.mp_layers:
            h = h + layer(h, edge_index, edge_attr)

if __name__ == "__main__":
    if HAS_UI and getattr(st, "runtime", None) and st.runtime.exists():
        run_streamlit_ui()
    else:
        ...

