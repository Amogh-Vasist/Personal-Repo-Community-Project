"""
stgnn.py - the model (PyTorch only, ~20k parameters, CPU friendly).

  A. Node GRU encodes the last T hours of [weather/time/elevation + observed pollutants + mask].
  B. Wind-aware ATTENTION message passing moves information from stations that currently have
     data to every other node. Edges from stations without data are masked, and the softmax is
     taken over visible stations only (this is what makes it a spatial interpolator).
  C. Jumping-knowledge head predicts 4 targets (log/z space): PM2.5 & PM10 now, PM2.5 & PM10 24h mean.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from aqi_data import EXO_NAMES, POLLUTANTS, PollutantScaler, System, build_spatial_topology


@dataclass
class STGNNConfig:
    exo_dim: int = len(EXO_NAMES)
    pol_dim: int = len(POLLUTANTS)
    out_dim: int = 4
    edge_dim: int = 6            # 4 geometric + 2 wind-derived
    hidden_dim: int = 32
    num_mp_layers: int = 2
    dropout: float = 0.2


def graph_tensors(systems: List[System], max_dist_km: float = 45.0):
    ei, ea = build_spatial_topology(systems, max_dist_km)
    return torch.from_numpy(ei), torch.from_numpy(ea)


def to_torch(win: dict) -> dict:
    """numpy window (aqi_data.build_window) -> torch tensors (tgt_raw stays numpy)."""
    out = {k: torch.from_numpy(np.ascontiguousarray(v)).float() for k, v in win.items() if k != "tgt_raw"}
    out["tgt_raw"] = win["tgt_raw"]
    return out


def batch_graph(edge_index, edge_attr, B: int, N: int):
    """Tile one graph B times as a block-diagonal graph."""
    E = edge_index.size(1)
    offs = (torch.arange(B, device=edge_index.device) * N).repeat_interleave(E)
    return edge_index.repeat(1, B) + offs, edge_attr.repeat(B, 1)


def wind_edge_features(edge_attr, edge_index, wind):
    """Add wind-along-edge features. wind: raw (u,v) m/s, shape [BN,T,2]; u = east, v = north.
    Uses the window-mean wind at source and destination (not just the last step)."""
    w = wind.mean(dim=1)
    src, dst = edge_index
    w_e = 0.5 * (w[src] + w[dst])
    sin_b, cos_b = edge_attr[:, 1], edge_attr[:, 2]
    adv = w_e[:, 0] * sin_b + w_e[:, 1] * cos_b                 # m/s blowing src -> dst (+ = transport)
    align = adv / (w_e.norm(dim=-1) + 0.5)                      # in [-1, 1]
    return torch.cat([edge_attr, (adv / 3.0).unsqueeze(-1), align.unsqueeze(-1)], dim=-1)


class AttnMPLayer(nn.Module):
    def __init__(self, d: int, edge_dim: int, dropout: float):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(edge_dim, d), nn.GELU())
        self.msg = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout))
        self.score = nn.Linear(3 * d, 1)
        self.upd = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, edge_attr, edge_valid):
        src, dst = edge_index
        N = h.size(0)
        z = torch.cat([h[src], h[dst], self.edge_mlp(edge_attr)], dim=-1)
        m = self.msg(z)
        s = self.score(z).squeeze(-1).masked_fill(~edge_valid, -1e9)
        with torch.no_grad():                                    # softmax shift needs no gradient
            smax = torch.full((N,), -1e9, device=h.device).scatter_reduce(0, dst, s, reduce="amax", include_self=True)
        w = torch.exp(s - smax[dst]) * edge_valid.float()        # invalid edges -> exactly 0
        denom = torch.zeros(N, device=h.device).index_add_(0, dst, w)
        w = w / denom[dst].clamp_min(1e-9)                       # softmax over VISIBLE sources only
        agg = torch.zeros_like(h).index_add_(0, dst, m * w.unsqueeze(-1))
        return self.norm(self.upd(torch.cat([h, agg], dim=-1)))


class STGNN(nn.Module):
    def __init__(self, cfg: STGNNConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.gru = nn.GRU(cfg.exo_dim + 2 * cfg.pol_dim, d, batch_first=True)
        self.tnorm = nn.LayerNorm(d)
        self.layers = nn.ModuleList([AttnMPLayer(d, cfg.edge_dim, cfg.dropout) for _ in range(cfg.num_mp_layers)])
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(d * (cfg.num_mp_layers + 1), d), nn.GELU(), nn.Linear(d, cfg.out_dim)
        )

    def forward(self, exo, pol, pol_mask, wind, edge_index, base_edge_attr):
        """All node tensors are [B,N,T,F]; pol_mask==0 hides a node's pollutant history. -> [B,N,out_dim]"""
        B, N, T, _ = exo.shape
        x = torch.cat([exo, pol * pol_mask, pol_mask], dim=-1).reshape(B * N, T, -1)
        _, h = self.gru(x)
        h = self.tnorm(h[-1])
        visible = pol_mask.reshape(B * N, -1).amax(dim=1) > 0           # node has any observation
        ei, ea = batch_graph(edge_index, base_edge_attr, B, N)
        ea = wind_edge_features(ea, ei, wind.reshape(B * N, T, 2))
        valid = visible[ei[0]]
        states = [h]
        for layer in self.layers:
            h = h + layer(h, ei, ea, valid)
            states.append(h)
        return self.head(torch.cat(states, dim=-1)).view(B, N, -1)


# --------------------------------------------------------------------------- inference
def _batch1(win: dict):
    return tuple(win[k].unsqueeze(0) for k in ("exo", "pol", "pol_mask", "wind"))


@torch.no_grad()
def predict(model, win: dict, edge_index, edge_attr, tgt_scaler: PollutantScaler, mc_samples: int = 24):
    """Returns (mean [N,4], std [N,4]) in raw units. std = MC-dropout spread: it flags model
    uncertainty, it is NOT a calibrated confidence interval."""
    exo, pol, pm, wind = _batch1(win)
    was_training = model.training
    model.train(mc_samples > 0)
    outs = [tgt_scaler.inverse(model(exo, pol, pm, wind, edge_index, edge_attr)[0].numpy())
            for _ in range(max(1, mc_samples))]
    model.train(was_training)
    arr = np.stack(outs)
    return arr.mean(0), arr.std(0)


# --------------------------------------------------------------------------- explainability
def _pct(d: Dict[str, float], nd: int = 1) -> Dict[str, float]:
    tot = max(sum(d.values()), 1e-12)
    return {k: round(100.0 * v / tot, nd) for k, v in d.items()}


def explain(model, systems: List[System], target_idx: int, win: dict, edge_index, edge_attr,
            out_col: int, steps: int = 20) -> dict:
    """
    Integrated gradients (zero baseline = 'average conditions, no information') of output `out_col`
    at `target_idx`, w.r.t. weather/time inputs, pollutant history and wind-driven edge features.
    Inputs are already standardised, so contributions are comparable across features.
    Attribution is on the standardised log-concentration, i.e. it explains the model, not the atmosphere.
    """
    model.eval()
    keys = ("exo", "pol", "wind")
    x = {k: win[k].unsqueeze(0).detach() for k in keys}
    pm = win["pol_mask"].unsqueeze(0)
    total = {k: torch.zeros_like(v) for k, v in x.items()}
    for i in range(1, steps + 1):
        a = i / steps
        inp = {k: (v * a).clone().requires_grad_(True) for k, v in x.items()}
        out = model(inp["exo"], inp["pol"], pm, inp["wind"], edge_index, edge_attr)[0, target_idx, out_col]
        grads = torch.autograd.grad(out, [inp[k] for k in keys], allow_unused=True)
        for k, g in zip(keys, grads):
            if g is not None:
                total[k] += g
    attr = {k: (x[k] * total[k] / steps)[0].abs() for k in keys}          # [N,T,F]
    N, T = attr["exo"].shape[:2]

    station = {s.name: attr["pol"][s.index].sum().item() for s in systems
               if s.is_monitored and s.index != target_idx and attr["pol"][s.index].sum().item() > 0}
    feat = {n: attr["pol"][..., i].sum().item() for i, n in enumerate(POLLUTANTS)}
    feat.update({n: attr["exo"][..., i].sum().item() for i, n in enumerate(EXO_NAMES)})
    feat["Wind (edge transport)"] = attr["wind"].sum().item()
    temporal = {("Now" if t == T - 1 else f"T-{T - 1 - t}h"):
                (attr["pol"][:, t].sum() + attr["exo"][:, t].sum() + attr["wind"][:, t].sum()).item()
                for t in range(T)}
    order = lambda d: dict(sorted(d.items(), key=lambda kv: -kv[1]))
    return {"station_attribution_pct": _pct(order(station)),
            "feature_attribution_pct": _pct(order(feat)),
            "temporal_attribution_pct": _pct(temporal)}
