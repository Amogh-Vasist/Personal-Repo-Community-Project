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

        edge_attr = compute_wind_aligned_edges(base_edge_attr, edge_index, static_seq[:, -1, :])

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
        if s.is_monitored and obs_mask[s.index, 0] > 0.5:
            score = float(node_scores[s.index].item())
            station_contrib[s.name] = score
            total_station_score += score
    for k in station_contrib:
        station_contrib[k] = round(100.0 * station_contrib[k] / max(total_station_score, 1e-8), 1)

    feat_scores = {}
    for i, name in enumerate(static_names):
        feat_scores[name] = float(stat_imp[:, :, i].sum().item())
    for i, name in enumerate(dynamic_names):
        feat_scores[name] = float(dyn_imp[:, :, i].sum().item())
    total_feat = max(sum(feat_scores.values()), 1e-8)
    feat_scores = {k: round(100.0 * v / total_feat, 1) for k, v in feat_scores.items()}

    T = static_seq.size(1)
    hour_scores = (stat_imp.sum(dim=(0, 2)) + dyn_imp.sum(dim=(0, 2))).tolist()
    total_hr = max(sum(hour_scores), 1e-8)
    temporal_scores = {
        f"T-{T - 1 - t}h" if t < T - 1 else "Now (T)": round(100.0 * hour_scores[t] / total_hr, 1)
        for t in range(T)
    }

    return {
        "target_name": systems[target_idx].name,
        "predicted_aqi": round(float(target_pred.item()), 1),
        "station_attribution_pct": dict(sorted(station_contrib.items(), key=lambda x: -x)),
        "feature_attribution_pct": dict(sorted(feat_scores.items(), key=lambda x: -x)),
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


# ==============================================================================
# 4. BENGALURU / KARNATAKA AQMS DATASET BUILDER
# ==============================================================================
def load_bengaluru_systems_and_windows(num_windows: int = 36, seq_len: int = 6):
    systems = [
        System(0, "Peenya (CPCB)", 13.0285, 77.5197, elevation_m=915, is_monitored=True),
        System(1, "BTM Layout (CPCB)", 12.9166, 77.6101, elevation_m=905, is_monitored=True),
        System(2, "Silk Board (KSPCB)", 12.9177, 77.6238, elevation_m=895, is_monitored=True),
        System(3, "Hebbal (KSPCB)", 13.0358, 77.5970, elevation_m=925, is_monitored=True),
        System(4, "Jayanagar 5th Block (KSPCB)", 12.9250, 77.5838, elevation_m=910, is_monitored=True),
        System(5, "Whitefield (KSPCB)", 12.9698, 77.7500, elevation_m=885, is_monitored=True),
        System(6, "Banashankari (Unmonitored)", 12.9255, 77.5468, elevation_m=908, is_monitored=False),
        System(7, "Indiranagar (Unmonitored)", 12.9784, 77.6408, elevation_m=900, is_monitored=False),
        System(8, "Yelahanka (Unmonitored)", 13.1007, 77.5963, elevation_m=930, is_monitored=False),
        System(9, "Electronic City (Unmonitored)", 12.8452, 77.6602, elevation_m=890, is_monitored=False),
    ]

    edge_index, base_edge_attr = build_spatial_topology(systems, k_neighbors=4, max_dist_km=30.0)
    N = len(systems)
    obs_mask = torch.tensor([[1.0 if s.is_monitored else 0.0] for s in systems], dtype=torch.float32)

    static_names = ["Norm_Lat", "Norm_Lon", "Wind_U", "Wind_V", "Temp_C", "Humidity_Pct", "Hour_Sin"]
    dynamic_names = ["PM2.5", "PM10", "NO2", "O3"]

    lats = torch.tensor([s.lat for s in systems])
    lons = torch.tensor([s.lon for s in systems])
    norm_lat = (lats - lats.mean()) / (lats.std() + 1e-6)
    norm_lon = (lons - lons.mean()) / (lons.std() + 1e-6)

    windows = []
    torch.manual_seed(42)
    for w in range(num_windows):
        wind_u = 0.6 + 0.3 * math.sin(w * 0.4)
        wind_v = -0.6 + 0.2 * math.cos(w * 0.4)

        static_seq = torch.zeros((N, seq_len, 7), dtype=torch.float32)
        dynamic_seq = torch.zeros((N, seq_len, 4), dtype=torch.float32)

        base_pm25 = torch.tensor([95.0, 62.0, 88.0, 58.0, 55.0, 68.0, 64.0, 60.0, 52.0, 65.0])

        for t in range(seq_len):
            rush_factor = 1.0 + 0.25 * math.sin((w + t) * 0.5)
            static_seq[:, t, 0] = norm_lat
            static_seq[:, t, 1] = norm_lon
            static_seq[:, t, 2] = wind_u
            static_seq[:, t, 3] = wind_v
            static_seq[:, t, 4] = 24.0 + 3.0 * math.cos((w + t) * 0.3)
            static_seq[:, t, 5] = 65.0 - 8.0 * math.cos((w + t) * 0.3)
            static_seq[:, t, 6] = math.sin(2 * math.pi * ((w + t) % 24) / 24.0)

            pm25 = base_pm25 * rush_factor + torch.randn(N) * 4.0
            pm10 = pm25 * 1.45 + torch.randn(N) * 5.0
            no2 = pm25 * 0.55 + torch.randn(N) * 3.0
            o3 = 35.0 + 10.0 * math.sin((w + t) * 0.3) + torch.randn(N) * 2.0
            dynamic_seq[:, t, :] = torch.stack([pm25, pm10, no2, o3], dim=-1).clamp(min=5.0)

        latest_pm25 = dynamic_seq[:, -1, 0]
        latest_pm10 = dynamic_seq[:, -1, 1]
        target_aqi = torch.maximum(latest_pm25 * 1.65, latest_pm10 * 1.0).unsqueeze(-1)

        windows.append({
            "static_seq": static_seq,
            "dynamic_seq": dynamic_seq,
            "obs_mask": obs_mask,
            "target_aqi": target_aqi,
        })

    return systems, edge_index, base_edge_attr, windows, static_names, dynamic_names


# ==============================================================================
# 5. TRAINING & SAVING ON 4GB LAPTOP CPU
# ==============================================================================
MODEL_PATH = "st_gnn_aqi_weights.pt"


def train_model(epochs: int = 25) -> Tuple[SpatioTemporalAQIGNN, list]:
    torch.set_num_threads(4)
    systems, edge_index, base_edge_attr, windows, static_names, dynamic_names = load_bengaluru_systems_and_windows()

    cfg = STGNNConfig(static_dim=len(static_names), dynamic_dim=len(dynamic_names))
    model = SpatioTemporalAQIGNN(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for win in windows[:-4]:
            optimizer.zero_grad()
            valid_mask = win["obs_mask"]

            keep_mask = ((torch.rand_like(valid_mask) > 0.33).float()) * valid_mask
            if keep_mask.sum() == 0:
                keep_mask = valid_mask.clone()
            eval_mask = (valid_mask - keep_mask).bool().squeeze(-1)
            if eval_mask.sum() == 0:
                continue

            preds = model(win["static_seq"], win["dynamic_seq"], keep_mask, edge_index, base_edge_attr)
            loss = F.smooth_l1_loss(preds[eval_mask], win["target_aqi"][eval_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Kriging Loss: {total_loss / max(len(windows) - 4, 1):.3f}")

    torch.save(model.state_dict(), MODEL_PATH)
return model, [systems, edge_index, base_edge_attr, windows, static_names, dynamic_names]
