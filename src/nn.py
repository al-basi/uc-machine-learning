"""Sequence neural network over the 168 hours of a case, predicting all 14 units jointly. No work at import time.

Inputs per case: hourly channels (price transforms, price minus each water value group, calendar, constraints,
inflow) and case-level channels broadcast over the hours (water values, trends, start storage, weekly inflow).
Price-like quantities go through asinh(x / 10), which is close to linear near 0 and logarithmic for large values,
so the very different price levels of 2020 (about 9 EUR/MWh) and 2022 (about 211) stay on one scale.
Channel means and stds are fitted on the training cases of each fit only.
"""
import numpy as np
import pandas as pd

from src.data import UNITS, RES, INFLOW_COLS, MINF_COLS, MINV_COLS, H, INTAKE, OUTLET

WV_GROUPS = ["Kjelavatn", "Foersvatn", "Totak", "Botnedalsvatn", "Songavatn", "Vatjern", "Vinjevatn", "Bandak",
             "Byrtevatn"]
VOL_RES = [r for r in RES if r not in ("Hyljelihyl", "Vatjern")]


def nn_channels(T, max_vol, version=1):
    """Returns float32 array (n, 168, C) and channel names.
    version 2 adds scale-free margins per water value group: margin over a case-level price scale
    (0.5 x (mean price + water value) + 2) and margin divided by the case's price std.
    version 3 adds, per plant, margins over intake-outlet water value mixes 0.4 wv_in + 0.6 wv_out and
    0.7 wv_in + 0.3 wv_out (asinh and scale-free); Vinje and Haukeli follow such mixed thresholds.
    version 4 adds the system thresholds of src/features.py (Totak-Vinjevatn mixes, Vatjern-Vinjevatn, Hogga cascade).
    version 5 adds per unit the full-system LP effective margin (src/features.py lp_margin; asinh and scale-free) and
    the LP power fraction."""
    P = T["P"].astype(np.float64)
    n = len(P)
    ash = lambda x: np.arcsinh(x / 10.0)  # noqa: E731
    hours = np.arange(H)
    start = pd.DatetimeIndex(T["start"])
    dow0 = start.dayofweek.to_numpy()[:, None]
    dow = (dow0 * 24 + hours[None, :]) // 24 % 7
    doy = start.dayofyear.to_numpy()[:, None] / 365.25
    ch = [("p_ash", ash(P)),
          ("p_z", (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-3)),
          ("p_rank_wk", P.argsort(1).argsort(1) / (H - 1)),
          ("p_rank_day", P.reshape(n, 7, 24).argsort(-1).argsort(-1).reshape(n, H) / 23),
          ("hod_sin", np.broadcast_to(np.sin(2 * np.pi * hours / 24), (n, H))),
          ("hod_cos", np.broadcast_to(np.cos(2 * np.pi * hours / 24), (n, H))),
          ("dow_sin", np.sin(2 * np.pi * dow / 7)), ("dow_cos", np.cos(2 * np.pi * dow / 7)),
          ("t", np.broadcast_to(hours / (H - 1), (n, H))),
          ("doy_sin", np.broadcast_to(np.sin(2 * np.pi * doy), (n, H))),
          ("doy_cos", np.broadcast_to(np.cos(2 * np.pi * doy), (n, H)))]
    for r in WV_GROUPS:
        i = RES.index(r)
        we, ws = T["WV"][:, 7, i][:, None], T["WV"][:, 0, i][:, None]
        ch += [(f"m_{r}", ash(P - we)), (f"above_{r}", (P > we).astype(np.float64)),
               (f"wve_{r}", np.broadcast_to(ash(we), (n, H))), (f"wvtr_{r}", np.broadcast_to(ash(ws - we), (n, H))),
               (f"frac_above_{r}", np.broadcast_to((P > we).mean(1, keepdims=True), (n, H)))]
        if version >= 2:
            scale = 0.5 * (np.abs(P).mean(1, keepdims=True) + np.abs(we)) + 2.0
            ch += [(f"mrel_{r}", np.clip((P - we) / scale, -5, 5)),
                   (f"mz_{r}", np.clip((P - we) / (P.std(1, keepdims=True) + 1.0), -8, 8))]
    if version >= 3:
        for pl, r_in in INTAKE.items():
            if OUTLET[pl] is None:
                continue
            wi, wo = T["WV"][:, 7, RES.index(r_in)][:, None], T["WV"][:, 7, RES.index(OUTLET[pl])][:, None]
            for a in (0.6, 0.3):
                thr = (1 - a) * wi + a * wo
                scale = 0.5 * (np.abs(P).mean(1, keepdims=True) + np.abs(thr)) + 2.0
                ch += [(f"mix{int(a * 100)}_{pl}", ash(P - thr)),
                       (f"mixrel{int(a * 100)}_{pl}", np.clip((P - thr) / scale, -5, 5))]
    if version >= 4:
        wv = lambda r: T["WV"][:, 7, RES.index(r)][:, None]  # noqa: E731
        sys_thr = {"tv50": 0.5 * wv("Totak") + 0.5 * wv("Vinjevatn"), "tv65": 0.35 * wv("Totak") + 0.65 * wv("Vinjevatn"),
                   "tv80": 0.2 * wv("Totak") + 0.8 * wv("Vinjevatn"), "hv50": 0.5 * wv("Vatjern") + 0.5 * wv("Vinjevatn"),
                   "hg": 0.6 * wv("Bandak") + 0.2 * wv("Vinjevatn") + 0.2 * wv("Totak")}
        for k, thr in sys_thr.items():
            scale = 0.5 * (np.abs(P).mean(1, keepdims=True) + np.abs(thr)) + 2.0
            ch += [(f"sys_{k}", ash(P - thr)), (f"sysrel_{k}", np.clip((P - thr) / scale, -5, 5))]
    if version >= 5:
        from src.features import lp_margin
        m, pf = lp_margin(T)
        for k, u in enumerate(UNITS):
            scale = 0.5 * (np.abs(P).mean(1, keepdims=True) + np.abs(P - m[:, k]).mean(1, keepdims=True)) + 2.0
            ch += [(f"lpm_{u}", ash(m[:, k])), (f"lpmrel_{u}", np.clip(m[:, k] / scale, -5, 5)), (f"lppf_{u}", pf[:, k])]
    for j, c in enumerate(MINF_COLS):
        ch.append((f"minf_{c}", T["MINF"][:, :, j] / 10.0))
    rv = T["MINF"][:, :, MINF_COLS.index("r_Vest_Vassdraget")] - T["INF"][:, :, INFLOW_COLS.index("r_Vest_Vassdraget")]
    ch.append(("rvest_def", rv / 10.0))
    for j, c in enumerate(MINV_COLS):
        ch.append((f"minv_hr_{c}", (T["VOL"][:, 0, RES.index(c)][:, None] - T["MINV"][:, :, j]) / max_vol[c]))
    for j, c in enumerate(INFLOW_COLS):
        ch.append((f"inf_{c}", np.log1p(np.maximum(T["INF"][:, :, j], 0))))
        ch.append((f"infwk_{c}", np.broadcast_to(np.log1p(np.maximum(T["INF"][:, :, j], 0)).mean(1, keepdims=True), (n, H))))
    for r in VOL_RES:
        ch.append((f"vol0_{r}", np.broadcast_to(T["VOL"][:, 0, RES.index(r)][:, None] / max_vol[r], (n, H))))
    X = np.stack([np.asarray(a, dtype=np.float32) for _, a in ch], -1)
    return X, [c for c, _ in ch]


def build_net(n_in, n_out=len(UNITS), width=128, gru=128, layers=2, dropout=0.1):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, d, dil):
            super().__init__()
            self.conv = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil)
            self.norm = nn.LayerNorm(d)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)

        def forward(self, x):                      # x (B, L, d)
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return x + self.drop(self.act(self.norm(h)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, width), nn.GELU())
            self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(width, gru, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
            self.out = nn.Linear(2 * gru + width, n_out)

        def forward(self, x):                      # (B, 168, C) -> (B, 14, 168) logits
            h = self.blocks(self.inp(x))
            g, _ = self.gru(h)
            return self.out(__import__("torch").cat([g, h], -1)).transpose(1, 2)

    return Net()


def fit_predict_nn(Xtr, Ytr, Xpr, cfg, seed, device="cpu", log=print):
    """Xtr (n, 168, C), Ytr (n, 14, 168) in {0,1}; returns probabilities for Xpr, shape (m, 14, 168)."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-4
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Ytr, dtype=torch.float32)
    xp = torch.tensor((Xpr - mu) / sd, dtype=torch.float32)
    net = build_net(Xtr.shape[-1], **cfg.get("net", {})).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    steps = epochs * int(np.ceil(len(xt) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for k in range(0, len(xt), bs):
            b = perm[k:k + bs]
            xb, yb = xt[b].to(device), yt[b].to(device)
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"    epoch {ep + 1}/{epochs} train loss {tot / len(xt):.4f}")
    net.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(xp), 128):
            out.append(torch.sigmoid(net(xp[k:k + 128].to(device))).cpu().numpy())
    return np.concatenate(out)


def build_unit_net(n_in, width=128, gru=128, layers=2, dropout=0.1, n_units=len(UNITS)):
    """Network over the tree features (B, 14, 168, F): each unit's 168-hour sequence goes through a shared encoder
    (linear + unit embedding, dilated residual convolutions, BiGRU); a system context (mean over the 14 units) is mixed
    back in before the output, so every unit sees what the others are doing. Output: logits (B, 14, 168)."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, d, dil):
            super().__init__()
            self.conv = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil)
            self.norm = nn.LayerNorm(d)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)

        def forward(self, x):                      # x (B, L, d)
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return x + self.drop(self.act(self.norm(h)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Dropout(dropout))
            self.emb = nn.Embedding(n_units, width)
            self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(width, gru, num_layers=layers, batch_first=True, bidirectional=True,
                              dropout=dropout if layers > 1 else 0.0)
            d = 2 * gru + width
            self.sys = nn.Sequential(nn.Linear(d, d), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

        def forward(self, x):                      # (B, U, L, F)
            B, U, L, _ = x.shape
            h = self.inp(x) + self.emb.weight[None, :, None, :]
            h = self.blocks(h.reshape(B * U, L, -1))
            g, _ = self.gru(h)
            z = torch.cat([g, h], -1).reshape(B, U, L, -1)
            s = self.sys(z.mean(1, keepdim=True)).expand(-1, U, -1, -1)
            return self.head(torch.cat([z, s], -1)).squeeze(-1)

    return Net()


def fit_predict_unit_nn(Xtr, Ytr, Xpr, cfg, seed, device="cpu", log=print):
    """Xtr (n, 14, 168, F), Ytr (n, 14, 168); returns probabilities for Xpr (m, 14, 168). Features are standardised with
    the training cases' mean / std and clipped to +-8 (some margins and run values have long tails)."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    F = Xtr.shape[-1]
    flat = Xtr.reshape(-1, F)
    mu = np.nanmean(flat[::7], 0)
    sd = np.nanstd(flat[::7], 0) + 1e-4

    def prep(X):
        Z = np.clip(np.nan_to_num((X - mu) / sd), -8, 8).astype(np.float32)
        return torch.from_numpy(Z)

    xt, yt, xp = prep(Xtr), torch.tensor(Ytr, dtype=torch.float32), prep(Xpr)
    net = build_unit_net(F, **cfg.get("net", {})).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    steps = epochs * int(np.ceil(len(xt) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    use_amp = device.startswith("cuda")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for k in range(0, len(xt), bs):
            b = perm[k:k + bs]
            xb, yb = xt[b].to(device, non_blocking=True), yt[b].to(device, non_blocking=True)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = lossf(net(xb).float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"    epoch {ep + 1}/{epochs} train loss {tot / len(xt):.4f}")
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for k in range(0, len(xp), 32):
            out.append(torch.sigmoid(net(xp[k:k + 32].to(device)).float()).cpu().numpy())
    return np.concatenate(out)
