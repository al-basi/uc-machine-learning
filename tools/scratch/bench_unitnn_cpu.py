"""Time unit-NN training steps on CPU (4 threads) for the E0202 and E0203 nets, real batch shape."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from src.nn import build_unit_net
torch.set_num_threads(4)
F, bs, n_cases = 193, 8, 2922
for name, net_cfg, epochs in [("E0202", dict(width=128, gru=128, layers=2, dropout=0.1), 30),
                              ("E0203", dict(width=192, gru=192, layers=2, dropout=0.15), 50)]:
    torch.manual_seed(0)
    net = build_unit_net(F, **net_cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x = torch.randn(bs, 14, 168, F); y = (torch.rand(bs, 14, 168) > 0.5).float()
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(2):
        opt.zero_grad(); lossf(net(x), y).backward(); opt.step()
    t = time.time(); k = 10
    for _ in range(k):
        opt.zero_grad(); lossf(net(x), y).backward(); opt.step()
    step = (time.time() - t) / k
    per_seed_h = step * np.ceil(n_cases / bs) * epochs / 3600
    print(f"{name}: {step:.2f} s/step -> {per_seed_h:.2f} h per seed full fit, {3 * per_seed_h:.2f} h for 3 seeds", flush=True)
