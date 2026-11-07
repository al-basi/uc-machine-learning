"""Does a year-level ON rate explained by case-level price / water value explain the NN shuffle-audit AUC per year?
For each dev year: fit, on the other training years (as in the folds), a 1-D regression of each year's ON rate on the
year's mean price; predict every validation case from its own mean price; score with the true labels."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.train import micro_auc
from src.folds import make_folds
from tools.run_exp import load_data
D = load_data(ROOT / "data")
Y = D["Y"]
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
mp = D["T"]["P"][:len(Y)].mean(1)
dev_idx, hold_idx, folds = make_folds(D["train_cases"]["starttime"])
for tr, va, year in folds:
    ys = np.unique(yr[tr])
    rate = np.array([Y[tr][yr[tr] == y].mean() for y in ys])
    lp = np.array([np.log(mp[tr][yr[tr] == y].mean()) for y in ys])
    b = np.polyfit(lp, rate, 1)
    pred = np.polyval(b, np.log(np.maximum(mp[va], 1e-3)))
    auc = micro_auc(Y[va].reshape(len(va), -1), np.repeat(pred[:, None], Y.shape[1] * Y.shape[2], 1))
    print(year, "train years", ys.tolist(), "slope", round(b[0], 3), "AUC of year-rate-from-price", round(auc, 4),
          "| AUC of raw case mean price", round(micro_auc(Y[va].reshape(len(va), -1), np.repeat(mp[va][:, None], 2352, 1)), 4))
