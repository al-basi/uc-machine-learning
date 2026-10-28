"""E0129: 6-seed per-plant member = equal logit average of E0124 (seeds 0-2) and E0128 (seeds 3-5) OOF predictions
(and holdout / test predictions when both exist). Same as running E0124 with seeds 0-5."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from pathlib import Path
from tools.run_exp import load_data, find_exp
from src.train import micro_auc, per_unit_auc

out = Path('experiments/E0129_lgbm124_6seeds'); (out / 'artifacts').mkdir(exist_ok=True)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
D = load_data(Path('data')); Y = D['Y'].reshape(len(D['Y']), -1)
res = {}
for name in ('oof.parquet', 'holdout_pred.parquet', 'test_pred.parquet'):
    fs = [find_exp(e) / 'artifacts' / name for e in ('E0124', 'E0128')]
    if not all(f.exists() for f in fs):
        continue
    a, b = (pd.read_parquet(f).set_index('Run No') for f in fs)
    b = b.loc[a.index]
    avg = 1 / (1 + np.exp(-(lg(a.to_numpy()) + lg(b.to_numpy())) / 2))
    df = pd.DataFrame(avg.astype(np.float32), columns=a.columns); df.insert(0, 'Run No', a.index.to_numpy())
    df.to_parquet(out / 'artifacts' / name)
    if name == 'oof.parquet':
        rn = a.index.to_numpy(); yrs = pd.DatetimeIndex(D['train_cases']['starttime']).year.to_numpy()[rn - 1]
        res['folds'] = {int(y): {'auc_seed_mean': micro_auc(Y[rn - 1][yrs == y], avg[yrs == y])} for y in (2019, 2020, 2021)}
        res['cv_mean'] = float(np.mean([v['auc_seed_mean'] for v in res['folds'].values()]))
        res['per_unit_auc'] = per_unit_auc(Y[rn - 1], avg)
    if name == 'holdout_pred.parquet':
        rn = a.index.to_numpy(); res['holdout_2022'] = micro_auc(Y[rn - 1], avg)
    if name == 'test_pred.parquet':
        df.to_csv(out / 'artifacts' / 'submission.csv', index=False, float_format='%.6f')
res.update(seed_std=None, runtime_min=0.0, hardware='local (average of E0124 + E0128)', note='cv_mean is the AUC of the 6-seed average')
json.dump(res, open(out / 'metrics.json', 'w'), indent=1, default=str)
print(json.dumps({k: res[k] for k in ('cv_mean', 'folds') if k in res}, default=str))
