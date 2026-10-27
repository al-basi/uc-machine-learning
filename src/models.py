"""Model wrappers with one interface:
    ds = model.dataset(key, X, y, case_idx)   # prepared training data, cached by key
    m  = model.fit(ds, seed)
    p  = model.predict(m, X, case_idx)        # probabilities, one per row
No work at import time.
"""
import numpy as np

from src.data import UNITS, H

NU = len(UNITS)


class LGBM:
    def __init__(self, cfg, names):
        import lightgbm as lgb
        self.lgb = lgb
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.cat = [c for c in cfg.get("categorical", ["unit_id"]) if c in names]
        self.names = names
        self._key, self._ds = None, None
        # optional: ON probability non-decreasing in the listed features (exact names or prefixes ending in "*")
        mono = cfg.get("monotone_increasing", [])
        if mono:
            hit = lambda nm: any(nm.startswith(m[:-1]) if m.endswith("*") else nm == m for m in mono)  # noqa: E731
            self.params["monotone_constraints"] = [1 if hit(nm) else 0 for nm in names]
            self.params.setdefault("monotone_constraints_method", "intermediate")

    def dataset(self, key, X, y, case_idx):
        # bins are computed on the training rows of this fit only
        if key != self._key:
            self._ds = self.lgb.Dataset(X, label=y, feature_name=self.names, categorical_feature=self.cat,
                                        params={"max_bin": self.params.get("max_bin", 255), "verbose": -1,
                                                "num_threads": self.params.get("num_threads", 0)},
                                        free_raw_data=True)
            self._ds.construct()
            self._key = key
        return self._ds

    def fit(self, ds, seed):
        p = dict(self.params, objective="binary", bagging_seed=seed, feature_fraction_seed=seed,
                 extra_seed=seed, verbose=-1)
        return self.lgb.train(p, ds, num_boost_round=self.rounds)

    def predict(self, m, X, case_idx):
        return m.predict(X, num_threads=self.params.get("num_threads", 0))


class LGBMPerPlant:
    """One LightGBM per plant (Tokke and Vinje models are shared by their units). Rows are routed by unit_id."""

    PLANT_OF_UNIT = np.array([0, 1, 1, 1, 1, 2, 3, 4, 4, 4, 5, 6, 7, 8])

    def __init__(self, cfg, names):
        self.base = LGBM(cfg, names)
        self.uid = names.index("unit_id")
        self.overrides = cfg.get("plant_rounds", {})

    def dataset(self, key, X, y, case_idx):
        if key != getattr(self, "_key", None):
            plant = self.PLANT_OF_UNIT[X[:, self.uid].astype(int)]
            self._ds = {}
            for p in range(9):
                m = plant == p
                self.base._key = None
                self._ds[p] = self.base.dataset((key, p), X[m], y[m], case_idx)
            self._key = key
        return self._ds

    def fit(self, ds, seed):
        return {p: self.base.fit(d, seed) for p, d in ds.items()}

    def predict(self, m, X, case_idx):
        plant = self.PLANT_OF_UNIT[X[:, self.uid].astype(int)]
        out = np.empty(len(X), np.float64)
        for p, booster in m.items():
            idx = np.flatnonzero(plant == p)
            out[idx] = self.base.predict(booster, X[idx], case_idx)
        return out


class XGB:
    def __init__(self, cfg, names):
        import xgboost as xgb
        self.xgb = xgb
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.names = names
        self._key, self._ds = None, None

    def dataset(self, key, X, y, case_idx):
        if key != self._key:
            self._ds = None
            self._ds = self.xgb.QuantileDMatrix(X, label=y, feature_names=self.names,
                                                max_bin=self.params.get("max_bin", 256))
            self._key = key
        return self._ds

    def fit(self, ds, seed):
        p = dict(self.params, objective="binary:logistic", seed=seed, tree_method="hist")
        return self.xgb.train(p, ds, num_boost_round=self.rounds)

    def predict(self, m, X, case_idx):
        return m.predict(self.xgb.DMatrix(X, feature_names=self.names))


class Prior:
    """Reference: mean ON rate per (unit, hour in horizon) on the training cases."""

    def __init__(self, cfg, names):
        pass

    def dataset(self, key, X, y, case_idx):
        return y.reshape(len(case_idx), NU * H).mean(0)

    def fit(self, ds, seed):
        return ds

    def predict(self, m, X, case_idx):
        return np.tile(m, len(case_idx))


class UnitLogit:
    """Logistic regression per unit on a few features (standardised on the training rows)."""

    def __init__(self, cfg, names):
        self.cols = [names.index(c) for c in cfg["features"]]
        self.uid = names.index("unit_id")
        self.C = cfg.get("C", 1.0)
        self.max_rows = cfg.get("max_rows_per_unit", 300000)

    def dataset(self, key, X, y, case_idx):
        return (X[:, self.cols], X[:, self.uid].astype(int), y)

    def fit(self, ds, seed):
        from sklearn.linear_model import LogisticRegression
        Xf, u, y = ds
        rng = np.random.default_rng(seed)
        models = {}
        for k in range(NU):
            idx = np.flatnonzero(u == k)
            if len(idx) > self.max_rows:
                idx = rng.choice(idx, self.max_rows, replace=False)
            mu, sd = Xf[idx].mean(0), Xf[idx].std(0) + 1e-6
            lr = LogisticRegression(C=self.C, max_iter=500).fit((Xf[idx] - mu) / sd, y[idx])
            models[k] = (mu, sd, lr)
        return models

    def predict(self, m, X, case_idx):
        Xf, u = X[:, self.cols], X[:, self.uid].astype(int)
        out = np.empty(len(X), np.float64)
        for k, (mu, sd, lr) in m.items():
            idx = np.flatnonzero(u == k)
            out[idx] = lr.predict_proba((Xf[idx] - mu) / sd)[:, 1]
        return out


class LGBMLinThr:
    """LightGBM plus fold-fitted threshold features. Per unit, a logistic regression of the label on price and the
    end water values of the 9 groups is fitted on the training rows of each fit only (every `lr_stride`-th row).
    Its logit divided by the price coefficient is price minus a learned linear threshold (EUR/MWh), a per-unit
    generalisation of the hand-made mixed thresholds. Appended as column `linthr_m` (and `linthr_z`, the logit)."""
    WV_COLS = ["wve_Kjelavatn", "wve_Foersvatn", "wve_Totak", "wve_Botnedalsvatn", "wve_Songavatn", "wve_Vatjern",
               "wve_Vinjevatn", "wve_Bandak", "wve_Byrtevatn"]

    def __init__(self, cfg, names):
        self.cols = [names.index(c) for c in ["price"] + self.WV_COLS]
        self.uid = names.index("unit_id")
        self.stride = cfg.get("lr_stride", 4)
        self.C = cfg.get("lr_C", 1.0)
        self.base = LGBM(cfg, names + ["linthr_m", "linthr_z"])
        self._key, self.coef = None, None

    def _extra(self, X):
        u = X[:, self.uid].astype(int)
        F = X[:, self.cols].astype(np.float64)
        b0, b = self.coef
        z = b0[u] + np.einsum("ij,ij->i", F, b[u])
        m = z / np.maximum(b[u, 0], 1e-6)
        return np.column_stack([m, z]).astype(np.float32)

    def dataset(self, key, X, y, case_idx):
        if key != self._key:
            from sklearn.linear_model import LogisticRegression
            u = X[:, self.uid].astype(int)
            b0, b = np.zeros(NU), np.zeros((NU, len(self.cols)))
            for k in range(NU):
                idx = np.flatnonzero(u == k)[::self.stride]
                F = X[idx][:, self.cols].astype(np.float64)
                mu, sd = F.mean(0), F.std(0) + 1e-6
                lr = LogisticRegression(C=self.C, max_iter=1000).fit((F - mu) / sd, y[idx])
                b[k] = lr.coef_[0] / sd
                b0[k] = lr.intercept_[0] - (lr.coef_[0] * mu / sd).sum()
            self.coef = (b0, b)
            self.base._key = None
            self.base.dataset(key, np.hstack([X, self._extra(X)]), y, case_idx)
            self._key = key
        return self.base._ds

    def fit(self, ds, seed):
        return self.base.fit(ds, seed)

    def predict(self, m, X, case_idx):
        return self.base.predict(m, np.hstack([X, self._extra(X)]), case_idx)


class CatB:
    """CatBoost (symmetric trees). unit_id is used as a numeric feature (CatBoost needs integer/string categories).
    task_type GPU is used only when the config asks for it; the notebook path is CPU."""

    def __init__(self, cfg, names):
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.names = names
        self._key, self._ds = None, None

    def dataset(self, key, X, y, case_idx):
        if key != self._key:
            from catboost import Pool
            self._ds = Pool(X, label=y, feature_names=self.names)
            self._key = key
        return self._ds

    def fit(self, ds, seed):
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=self.rounds, random_seed=seed, verbose=0, allow_writing_files=False,
                               **self.params)
        return m.fit(ds)

    def predict(self, m, X, case_idx):
        return m.predict_proba(X, thread_count=self.params.get("thread_count", -1))[:, 1]


def make_model(cfg, names):
    return {"lgbm": LGBM, "lgbm_per_plant": LGBMPerPlant, "xgb": XGB, "prior": Prior, "unit_logit": UnitLogit,
            "lgbm_linthr": LGBMLinThr, "catboost": CatB}[cfg["type"]](cfg, names)
