"""Model wrappers with one interface:
    ds = model.dataset(key, X, y, case_idx)   # prepared training data, cached by key
    m  = model.fit(ds, seed)
    p  = model.predict(m, X, case_idx)        # probabilities, one per row
No work at import time.
"""
import numpy as np

from src.data import UNITS, H

NU = len(UNITS)
N_TRAIN_CASES = 2922  # training cases 2015-2022, in time order


class LGBM:
    def __init__(self, cfg, names):
        import lightgbm as lgb
        self.lgb = lgb
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.cat = [c for c in cfg.get("categorical", ["unit_id"]) if c in names]
        self.names = names
        self._key, self._ds = None, None
        self.recency = float(cfg.get("recency_weight", 0.0))       # row weight 1 + recency * (case index / N_TRAIN_CASES)
        self.case_w = None                                         # optional per-case weights, set by tools/run_exp.py
        self.every = int(cfg.get("train_every_hours", 1))          # train on every n-th hour, shifted one hour per case
        # optional: ON probability non-decreasing in the listed features (exact names or prefixes ending in "*")
        mono = cfg.get("monotone_increasing", [])
        if mono:
            hit = lambda nm: any(nm.startswith(m[:-1]) if m.endswith("*") else nm == m for m in mono)  # noqa: E731
            self.params["monotone_constraints"] = [1 if hit(nm) else 0 for nm in names]
            self.params.setdefault("monotone_constraints_method", "intermediate")

    def dataset(self, key, X, y, case_idx):
        # bins are computed on the training rows of this fit only
        if key != self._key:
            w = None
            if self.recency:                                       # cases are in time order: later cases weigh more
                w = np.repeat(1 + self.recency * np.asarray(case_idx, float) / N_TRAIN_CASES, NU * H).astype(np.float32)
            if self.case_w is not None:
                w = np.repeat(self.case_w[np.asarray(case_idx)], NU * H).astype(np.float32)
            if self.every > 1:
                i = np.arange(len(X))
                keep = (i % H + i // (NU * H)) % self.every == 0
                X, y, w = X[keep], y[keep], None if w is None else w[keep]
            self._ds = self.lgb.Dataset(X, label=y, weight=w, feature_name=self.names, categorical_feature=self.cat,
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


class LGBMLevel:
    """Two-stage LightGBM aimed at the weekly ON level. Stage 1: per (case, unit), a LightGBM regression (cross
    entropy on the weekly ON fraction) on the weekly means of the hourly features. It is fitted on the training cases
    of each fit only; the training rows get out-of-fold stage-1 predictions from `level_folds` contiguous case blocks
    (cases are in time order, so the blocks are time periods), new rows the average of the block models. Stage 2: the
    hourly model (LightGBM, or XGBoost with level_base: xgb) with the stage-1 logit appended as column `level_z`
    (same value for all hours of a case-unit). With `level_offset: true` (LightGBM only) the stage-1 logit is also the
    starting score of stage 2, so its trees model the hourly deviation from the weekly level. With `level_rank: true`
    a second column `level_rank_m` = (price rank of the hour within the week, 0..1) - (1 - stage-1 ON fraction) is
    added: positive when the hour is among the predicted number of most expensive hours. With `level_day: true` a
    second stage-1 model predicts the daily ON fraction per (case, unit, day) from the daily and weekly feature means
    and the day index (same out-of-fold blocks); its logit is the column `level_zd` (same value for the 24 hours).
    With `level_cross: true` the 14 stage-1 logits of the case (all units, same order) are appended as `level_u*`,
    so each unit sees the predicted weekly levels of the other units (system context, predictions only)."""

    def __init__(self, cfg, names):
        import lightgbm as lgb
        self.lgb = lgb
        self.k = int(cfg.get("level_folds", 5))
        self.lp = dict(cfg.get("level_params", {"learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 50,
                                                "feature_fraction": 0.7, "bagging_fraction": 0.8,
                                                "bagging_freq": 1, "lambda_l2": 1.0}))
        self.lrounds = int(cfg.get("level_rounds", 600))
        self.nthr = cfg["params"].get("num_threads", cfg["params"].get("nthread", 0))
        base = {"lgbm": LGBM, "xgb": XGB, "catboost": CatB}[cfg.get("level_base", "lgbm")]  # stage-2 model family
        self.rank = bool(cfg.get("level_rank", False))
        self.ip = names.index("price")
        self.base = base(cfg, names + ["level_z"] + (["level_rank_m"] if self.rank else []))
        self.offset = bool(cfg.get("level_offset", False))
        self.quant = bool(cfg.get("level_quantiles", False))       # stage 1 also sees the 25 / 75 % weekly quantiles
        self.day = bool(cfg.get("level_day", False))
        self.cross = bool(cfg.get("level_cross", False))
        if self.cross:
            self.base = base(cfg, names + ["level_z"] + [f"level_u{u}" for u in range(NU)])
        if self.day:
            self.base = base(cfg, names + ["level_z"] + (["level_rank_m"] if self.rank else []) + ["level_zd"])
        self._key, self.lms = None, None

    def _agg(self, X, chunk=64):
        n = len(X) // (NU * H)
        X4 = X.reshape(n, NU, H, -1)
        if not self.quant:
            return X4.mean(2).reshape(n * NU, -1)
        out = []
        for i in range(0, n, chunk):                                # chunks keep the sort copy small
            c = X4[i:i + chunk]
            q = np.quantile(c, [0.25, 0.75], axis=2).astype(np.float32)
            out.append(np.concatenate([c.mean(2), q[0], q[1]], -1).reshape(-1, 3 * X.shape[1]))
        return np.concatenate(out)

    def _agg_day(self, X):
        n = len(X) // (NU * H)
        X5 = X.reshape(n * NU, 7, H // 7, -1)
        D = X5.mean(2)                                                   # (case-unit, day, F)
        W = np.broadcast_to(D.mean(1, keepdims=True), D.shape)
        d = np.broadcast_to(np.arange(7, dtype=np.float32)[None, :, None], (len(D), 7, 1))
        return np.concatenate([D, W, d], -1).reshape(n * NU * 7, -1).astype(np.float32)

    def _level_fit(self, A, t, seed=0):
        p = dict(self.lp, objective="cross_entropy", verbose=-1, seed=seed, num_threads=self.nthr)
        return self.lgb.train(p, self.lgb.Dataset(A, label=t), num_boost_round=self.lrounds)

    def _with_level(self, X, z):
        zr = np.repeat(z.astype(np.float32), H)[:, None]
        cols = [X, zr]
        if self.cross:
            Z = np.repeat(z.reshape(-1, NU).astype(np.float32), NU * H, 0)    # (case x unit x hour, 14)
            cols.append(Z)
        if self.rank:
            P = X[:, self.ip].reshape(-1, H)                               # (case-unit, hour)
            r = (P.argsort(1).argsort(1) / (H - 1)).astype(np.float32).reshape(-1, 1)
            cols.append(r - (1 - 1 / (1 + np.exp(-zr))))
        if self.day:
            cols.append(np.repeat(self._zd.astype(np.float32), H // 7)[:, None])
        return np.hstack(cols)

    def dataset(self, key, X, y, case_idx):
        if key != self._key:
            A = self._agg(X)
            t = y.reshape(-1, H).mean(1)
            n = len(A) // NU
            blocks = np.array_split(np.arange(n), self.k)
            z = np.zeros(len(A))
            self.lms = []
            for b in blocks:
                rows = (b[:, None] * NU + np.arange(NU)).ravel()
                tr = np.setdiff1d(np.arange(len(A)), rows)
                m = self._level_fit(A[tr], t[tr])
                z[rows] = m.predict(A[rows], raw_score=True, num_threads=self.nthr)
                self.lms.append(m)
            if self.day:
                Ad, td = self._agg_day(X), y.reshape(-1, H // 7).mean(1)
                self._zd, self.dms = np.zeros(len(Ad)), []
                for b in blocks:
                    rows = (b[:, None] * NU * 7 + np.arange(NU * 7)).ravel()
                    tr = np.setdiff1d(np.arange(len(Ad)), rows)
                    m = self._level_fit(Ad[tr], td[tr])
                    self._zd[rows] = m.predict(Ad[rows], raw_score=True, num_threads=self.nthr)
                    self.dms.append(m)
            self.base._key = None
            self.base.dataset(key, self._with_level(X, z), y, case_idx)
            if self.offset:
                self.base._ds.set_init_score(np.repeat(z, H))
            self._key = key
        return self.base._ds

    def fit(self, ds, seed):
        return self.base.fit(ds, seed)

    def predict(self, m, X, case_idx):
        A = self._agg(X)
        z = np.mean([lm.predict(A, raw_score=True, num_threads=self.nthr) for lm in self.lms], 0)
        if self.day:
            Ad = self._agg_day(X)
            self._zd = np.mean([dm.predict(Ad, raw_score=True, num_threads=self.nthr) for dm in self.dms], 0)
        if self.offset:
            raw = m.predict(self._with_level(X, z), raw_score=True, num_threads=self.nthr) + np.repeat(z, H)
            return 1 / (1 + np.exp(-raw))
        return self.base.predict(m, self._with_level(X, z), case_idx)


def make_model(cfg, names):
    return {"lgbm": LGBM, "lgbm_per_plant": LGBMPerPlant, "xgb": XGB, "prior": Prior, "unit_logit": UnitLogit,
            "lgbm_linthr": LGBMLinThr, "catboost": CatB, "lgbm_level": LGBMLevel}[cfg["type"]](cfg, names)
