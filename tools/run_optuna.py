"""Optuna study for LightGBM hyperparameters on the purged dev folds.

    python tools/run_optuna.py E0031 --trials 40 [--hours 5]

Objective: mean micro AUC over the dev folds (2020, 2021, 2019 in this order), seed 0, features of the base
experiment (config key base_exp). After each fold the running mean is reported and a MedianPruner can stop the
trial. Storage: experiments/optuna.db (SQLite) so the study resumes after a crash. Every trial's params, value,
fold scores and wall time are written to experiments/<EXP>/trials.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import unit_static, build_matrix  # noqa: E402
from src.folds import make_folds  # noqa: E402
from src.train import case_rows, micro_auc  # noqa: E402
from src.models import make_model  # noqa: E402
from tools.run_exp import load_data, find_exp, hardware  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--hours", type=float, default=5.0)
    a = ap.parse_args()
    exp_dir = find_exp(a.exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    base = yaml.safe_load((find_exp(cfg["base_exp"]) / "config.yaml").read_text())
    D = load_data(ROOT / "data")
    S = unit_static(D["topology"])
    X, names = build_matrix(D["T"], S, base["features"]["groups"], base["features"].get("params", {}))
    Y = D["Y"]
    yrow = Y.reshape(-1).astype(np.float32)
    _, _, folds = make_folds(D["train_cases"]["starttime"])
    order = {2020: 0, 2021: 1, 2019: 2}
    folds = sorted(folds, key=lambda f: order[f[2]])
    # binned datasets are built once per fold; LightGBM's max_bin is fixed so they can be reused across trials
    import lightgbm as lgb
    dsets = {}
    for tr, va, y in folds:
        dsets[y] = lgb.Dataset(X[case_rows(tr)], label=yrow[case_rows(tr)], feature_name=names,
                               categorical_feature=["unit_id"], params={"max_bin": 255, "verbose": -1}, free_raw_data=True)
        dsets[y].construct()
    trials_csv = exp_dir / "trials.csv"

    def objective(trial):
        t0 = time.time()
        lr = trial.suggest_float("learning_rate", 0.03, 0.15, log=True)
        params = {
            "learning_rate": lr,
            "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 5000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 1e-4, 1.0, log=True),
            "max_bin": 255, "num_threads": cfg.get("num_threads", 16),
        }
        rounds = int(round(cfg.get("lr_rounds_product", 40.0) / lr))
        trial.set_user_attr("num_boost_round", rounds)
        model = make_model({"type": "lgbm", "num_boost_round": rounds, "params": params}, names)
        scores = []
        for k, (tr, va, y) in enumerate(folds):
            m = model.fit(dsets[y], 0)
            scores.append(micro_auc(Y[va], model.predict(m, X[case_rows(va)], va)))
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                _log(trials_csv, trial, params, rounds, scores, time.time() - t0, "pruned")
                raise optuna.TrialPruned()
        _log(trials_csv, trial, params, rounds, scores, time.time() - t0, "complete")
        return float(np.mean(scores))

    storage = f"sqlite:///{(ROOT / 'experiments' / 'optuna.db').as_posix()}"
    study = optuna.create_study(study_name=a.exp_id, storage=storage, direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=cfg.get("sampler_seed", 0), n_startup_trials=10),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))
    if len(study.trials) == 0:
        # the current hand-set parameters as the first trial, so the study starts from a known reference
        study.enqueue_trial({"learning_rate": 0.1, "num_leaves": 127, "min_data_in_leaf": 500, "feature_fraction": 0.8,
                             "bagging_fraction": 0.7, "lambda_l2": 1.0, "min_gain_to_split": 1e-4})
        for extra in cfg.get("enqueue_extra", []):   # e.g. the best trial of an earlier study
            study.enqueue_trial(extra)
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, a.trials - done), timeout=a.hours * 3600)
    best = study.best_trial
    out = {"best_value": best.value, "best_params": best.params, "best_rounds": best.user_attrs["num_boost_round"],
           "n_trials": len(study.trials),
           "n_complete": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
           "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
           "hardware": hardware(), "objective": "mean dev AUC over 2019/2020/2021, seed 0, features of " + cfg["base_exp"]}
    (exp_dir / "optuna_result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


def _log(path, trial, params, rounds, scores, secs, state):
    row = {"trial": trial.number, "state": state, **params, "num_boost_round": rounds,
           **{f"fold{i}": s for i, s in enumerate(scores)}, "mean": float(np.mean(scores)), "minutes": secs / 60}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"trial {trial.number} {state}: {np.mean(scores):.5f} folds {[round(s, 5) for s in scores]} "
          f"rounds {rounds} ({secs / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
