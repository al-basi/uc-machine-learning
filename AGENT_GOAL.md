# AGENT_GOAL: TDT4173 unit commitment, autonomous run

You are Claude Code running unattended with full permissions on Alper's Windows machine (Git Bash), started in the folder `Moderne ML` so the project skills in `Moderne ML/.claude/skills/` load. The git repo is `uc-machine-learning/`: cd into it for all work; paths in this file are relative to the repo. Work through this file until a stop condition in section 2 is met. After any context compaction, restart or usage pause, re-read this file and `experiments/STATE.md` before doing anything else.

## Working method (Alper's requirements, apply throughout)

* Goal: the highest possible PRIVATE leaderboard performance through a rigorous, reproducible experimental workflow.
* Use the relevant installed Kaggle, machine learning, scientific research and critical thinking skills.
* Never optimise directly against the public leaderboard.
* Track every experiment: parameters, CV score, seed, runtime and artifacts (section 6).
* Fit all preprocessing only on the appropriate training folds.
* Prefer statistically credible improvements over noisy score gains (section 5).
* Save checkpoints and intermediate results so any run can resume after a crash or restart.
* Respect competition rules and compute budgets (section 3).
* Explain the reasoning behind each major experimental decision in the experiment's notes.md and in PLAN.md.
* Start by inspecting the competition and writing a prioritized experimental plan (section 11, phase 0). Do not launch expensive training jobs (IDUN GPU jobs, cloud VMs, Optuna studies longer than about 1 hour) before the plan, the baseline and the notebook system exist.

## 0. Filled in by Alper before starting

* KAGGLE_COMPETITION: `machine-learning-task-tdt-4173-2026` (submit with `kaggle competitions submit -c machine-learning-task-tdt-4173-2026 -f <file> -m "<message>"`)
* GROUP_VM: `tdt4173-<NN>.idi.ntnu.no` (or `none`)
* TEAM_HEADER for notebooks: `<full names>`, `<student IDs from student card>`, Kaggle team name `[<group nr>] <team name>`
* HARD_STOP: 2026-11-04 18:00 Europe/Oslo (the team needs 5 to 8 Nov for the report and hand-in; deadline is 8 Nov 22:00, strict)

## 1. Goal

The team wants an A. Make Kaggle submissions for the TDT4173 unit commitment competition that score at least 0.990 micro ROC AUC on Kaggle without overfitting, then keep improving until we beat enough Virtual Teams (VTs) for an A. Save every attempt. Every submitted attempt must have a self contained notebook that reproduces it, because the hand-in needs notebooks.

How grading works (this decides everything):
* The grade is the number of VTs beaten on the PRIVATE leaderboard. Beating 0 VTs fails the course. Public rank counts for nothing.
* Base points = 41 + 59 x (k - 1) / (N - 1), where k = VTs beaten and N = total number of VTs. A needs 89 or more. The report deductions (3 points each) are handled by the team, so aim for base points of at least 89: k - 1 >= 48 x (N - 1) / 59. Example: with N = 10 VTs, an A needs k = 9 (93 points); k = 8 gives 87, a B. Count N from the leaderboard, compute the k needed, and write both in STATE.md.
* Public LB = test cases from 2023. Private LB = test cases from 2024. The public score is a one year estimate of a different year.
* Leaderboard on 27 Oct: VT1 = 0.99040, VT2 = 0.99022 on public, with many teams around 0.990 and neighbouring ranks only about 0.00005 apart. Read the full leaderboard (`kaggle competitions leaderboard -c <slug> --show` or the website) and record every VT and its score in STATE.md. There may be stronger VTs higher up.
* At this resolution public LB noise is larger than the gaps between ranks. Choosing by public LB is how teams fall on private. Choose by CV.

Milestones:
* M1 (pass, must reach): a valid submission above the weakest VT on public (VT2 at 0.99022 on 27 Oct, unless a weaker one exists).
* M2: a valid submission at or above 0.990 on public and above VT1.
* M3 (A): a valid submission above the k-th strongest VT needed for an A (see the formula above), with margin, because private will reshuffle close scores.
* After M3: keep improving robustness and margin until a stop condition.

"Valid" means all of these hold for the experiment (section 5 has details):
1. Its gain over its parent is real on dev CV: mean over 3 seeds, at least max(0.0002, 2 x seed std), and positive in at least 2 of the 3 dev folds.
2. The locked 2022 holdout does not get worse compared to the previous best candidate.
3. It passes the leakage audit in section 5.
4. Its notebook passes the reproduction test in section 7.

Be honest. A leak that produces a high score is a failure, not a success. Never fake, round up or cherry pick results. If something is unclear, write the question to STATE.md and continue with the safest reading.

## 2. Stop conditions

Stop at the first of:
* HARD_STOP is reached.
* M3 is reached AND two diverse valid candidates exist (different model family or clearly different feature set, both notebooks verified) AND 25 consecutive experiments since the last real gain have failed to improve dev CV. A plateau before M3 is not a reason to stop: switch idea family (section 9) and continue.

Before stopping, write `experiments/FINAL_REPORT.md` (section 10), update STATE.md, commit and push the branch.

## 3. Hard rules

Git
* The working tree has uncommitted changes on main (`src/config.py`, `src/split.py`, `notebook/01_Explore.ipynb`, and this file). Never discard them. Run `git switch -c agent/auc99`, then commit them as the first commit: `chore: carry over local WIP`.
* Work only on `agent/auc99`. Never commit to main, never force push, never rewrite history. Push `agent/auc99` to origin after every 5 commits as backup.
* Do not delete or rewrite other people's files. Put new code in `src/`, `tools/` and `experiments/`. If an existing file must change, make a separate commit that says why.

Data and leakage
* Use only the provided data: `data/kernel`, `data/extended`, `data/prediction_mapping.csv`, `data/sample_submission.csv`. No external data. Allowed downloads: Python packages, Claude skills and plugins.
* Never use `total_calculation_time` (exists only in train).
* Never use labels from other cases as features. Test cases have no labels, and neighbouring cases share 144 of 168 hours.
* Fit every scaler, encoder, calibrator, feature selector and blend weight on training folds only.
* Within-week volumes: `Historical_volume_2015_2024.csv` has the realised storage at the start of every day, also for days inside each test week. This is provided data covering the test period, the VTs use the same data, so it is allowed. Mark every feature that uses volume after the case start day with `uses_future_volume=true` in config and registry, run one ablation without it for the report, and describe it openly in REPORT_NOTES.md.

Kaggle
* At most 3 submissions per day for this agent, and never more than half the daily limit (teammates need the rest). Read the limit from the competition page.
* Submit only valid improvements or final candidates. Message format: `<EXP_ID> <short git hash> cv=<dev cv mean>`.
* Never choose between experiments by public LB when their dev CV differs by less than the noise threshold in section 5.
* Never select the final 2 submissions on Kaggle. Recommend them in FINAL_REPORT.md; the team selects.

Secrets and money
* Never write passwords, tokens or keys into any file, notebook, commit, log or message. Use existing logins only: `kaggle` CLI, `ssh idun` (key based), `gcloud`, `az`. If a login is missing or fails, skip that resource, note it in STATE.md and continue. Never try to obtain or guess credentials.
* Cloud credits are small (Google about 50 USD, Azure about 100 USD face value). Use cloud only when a needed job clearly benefits, and only through an already authenticated CLI. Stop creating resources at 80 % of the remaining credit per provider; check spend before every creation. Tag everything `tdt4173-agent`, prefer spot or preemptible, shut down and delete when idle, and log every resource in `experiments/CLOUD_LOG.md` (created, type, cost per hour, deleted). Free compute first: local, IDUN, group VM.

Skills and plugins
* Installed skills and when to use them:

  | Phase | Skill | Location |
  |---|---|---|
  | 0 | `kaggle` (main workflow) | `../.claude/skills/kaggle/` |
  | 0 | `kaggle-validation`, `kaggle-adversarial-validation` | `../.claude/skills/` |
  | 0, 2 | `scientific-critical-thinking` | `~/.claude/skills/` |
  | 1 | `kaggle-baselines`, `ml-experiment-tracking` | `../.claude/skills/` |
  | 2 | `exploratory-data-analysis`, `statistical-analysis` | `~/.claude/skills/` |
  | 2 | `kaggle-feature-engineering`, `kaggle-optuna`, `kaggle-stacking`, `kaggle-hill-climbing` | `../.claude/skills/` |

* All `kaggle-*` skills except `kaggle` have `disable-model-invocation: true`, so the Skill tool cannot load them. Read their `SKILL.md` directly with the Read tool when you reach the matching phase, and follow them.
* The `kaggle` main skill may ask intake questions. Answer them from this file; never wait for user input.
* This file wins over any skill when they conflict:
  * CV is the purged year folds in section 5. Never KFold, StratifiedKFold, random splits, or TimeSeriesSplit without the 7 day purge.
  * No W&B, Neptune or other hosted trackers that need accounts. MLflow only as a local file store (`mlruns/`, gitignored). `registry.csv` and the experiment folders stay the source of truth.
  * GPU only code (cuDF, CuPy) is optional. Everything in a final notebook needs a CPU path.
  * Hill climbing, Optuna blend weights and stacking: fit on OOF predictions from the same purged folds, accept only gains that pass the noise threshold, and always compare with a plain average.
  * Adversarial validation will show high AUC because test years differ. Use it to find year identifying features and replace them with regime invariant versions, not to drop features blindly.
* Use `statistical-analysis` for paired comparisons across folds and seeds when deciding if a gain is real.
* You may install more skills or plugins. Read their SKILL.md and scripts first, and skip anything that asks for credentials or downloads binaries from unknown hosts. Useful extra: K-Dense `shap` for the interpretation section (`npx skills add https://github.com/k-dense-ai/claude-scientific-skills --skill shap`). Log installs in STATE.md.

## 4. Facts about the task

Verified from the repo and course documents:
* Task: predict P(ON) for 14 generating units x 168 hours for each daily one week scheduling case in the Tokke-Vinje system (17 reservoirs, 9 plants). Labels are SHOP v17.17.0 decisions. Metric: micro ROC AUC over all cells (`src/kaggle_metric.py`).
* Train: 2,922 cases, 2015-01-01 to 2022-12-31. Test: 725 cases, 2023-01-01 to 2024-12-25. `data/prediction_mapping.csv` maps `Run No` to `starttime`.
* Submission: one row per test case, `Run No` plus columns `result_committed_<Plant>_<Unit>_t<0..167>`, exactly the columns and order of `data/sample_submission.csv`. Values in [0, 1].
* Water value: for a case starting at day d, the end-of-horizon water value is the value at d+7 00:00.
* Volume: storage at the start of each day per reservoir. Hyljelihyl and Vatjern are fixed at 50 % (no records).
* Min volume (3 reservoirs) and min flow (6 rivers) constraints are hourly; 0 means no restriction.
* `src/config.py` loads all data at import. `src/split.py` gives dev folds for VAL_YEARS 2019, 2020, 2021 and a test year 2022, with GAP_DAYS = 7 purge around each held out year.
* `requirements.txt` is UTF-16 encoded (PowerShell `pip freeze`). Regenerate it as UTF-8 with pinned versions.
* Local env: `.venv` (Windows, Python 3.14, pandas 3, numpy 2.5, lightgbm 4.7).
* Course material in `..` (parent folder): `../Lectures/*.pdf` (EDA, feature engineering, model interpretation, time series, predictor practice, project intro) and the reproducibility lecture. Skim them for what the graders expect in the report.
* The provided `notebook/schedule_visualization.ipynb` points at an old file name; labels are in `data/kernel/Unit_commitment_decisions.csv`.

Checked on 27 Oct in a sandbox on the same data (re-run in the project to confirm before using in the report):
* Price is hourly until autumn 2025 and quarter hourly after; resample to hourly. Volume and water value run to 2025-01-01, so day+7 exists for the last test case (2024-12-25). No missing values in price, volume, water value or labels.
* ON rate 0.516 overall. Per unit from 0.26 (Vinje_G3) to 0.75 (Lio_G1). Per year from 0.34 (2022) to 0.63 (2018), so 2022 is a different regime.
* Switches per unit per week from 0.49 (Haukeli_G1) to 3.6 (Vinje_G3). All-on weeks up to 58 % (Lio_G1), all-off weeks up to 42 % (Vinje_G3).
* Consecutive cases agree on 87.8 % of their 144 shared unit hours, so random KFold leaks.
* Folds from `src/split.py`: dev 2,551 cases. 2019: train 2,174 / val 365. 2020: train 2,173 / val 366. 2021: train 2,186 / val 359. Holdout 2022: 365 cases.
* Tokke unit patterns (order G1 G2 G3 G4): 1111 46.0 %, 0000 32.8 %, 1000 10.4 %, 1010 5.1 %, 1011 3.6 %, 1110 1.8 %. So the order G1, G3, G4, G2 holds about 98 % of the time. Vinje (G1 G2 G3): 000 51.4 %, 111 25.9 %, 110 16.1 %, 100 6.6 %, so G1, G2, G3 holds 99.9 %. Probabilities should be (softly) nested.
* Topology (plant: intake, then outlet): Hogga: Bandak. Tokke: Vinjevatn, then Bandak. Lio: Byrtevatn, then river r_Vest_Vassdraget. Byrte: Botnedalsvatn, then Byrtevatn. Vinje: Vaamarvatn, then Vinjevatn. Haukeli: Vatjern, then Vinjevatn. Songa: Songavatn and Bitdalsvatn through tunnels, then Totak. Kjela: Foersvatn, then Hyljelihyl. Vesle Kjela: Kjelavatn, then Foersvatn. Tunnels: Totak to Vaamarvatn, Venemo to Totak, Bordalsvatn to Foersvatn. Vatjern and Hyljelihyl volumes are fixed at 50 %, so Haukeli's intake has no volume signal.
* Generator p_min, p_max, start and stop costs are in the YAML under `model.generator`.
* The existing `notebook/01_Explore.ipynb` only loads data; there is no earlier EDA to reuse. Reusable code: `src/config.py` (loading), `src/split.py` (purged year folds), `src/kaggle_metric.py` (official metric).
* The Kaggle overview page could not be read from outside; read it (rules, daily submission limit) with your own access.

Hints from earlier quick checks (re-verify before relying on them):
* Raw price levels shift a lot between years (mean EUR/MWh: 2020 about 9, 2022 about 211, 2023 about 79, 2024 about 50). Price relative to water value transfers between years.
* Price / water value of the intake reservoir at the end of the horizon had per unit AUC 0.78 to 0.99. Price alone 0.39 to 0.56.
* Labels are blocky (0.5 to 3.6 switches per unit per week). A 5 hour rolling mean of predictions did not help.
* A quick LightGBM with 17 features and no within-week volume features gave about 0.905 (2021) and 0.889 (2022). Teams on the leaderboard are at 0.990, so something big is missing from that baseline. The most likely candidate is the within-week volume trajectory (section 9, item 2). Test this first.

## 5. Validation and overfitting protocol

* Selection metric: dev CV = micro AUC on each of the 2019, 2020, 2021 folds from `src/split.py`, plus their mean. Also log per unit AUC.
* Fast screening on the 2021 fold only is fine, but nothing is kept without full dev CV.
* Noise threshold: before trusting small gains, measure seed variance of the current best (3 seeds). A gain is real only if it exceeds max(0.0002, 2 x seed std) and is positive in at least 2 of 3 folds.
* Locked holdout 2022: evaluate only experiments that pass the noise threshold on dev CV. Log every look in `experiments/HOLDOUT_LOG.md`. If dev CV improves but the holdout drops, treat the gain as overfit and record it as such.
* Public LB is a third, noisy check. Track dev CV versus public LB for every submission in SUBMISSIONS.md. If they disagree in sign by more than 0.0003 twice in a row, stop submitting and investigate before continuing.
* Hyperparameter search runs inside dev folds only. Log the number of trials. Prefer settings that are stable across folds and seeds over the single best trial.
* Final candidates: 3 seeds, report mean and std. Refit on all training cases (dev plus 2022) with the same config for the Kaggle submission, and do the same in the notebook.
* Micro AUC pools every cell, so scales must be comparable across units. Never rank transform per column. Blend in probability or logit space, and check per unit calibration of OOF predictions.
* Distribution shift: compare feature distributions for train versus 2023 and 2024 test inputs (adversarial validation). Prefer regime invariant features (ratios to water value, ranks within the week, fractions of capacity).
* Leakage audit, mandatory for any single change that adds 0.01 or more dev CV and for every final candidate. Write the result in the experiment's notes.md:
  1. For each new feature: which raw columns and which time window it uses, and confirmation that the same exists for test cases.
  2. Label shuffle test: shuffle labels between training cases; dev CV must fall to about 0.5.
  3. The gain must show up in every dev year, not only one.
  4. State `uses_future_volume`.

## 6. Experiment tracking (every attempt, no exceptions)

```
experiments/
  STATE.md         current best, milestones, VT scores, running jobs, cloud resources,
                   submissions used today, next ideas, open questions
  registry.csv     one row per attempt
  SUBMISSIONS.md   every Kaggle submission: date, exp id, commit, dev CV, holdout, public LB
  HOLDOUT_LOG.md
  CLOUD_LOG.md
  REPORT_NOTES.md  running notes grouped by report section
  E0001_<slug>/
    config.yaml    everything needed to rerun: features, model, params, seeds, data window
    metrics.json   dev CV per fold and mean, seed std, per unit AUC, holdout if looked,
                   runtime, hardware
    notes.md       hypothesis, the single change versus parent, result, kept or dropped,
                   leakage audit when required
    env.txt        pip freeze
    artifacts/     (gitignored) oof.parquet, test_pred.parquet, submission.csv, model files
    Short_notebook.ipynb   (every submitted attempt)
```

* `registry.csv` columns: exp_id, date, parent_id, git_commit, hypothesis, change, model_family, uses_future_volume, cv_2019, cv_2020, cv_2021, cv_mean, seed_std, holdout_2022, public_lb, runtime_min, hardware, status (kept, dropped, overfit, candidate), notes.
* IDs are sequential and never reused. Failed, dropped and overfit attempts are recorded too; the report must list every model tried.
* Each attempt changes one thing versus its parent.
* Commit after every attempt: `E0007: <change> | cv=0.99012`. Add `experiments/*/artifacts/` to `.gitignore`. Store predictions as float32 parquet. When IDUN is reachable, mirror candidate artifacts to `/cluster/work/alpery/uc-ml/`.

## 7. Notebook system (required for the hand-in)

Course rules for the two short notebooks: all code inside the notebook (no imports from `src/` or any local file), runs offline, starts from the raw data files, at most 12 h on a normal PC (4 CPU cores, 32 GB RAM), at most one modest GPU (state the model and software), only the steps needed for that prediction, no large data pasted into code, a few hard coded hyperparameters allowed (the report must say how they were found). Graders delete everything except the notebooks and `requirements.txt` before running. At least one notebook must reproduce the best selected score.

Build this before any other experiment:
1. Pipeline code lives in `src/` as plain functions with no work at import time.
2. `tools/build_notebook.py <EXP_ID>` writes `experiments/E####_*/Short_notebook.ipynb`: first cell TEAM_HEADER, then a `DATA_DIR` constant, fixed seeds, all thread counts set to 4, the needed `src` code inlined as cells with local imports removed, constants from config.yaml, training on all training cases, and writing `submission.csv`.
3. `tools/verify_notebook.py <EXP_ID>`: fresh venv from `requirements.txt`, network off, execute with `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1`, record wall time and peak RAM, then compare the output with the submitted file (same ids and columns, overall Spearman at least 0.999, small max absolute difference).
4. Reproduction machine, in order of preference: GROUP_VM (4 CPU, 32 GB, no GPU, same as the grader's "normal PC"); an IDUN Slurm job with `--cpus-per-task=4 --mem=32G` (one P100 for GPU notebooks); local with OMP, MKL and OpenBLAS threads set to 4. CPU notebooks must finish in under 6 h to leave margin for slower grader hardware.
5. Prove the system end to end on E0001 (build, verify, submit once) before starting the research loop.
6. At the end, copy the two recommended candidates to `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb` in the repo root and verify both again.

## 8. Compute

* Local machine: development loop.
* IDUN (NTNU HPC): `ssh idun` (key based alias, user alpery). Needs the NTNU network or VPN. First test with `ssh -o BatchMode=yes idun hostname`; if it fails, continue without IDUN and note it. Never compute on login nodes; use Slurm (`sinfo`, `sbatch`, `squeue`). Find the account with `sacctmgr show assoc user=alpery format=account`. Work in `/cluster/work/alpery/uc-ml`. Track job ids in STATE.md.
* GROUP_VM: 4 CPU, 32 GB, no GPU. Use for reproduction tests and extra CPU runs if reachable.
* Cloud: only under the caps in section 3.
* Any model in a final notebook must train and predict within the section 7 limits. Big compute is for search and CV, not for a final model nobody can rerun.

## 9. Research directions (roughly by expected payoff, adapt freely)

1. E0001 baseline: LightGBM on (case, unit, hour) rows, unit as categorical, current known features.
2. Within-week volume physics (flag `uses_future_volume`). Hypothesis: the daily volume change of each reservoir plus that day's inflow gives the water released per day; mapped to plants through the topology YAML, this gives implied daily discharge per plant and so roughly how many units ran each day. Spread each day's implied discharge over hours by price rank within the day (units run in the most expensive hours). Build these features, then check the gain in every dev year.
3. Water value economics: price / end water value of the intake reservoir, price / start water value, price minus water value, share of week hours with price above water value, position of the water value in the week's price distribution, unit thresholds using p_min, p_max and start cost from the YAML.
4. Weekly price shape: z score and rank within week and day, rolling stats, hours to next peak, hour in horizon (start and end effects).
5. Reservoir state and hydrology: fill fraction, headroom to max (spill risk), distance to min volume, weekly inflow versus headroom, upstream inflow.
6. Constraints: min flow and min volume active flags and values.
7. Structure: nested ordering for Tokke and Vinje (ordinal "number of units on" model or post hoc ordering), per plant models, per unit calibration before blending.
8. Optimiser imitation: a simple greedy or LP dispatch per case as a feature.
9. Other model families: XGBoost, CatBoost, a sequence model (1D CNN, BiGRU or small Transformer over 168 hours, 14 x 168 outputs) on an IDUN GPU, and logistic regression (a third predictor type for the report).
10. Blending in logit space with weights from dev OOF. Seed averaging.
11. Post processing for blockiness: HMM or Viterbi style smoothing with min up and down times (a plain rolling mean did not help).

## 10. Final report (`experiments/FINAL_REPORT.md`)

* The two recommended candidates: dev CV per fold and mean, seed std, 2022 holdout, public LB, `uses_future_volume`, reproduction test runtime, RAM and hardware.
* Recommendation for the 2 Kaggle selections and why, based on CV and holdout, not public LB.
* Table of all attempts from registry.csv, including failures and overfit ones.
* Leakage audit results.
* How every hard coded hyperparameter in the notebooks was found.
* Where we stand versus every VT on public.
* What did not work, and open ideas.

Keep `REPORT_NOTES.md` written so Alper can explain every decision in the report, with sections matching the grading checklist: exploratory data analysis (domain knowledge, intuitive checks, how data was generated, single features, feature pairs and groups, cleaning), feature engineering, models (at least two predictor types), hyperparameter search, model interpretation (SHAP and PDP for the best GBDT), ensembling and final selection.

## 11. Order of work

Phase 0: inspect and plan (cheap, no heavy training)
1. Create the branch and commit the WIP (section 3).
2. Read the competition description, evaluation metric, rules and data (Kaggle page, `doc/`, `../Lectures`), the topology YAML and `src/`. Identify reusable code.
3. Check the hardware and tools: local CPU, RAM and GPU, python and `.venv`, `kaggle` CLI and auth, `ssh -o BatchMode=yes idun hostname`, GROUP_VM, `gcloud`, `az`. Write the findings to STATE.md.
4. Fix the `requirements.txt` encoding.
5. Read the public leaderboard, record all VT scores, count N and compute the k needed for an A.
6. Write `experiments/PLAN.md`: the end to end strategy, the CV method and why, every leakage risk found, the baseline plan, and a prioritized experiment list with expected payoff, cost and how each result will be judged. Commit it.

Phase 1: baselines and infrastructure
7. E0001 baseline (LightGBM, known features) plus simple references (unit x hour prior, price versus water value heuristic), all on the same folds and seeds.
8. The notebook system end to end on E0001 (section 7, step 5).
9. E0002: within-week volume physics (section 9, item 2).

Phase 2: systematic investigation, in the order PLAN.md sets. Cover all of:
* Exploratory data analysis and target distribution (save plots for the report).
* Feature engineering and feature selection (selection inside folds only).
* Model architecture and algorithm selection (section 9).
* Optuna hyperparameter optimisation: objective = dev CV mean, folds and seeds fixed, pruning on, storage in `experiments/optuna.db` (SQLite) so studies resume, trial budget and wall time logged, best params checked for stability across seeds before use.
* Out-of-fold predictions and error analysis: by unit, hour in horizon, day of week, season, price regime, all-on and all-off weeks, and the cases with the largest log loss. Use the findings to choose the next experiments.
* Ensembling, stacking and blending: level 2 models train only on OOF predictions from the same purged folds (nested where needed), never on in-fold predictions.
* Relevant published techniques and previous competition solutions: search for machine learning for unit commitment and hydropower scheduling (for example SINTEF InterOpt work, learning to predict binary variables or warm start MIP) and for winning approaches in multilabel time series AUC competitions. Write what you adopt and why in PLAN.md.

Phase 3: loop until a stop condition. Pick the top idea from PLAN.md, screen on 2021, run full dev CV with seeds, log, commit, check the holdout if it passes the noise threshold, submit if valid, update STATE.md and PLAN.md.
