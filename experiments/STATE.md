# STATE (agent run, branch `agent/auc99`)

Last update: 2026-10-27 ~05:00 (phase 1, paused on memory)

## Current best
- E0001 LightGBM baseline (18 base features): dev CV 0.91588 (2019 0.92874 / 2020 0.90929 / 2021 0.90962),
  seed std 0.00075, holdout 2022 0.93338. Not submitted yet.
- Screening only (not kept): E0005, all case-level groups (base, econ, wv_all, vol_all, inflow_all, 107 features),
  2021 fold, 1 seed: 0.98066 (vs 0.91157 for E0001 on the same fold and seed). Weakest unit after that: Lio 0.899.
- References: E0002 unit x hour prior 0.59270; E0003 per-unit logistic regression 0.89779.

## Milestones
- M1 (beat weakest-needed VT on public): not reached
- M2 (>= 0.990 public and above VT1): not reached
- M3 (A): not reached

## Grading arithmetic
- N = 10 Virtual Teams on the public leaderboard (27 Oct, 157 teams in total).
- A needs base >= 89: k - 1 >= 48 x (N - 1) / 59 = 7.32, so **k = 9** (base 93.0). k = 8 gives 86.4 (B).
- Beating 9 of 10 VTs = beating VT2 (0.99022 public). Beating all 10 (VT1, 0.99040) gives 100.
- So M3 target = above VT2 on private with margin; aim above VT1 too.

## Virtual teams (public LB, 2026-10-27)
| VT | public score |
|---|---|
| VT1 | 0.99040 |
| VT2 | 0.99022 |
| VT3 | 0.97816 |
| VT4 | 0.97541 |
| VT5 | 0.96205 |
| VT6 | 0.94677 |
| VT7 | 0.92447 |
| VT8 | 0.91625 |
| VT9 | 0.87192 |
| VT10 | 0.50000 |

Student teams: top is 0.99808, rank ~20 is 0.99612, "[267] Virtual team 404" (a real student team, not a VT) is 0.99116.
Full snapshot: `experiments/leaderboard_public_2026-10-27.csv`.

## Kaggle
- Daily limit from the API: max_daily_submissions = 100. Agent cap: 3 per day (rule in AGENT_GOAL section 3).
- Submissions used today (2026-10-27): 0
- Our team had no submissions before the agent started (`kaggle competitions submissions` returned none).

## Hardware and tools (checked 2026-10-27)
- Local: Intel i7-1360P (12 cores / 16 threads), 16 GB RAM (note: less than the grader's 32 GB), Intel Iris Xe only, no CUDA GPU.
- `.venv`: Python 3.14.6, pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0, xgboost 3.4.1, scikit-learn 1.9.1. Installed by agent: pyarrow 26.0.0, nbformat, nbconvert 7.17.2, nbclient, optuna 5.0.0, catboost 1.2.10.
- `kaggle` CLI 2.2.5: authenticated, works.
- `pdftotext` available (mingw64).
- **IDUN** (set up by Alper 2026-10-27, `ssh idun` key based, login node idun-login1): Slurm only, never compute on the
  login node. Account `share-ie-idi` (default; `studiegrupper-ascend` also exists). Partitions CPUQ (30 d), GPUQ (14 d),
  short (20 min). Module `Python/3.14.2-GCCcore-15.2.0`. Work dir `/cluster/work/alpery/uc-ml`.

## Running jobs
- none. Two background jobs were **stopped by Claude Code because the machine ran critically low on memory**
  (around 05:00, 16 GB RAM):
  1. `tools/verify_notebook.py E0001` (fresh venv, 4 threads; the notebook was built:
     `experiments/E0001_lgbm_baseline/Short_notebook.ipynb`, not verified yet).
  2. `tools/run_exp.py E0004 --no-full` (dev CV of E0004 = base + wv_all, 45 features). No result.
  They ran at the same time; together with the 8.6M-row feature matrix that was too much memory.
  Claude Code's rule for a job stopped this way is to not restart it unasked, so the agent stopped here.

## Cloud resources
- none

## Skipped, needs Alper
- **Resume after the memory stop**: rerun ONE heavy job at a time, e.g.
  `.venv/Scripts/python.exe tools/verify_notebook.py E0001`, then
  `.venv/Scripts/python.exe tools/run_exp.py E0004 --no-full`. To let the agent keep going unattended, start Claude Code with
  `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` in its environment, and the agent will run jobs strictly one at a time.
  Planned memory fixes: build the feature matrix only for the cases needed, use float32 views, and do not run CV and the
  notebook check at the same time.
- **GROUP_VM**: placeholder `tdt4173-<NN>.idi.ntnu.no` not filled in AGENT_GOAL.md section 0. Skipped. Notebook reproduction runs locally with threads capped at 4 instead.
- **gcloud / az**: CLIs not installed. Cloud skipped.
- **TEAM_HEADER**: names, student IDs and team name are placeholders in AGENT_GOAL.md. Notebooks carry a clearly marked TODO header.

## Next ideas
- see `experiments/PLAN.md`. Immediate queue: verify E0001 notebook -> submit E0001 once (proves the system) ->
  E0004 wv_all -> econ -> vol_all -> inflow_all -> constraints (Lio discharges into r_Vest_Vassdraget, which has a
  min-flow constraint; Byrtevatn has a min-volume constraint) -> volume_future (flagged).

## Open questions
- none yet
