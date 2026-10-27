# STATE (agent run, branch `agent/auc99`)

Last update: 2026-10-27 ~10:30 CET (phase 2, IDUN in use)

## Current best
- **E0018** (base + wv_all + econ + constraints, 76 features, LightGBM): dev CV 0.97857 (2019 0.98513 / 2020 0.96840 /
  2021 0.98219), seed std 0.00055. Holdout look queued.
- **E0012** (base + wv_all + econ): dev CV 0.97668, holdout 2022 0.98480. Candidate; notebook verification running.
- E0004 (base + wv_all): dev CV 0.97202, holdout 0.98313. E0001 baseline: 0.91588, holdout 0.93338, public 0.95059.
- Forward selection over feature groups: round 1 (parent E0001) -> wv_all; round 2 (E0004) -> econ; round 3 (E0012) ->
  constraints; round 4 (E0018) running.
- References: E0002 unit x hour prior 0.59270; E0003 per-unit logistic regression 0.89779.
- Error analysis on E0012 OOF: timing inside the week is now the larger error (perfect timing -> 0.9875, perfect weekly
  level -> 0.9814). Weakest units Haukeli 0.914 (mostly all-on / all-off weeks), Vinje_G3 0.955. Summer worst.

## Milestones
- M1 (beat weakest-needed VT on public): literally reached (E0001 0.95059 beats VT6-VT10); as intended (above VT2 0.99022) not reached
- M2 (>= 0.990 public and above VT1): not reached (best public 0.98767, E0012; beats VT3-VT10 = k 8)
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
- Daily limit from the API: max_daily_submissions = 100. Agent cap was 3 per day (AGENT_GOAL section 3); on 2026-10-27 Alper said
  "You can submit more. Limit for a day is 100", so the agent cap was raised to 10 per day; later the same day Alper set "agent cap is 50 from now on".
  **Agent cap: 50 per day.**
  Unchanged: only valid candidates are submitted, never chosen by public LB.
- Submissions used today (2026-10-27): 2 (E0001 public 0.95059; E0012 public 0.98767)
- Our team had no submissions before the agent started (`kaggle competitions submissions` returned none).

## Hardware and tools (checked 2026-10-27)
- Local: Intel i7-1360P (12 cores / 16 threads), 16 GB RAM (note: less than the grader's 32 GB), Intel Iris Xe only, no CUDA GPU.
- `.venv`: Python 3.14.6, pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0, xgboost 3.4.1, scikit-learn 1.9.1. Installed by agent: pyarrow 26.0.0, nbformat, nbconvert 7.17.2, nbclient, optuna 5.0.0, catboost 1.2.10.
- `kaggle` CLI 2.2.5: authenticated, works.
- `pdftotext` available (mingw64).
- **IDUN** (set up by Alper 2026-10-27, `ssh idun` key based, login node idun-login1): Slurm only, never compute on the
  login node. Account `share-ie-idi` (default; `studiegrupper-ascend` also exists). Partitions CPUQ (30 d), GPUQ (14 d),
  short (20 min). Module `Python/3.14.2-GCCcore-15.2.0`. Work dir `/cluster/work/alpery/uc-ml`.

## Running jobs (IDUN, account share-ie-idi, CPUQ)
- 25802263-66: E0023-E0026 (round 4: + volume_future / inflow_all / vol_all / price_shape on E0018)
- 25802267: E0027 (capacity: lr 0.05, 1200 rounds, 255 leaves)
- 25802268: holdout look E0018
- 25802269: notebook reproduction test E0012 (4 cpus, 32 GB)
- Earlier local memory stop (05:00) is resolved by running all heavy jobs on IDUN.

## Cloud resources
- none

## Skipped, needs Alper
- **GROUP_VM**: placeholder `tdt4173-<NN>.idi.ntnu.no` not filled in AGENT_GOAL.md section 0. Skipped. Notebook reproduction runs locally with threads capped at 4 instead.
- **gcloud / az**: CLIs not installed. Cloud skipped.
- **TEAM_HEADER**: names, student IDs and team name are placeholders in AGENT_GOAL.md. Notebooks carry a clearly marked TODO header.

## Next ideas
- see `experiments/PLAN.md`. Immediate queue: verify E0001 notebook -> submit E0001 once (proves the system) ->
  E0004 wv_all -> econ -> vol_all -> inflow_all -> constraints (Lio discharges into r_Vest_Vassdraget, which has a
  min-flow constraint; Byrtevatn has a min-volume constraint) -> volume_future (flagged).

## Open questions
- none yet
