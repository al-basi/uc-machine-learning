# STATE (agent run, branch `agent/auc99`)

Last update: 2026-10-27 (phase 0)

## Current best
- none yet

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

## Running jobs
- none

## Cloud resources
- none

## Skipped, needs Alper
- **IDUN**: `ssh -o BatchMode=yes idun hostname` fails with "Could not resolve hostname idun" (no `idun` alias in `~/.ssh/config`). Skipped; all compute is local.
- **GROUP_VM**: placeholder `tdt4173-<NN>.idi.ntnu.no` not filled in AGENT_GOAL.md section 0. Skipped. Notebook reproduction runs locally with threads capped at 4 instead.
- **gcloud / az**: CLIs not installed. Cloud skipped.
- **TEAM_HEADER**: names, student IDs and team name are placeholders in AGENT_GOAL.md. Notebooks carry a clearly marked TODO header.

## Next ideas
- see `experiments/PLAN.md`

## Open questions
- none yet
