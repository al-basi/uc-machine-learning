# STATE (agent run, branch `agent/auc99`)

Last update: 2026-11-03 CET. User goal public >= 0.9945 reached: **E0226 dev 0.99367, holdout 0.99320, public 0.99602**, recommended #1; E0224 (0.99316, 0.99293, 0.99565) recommended #2. Both verified on IDUN 4 cpu / 32 GB (286 and 196 min, 15.75 GB). See the update at the top of FINAL_REPORT.md.
E0225 (unit NN on the new features) did not pass at the fixed weight 0.1 (+0.00018).
New report: `Report_v2.ipynb`, built by `tools/build_report_v2.py`. `Report.ipynb` and `tools/build_report.py` are left as they were.
Waiting for the user before anything in the hand-in changes: root Short_notebook_1/2 (still E0147, E0212), the report name, the `innlevering` branch.

Earlier, 2026-10-30 ~00:20 CET. **RUN STOPPED (stop rule met)**: M3, two diverse verified valid candidates (E0147 #1,
E0151 #2; root Short_notebook_1/2 verified), 26 experiments without a dev gain since E0147. FINAL_REPORT.md is final.
If the run is resumed: continue from the ucdp line (FINAL_REPORT section 6).

2026-11-01: root Short_notebook_1/2 rewritten for readability (tools/build_short_notebooks.py), same picks (E0147, E0151).
Bit-identical to the old code on a 40-case test. Both re-verified on IDUN (4 cpu / 32 GB, network blocked): notebook 1 100.4 min,
15.4 GB; notebook 2 87.9 min, 16.5 GB; outputs match the submissions as before. Report.ipynb text rewritten.

## Current best
- **E0147 (valid, verified) = new recommended #1**. Notebook 93.7 min, 20.7 GB, Spearman 0.99999999. Root Short_notebook_1 =
  E0147, re-verified (verify_Short_notebook_1.json).: plain average of E0140 (E0103 + lpm) + E0141 (E0132 + lpm). Dev 0.98843 vs
  E0133 0.98476 (+0.0037, 3/3 folds: 2019 +0.0018, 2020 +0.0085, 2021 +0.0007). lpm = 16 features of the LP effective
  margin (shadow values of water), ~2 min for all cases. Members: E0140 0.98741 (+0.0040 vs E0103), E0141 0.98814
  (+0.0039 vs E0132), both 3/3. Holdout 0.98979 (E0133 0.98964), shuffle 0.544 / 0.477. **Public 0.99278** (E0133 0.99196). Haukeli loses on 2022
  (per unit -0.008 / -0.020) but gains in every dev year with lpm (2021 +0.003 to +0.006), so a Haukeli fix would be
  guided by the holdout only: not done.
- **E0151 (valid, verified) = new recommended #2** (notebook 85.5 min, 21.9 GB; root Short_notebook_2 = E0151, re-verified 86.5 min): plain average of E0149 (E0081 + lpm, 0.98753) + E0150 (E0134
  + lpm, 0.98767). Dev 0.98835 vs E0135 0.98365 (+0.0047, 3/3). Holdout 0.98938 (E0135 0.98877), shuffle 0.529 / 0.487.
- E0152 / E0153 (+ lpsys, hourly shadow values of 6 key reservoirs) and their blend E0154: noise (+0.00019 vs E0147).
- Plateau counter restarts at E0147 (dev gain): since then E0148, E0152, E0153, E0154, E0155, E0156, E0157, E0158, E0159, E0160, E0162, E0163, E0164, E0165 (noise), E0161, E0166 (dropped) = 16. lpmx (cross-unit LP power fractions) does not help. E0167 (E0140 + lpmw, LP margin at 0.9x / 1.1x end water values) dropped, E0168 (E0141 + lpmw) noise (18). E0169 (seq NN E0053 + per-unit LP margin channels) 0.97578 (NN line +0.0058, 2020 0.964) and its blend with E0147's members E0170 (LOFO 0.98827 vs 0.98826): noise (20). E0171 / E0172 (E0140 / E0141 + ucdp, single-unit commitment DP with real start / stop costs): E0171 +0.00038 vs E0140 (member gain), E0172 noise; blend E0173 plain 0.98864 vs E0147 plain 0.98843 (+0.00020, only 2020 gains): noise (23). E0174 (plain E0171 + E0141) 0.98862: noise (24). E0175 (E0171 + pdp, plant commitment DP in start order) noise, E0176 (E0172 + pdp) dropped (26): stop rule met. NOTE: compare blends plain vs plain (E0147 plain 0.98843; registry cv_mean is the LOFO-weighted 0.98826).
- E0156 / E0157: LP margin with unit states fixed to the MILP schedule (lpmf): noise.
- **E0144 = overfit by the holdout rule**: plain average of E0138 (E0103 + milp) + E0139 (E0132 + milp). Dev 0.98733 vs
  E0133 0.98476 (+0.0026, 2020 +0.0072) but holdout 0.98928 < 0.98964 (-0.00036). The loss is Haukeli (holdout per
  unit -0.013 / -0.021); dev shows the same (Haukeli 2019 +0.009, 2020 +0.03, 2021 -0.003): the MILP's Haukeli economics
  fit the old regime. Shuffle 0.528 / 0.465. Next: LP-margin runs E0140-E0143 (running), then a dev-justified Haukeli fix.
- **E0133 (valid, verified) = new recommended #1**: plain logit average of E0103 + E0132 (E0132 = E0106 with level_cross: the 14
  stage-1 weekly level logits of all units as features). Dev 0.98476 vs E0108 0.98440 (+0.00036 > 0.00024, 3/3 folds;
  2020 +0.0010). E0132 alone 0.98422 (+0.00068 vs E0106). E0132 holdout 0.98897 (E0106 0.98867), label shuffle 0.494;
  E0133 holdout 0.98964 (E0108 0.98954). Notebook verified (IDUN 4 cpu / 32 GB, 71.7 min, 18.9 GB, Spearman 0.99999999).
  Root Short_notebook_1.ipynb = E0133, verified (87.0 min, 18.9 GB, Spearman 0.99999999). **Public 0.99196** (E0108 0.99182).
- **E0108** (plain logit average of E0103 + E0106): dev 0.98440 (+0.00021 vs E0088, 3/3 folds), holdout 0.98954,
  label shuffle E0103 0.536 / E0106 0.466, notebook verified (92.5 min, 18.4 GB). Valid. **Recommended #1.** **Public 0.99182**
  (E0088 0.99193, equal within noise).
- **E0103** (E0070 with min_data_in_leaf 2000, lambda_l2 10): dev 0.98345 (+0.0004, 3/3 folds), holdout 0.98951,
  shuffle 0.536, notebook verified (40.2 min). **Public 0.99131**. Valid.
- **E0088** (plain logit average of E0070 + E0087 two-stage weekly level model): dev 0.98419 (+0.0008 vs E0070 seed-avg
  0.98337; 2019 -0.0003, 2020 +0.0025, 2021 +0.0003), holdout 2022 0.98941 (E0070 0.98931). E0087 label shuffle 0.479.
  Notebook verified (67.7 min, 18.4 GB). **Public 0.99193**. Valid (superseded by E0108).
- **E0085** (E0070 at lr 0.025 / 1800 rounds): dev 0.98331 (+0.00027, 3/3 folds), holdout 0.98931 (= E0070).
  Label shuffle 0.538, notebook verified (77.3 min, 13.3 GB). **Public 0.99134**. Valid.
- **E0070** (E0046 features + sys_econ_hv + vol_all + inflow_all + price_shape, lr 0.05 / 900 rounds, LightGBM):
  dev CV 0.98304 (2019 0.98837 / 2020 0.97215 / 2021 0.98859), seed std 0.00011, +0.0019 vs E0046 (3/3 folds),
  holdout 2022 0.98931, label shuffle (cell) 0.541, 6-seed check (E0076, seeds 3-5: 0.98302). Notebook verified
  (IDUN 4 cpu / 32 GB, 34.1 min, 13.3 GB). **Public 0.99135** (VT2 + 0.0011, VT1 + 0.0010). Valid.
- **E0081** (XGBoost eta 0.05 / 800 rounds on the E0070 features, diverse candidate #2): dev CV 0.98272, +0.0007 vs
  E0072 (3/3 folds), holdout 0.98862, label shuffle 0.521; notebook verified (40.0 min, 14.4 GB, identical). **Public 0.99123**. Valid.
- **E0072** (XGBoost on the E0070 features, previous diverse candidate): dev CV 0.98199, seed std 0.00011, +0.0007 vs E0050,
  holdout 0.98855, label shuffle 0.532, notebook verified (16.0 min, 14.4 GB). **Public 0.99126**. Valid.
- **E0046** (E0018 + mix + mix_econ + sys + sys_econ, 110 features, LightGBM): dev CV 0.98117 (seed-avg 0.98191),
  seed std 0.00051, +0.0026 vs E0018 (2/3 folds), holdout 2022 0.98797, label shuffle (cell) 0.491, notebook verified
  (IDUN 4 cpu / 32 GB, 12.2 min, 9.4 GB). **Public 0.99061** (above VT1 0.99040). Valid.
- **E0018** (base + wv_all + econ + constraints, 76 features, LightGBM): dev CV 0.97857 (seed-avg 0.97956), seed std
  0.00055, holdout 2022 0.98570, **public 0.98822**, notebook verified (IDUN 4 cpu / 32 GB, 8.9 min, 6.9 GB). Valid.
- E0012: dev 0.97668, holdout 0.98480, public 0.98767 (valid, verified). E0001: 0.91588 / 0.93338 / 0.95059.
- E0029 XGBoost on E0018 features: 0.97873 (equal). E0027 capacity (lr 0.05, 1200 rounds, 255 leaves): 0.97937, below
  noise threshold. E0028 stack: overfit (holdout drop). E0037 LGBM+XGB plain logit average 0.98020 (+0.0006 vs E0018
  seed-avg, borderline), holdout 0.98575. Seq NN: E0036 (scale-free margins) 0.96533, holdout 0.98198; E0039 blend with
  NN no dev gain; E0041 (NN without absolute channels) dropped.
- After E0046: E0047 sys only 0.98099 (ablation), E0048 +Haukeli econ +0.0006 (below noise), E0049 lr 0.05 +0.0006
  (below noise), E0050 XGBoost on E0046 features 0.98128 (holdout 0.98758), E0051 Hogga cascade noise, E0052 fold-fitted
  thresholds -0.0085 (dropped), E0056 LGBM+XGB plain average 0.98258 vs E0046 seed-avg 0.98191 (+0.0007, below noise;
  holdout 0.98817).
- New finding (12:00): Vinje follows a threshold between intake and outlet water value (0.4 wv_in + 0.6 wv_out:
  single-feature AUC 0.963 vs 0.760 intake); Haukeli best at 0.7/0.3. Tested in E0042/E0043 (LGBM) and E0044 (NN).
- Public margin over VT1: E0133 0.99196 - 0.99040 = +0.0016; E0108 0.99182 - 0.99040 = +0.0014 (E0088 0.99193).

- **E0135 (candidate #2 replacement, validation pending)**: plain logit average of E0081 + E0134 (XGBoost level model with
  level_cross). Dev 0.98365, +0.00066 vs E0081 seed-avg (threshold 0.00046), 2/3 folds. E0134 holdout 0.98767, shuffle 0.483;
  E0135 holdout 0.98877 (E0081 0.98862). Notebook verified (74.7 min, 18.6 GB). Root Short_notebook_2 = E0135
  verified (see verify_Short_notebook_2.json). E0135 replaces E0081 as #2.

## Full-system MILP (started 29 Oct ~01:30, Alper agreed; runtime up to the 12 h notebook limit is fine)
- src/shop_milp.py: one MILP per case over the whole topology (unit binaries, p_min / p_max, start / stop costs,
  reservoir balances, rivers, tunnels, min flow / volume soft). Objective check on 2015-2018: valuing end storage with
  SHOP-style global energy equivalents is wrong (plan AUC 0.70; Byrte threshold AUC 0.891 vs 0.984 for the plain intake
  water value); a production cost of the intake end water value per MWh fits (plan AUC 0.869 vs 0.875 for price minus
  intake water value; Vinje 0.82 vs 0.78). About 8 s per case per core.
- Group `milp` (5 features) in src/features.py, cached in cache/milp_v1.npz by tools/milp_cache.py.
- LP relaxation shadow values (29 Oct ~02:20): effective margin = price - intake wv - (shadow value of water in intake
  - outlet) per MWh. Single-feature AUC 0.905 vs 0.875 (80 cases of 2015-2018; Hogga 0.942 vs 0.879, Haukeli 0.823 vs
  0.762, Vinje +0.04, Tokke +0.02-0.03), about 2 s per case. Group `lpm` (16 features), cache/lpm_v1.npz.
  Next: E0140 (E0103 + lpm), E0141 (E0132 + lpm) after `python tools/milp_cache.py lpm` on IDUN.
- IDUN was unreachable 29 Oct ~02:15-07:00 (VPN); jobs kept running.
- Results: E0138 (E0103 + milp) 0.98608 (+0.0026), E0139 (E0132 + milp) 0.98696 (+0.0027), both mostly 2020.

## Plateau counter (stop rule: M3 + 2 diverse valid candidates + 25 experiments without dev gain)
- Dev gains: E0085 and E0088 (27 Oct 18:00-18:30), E0103 (28 Oct 12:20, +0.0004 single model, 3/3 folds). Counted
  conservatively, the counter restarts at E0103: since then without gain: E0105 (noise), E0104 (dropped) = 2; E0108 (blend E0103 + E0106) passes dev (+0.00021) -> counter restarts at E0108; since then: E0107, E0109, E0110, E0112 (noise), E0111, E0113, E0115 (dropped), E0116, E0117, E0118 (noise), E0119, E0120, E0121, E0122, E0123 (dropped), E0125, E0126, E0127, E0130 (noise), E0124 (member only) = 20 (E0128, E0129 are seed measurements); E0131 (dropped). **E0133 passes dev (+0.00036) -> counter restarts at E0133; since then: E0134 (member), E0135 (candidate #2 gain, not a #1 gain), E0136 (dropped) = 3.** (E0114 is a seed measurement).
  Before E0103: E0086, E0089-E0102 (14 without gain).
- **E0147 passes dev (+0.0037) -> counter restarts at E0147; since then: E0148, E0152-E0160, E0162-E0165, E0168-E0170, E0172-E0175 (noise), E0171 (member only), E0161, E0166, E0167, E0176 (dropped) = 26 -> stop rule met** (E0149 / E0150 / E0151 are candidate #2 members and blend). Candidates now E0147 (#1) and E0151 (#2), both verified.
- M3 reached; two diverse valid candidates exist (E0108 LightGBM blend, E0081 XGBoost, both verified).

## Milestones
- M1 (above VT2 on public): reached 2026-10-27 12:23 (E0046 0.99061)
- M2 (>= 0.990 public and above VT1): **reached 2026-10-27 12:23** (E0046 public 0.99061, beats VT1-VT10)
- M3 (A): **reached 2026-10-27 15:44** (E0070 public 0.99135, +0.0011 over VT2 = k 9 and +0.0010 over VT1; dev and holdout both up)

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
- 28 Oct ~16:05 the CLI login was missing; Alper supplied a new API token and asked to use it. It is stored only in
  the CLI's token file `~/.kaggle/access_token` (outside the repo, mode 600), never in the repo.
- Daily limit from the API: max_daily_submissions = 100. Agent cap was 3 per day (AGENT_GOAL section 3); on 2026-10-27 Alper said
  "You can submit more. Limit for a day is 100", so the agent cap was raised to 10 per day; later the same day Alper set "agent cap is 50 from now on".
  **Agent cap: 50 per day.**
  Unchanged: only valid candidates are submitted, never chosen by public LB.
- Submissions used today (2026-10-27): 6 (E0001 0.95059; E0012 0.98767; E0018 0.98822; E0046 0.99061; E0070 0.99135; E0072 0.99126)
- Our team had no submissions before the agent started (`kaggle competitions submissions` returned none).

## Hardware and tools (checked 2026-10-27)
- Local: Intel i7-1360P (12 cores / 16 threads), 16 GB RAM (note: less than the grader's 32 GB), Intel Iris Xe only, no CUDA GPU.
- `.venv`: Python 3.14.6, pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0, xgboost 3.4.1, scikit-learn 1.9.1. Installed by agent: pyarrow 26.0.0, nbformat, nbconvert 7.17.2, nbclient, optuna 5.0.0, catboost 1.2.10.
- `kaggle` CLI 2.2.5: authenticated, works.
- `pdftotext` available (mingw64).
- **IDUN** (set up by Alper 2026-10-27, `ssh idun` key based, login node idun-login1): Slurm only, never compute on the
  login node. Account `share-ie-idi` (default; `studiegrupper-ascend` also exists). Partitions CPUQ (30 d), GPUQ (14 d),
  short (20 min). Module `Python/3.14.2-GCCcore-15.2.0`. Work dir `/cluster/work/alpery/uc-ml`.

## Running jobs (IDUN)
- none (all jobs of the run finished and were pulled).

## Cloud resources
- none

## Skipped, needs Alper
- **GROUP_VM**: placeholder `tdt4173-<NN>.idi.ntnu.no` not filled in AGENT_GOAL.md section 0. Skipped. Notebook reproduction runs locally with threads capped at 4 instead.
- **gcloud / az**: CLIs not installed. Cloud skipped.
- **TEAM_HEADER**: names, student IDs and team name are placeholders in AGENT_GOAL.md. Notebooks carry a clearly marked TODO header.

## Next ideas
- See FINAL_REPORT.md section 6 (ucdp blends gain +0.0002 on 2020 only; Haukeli / Vinje_G3 weakest).

## Protocol deviations (recorded honestly)
- 2026-10-27 until 13:30: `--holdout` was run for every LightGBM/NN experiment, so the 2022 holdout was computed (and
  logged in HOLDOUT_LOG.md) also for experiments that did not pass the noise threshold. These looks were not used to
  select anything (all non-passing experiments were dropped on dev CV alone), but AGENT_GOAL section 5 says to look
  only for passing experiments. From 13:30 on: dev CV first (`--no-full`), holdout via `--holdout-only` only after a pass.

## Open questions
- 2026-11-04 19:33: `ssh idun` fails with a changed host key for idun-login1.hpc.ntnu.no (stored ED25519 SHA256:zBKi9KFt3ax9F4baj+V/w8KDh/PbIzmI3AE6H1wZNhE, offered SHA256:KPQKCE7y/YWZi84ZZyAK5ROAhEwvB4Iw6riuwFv//Q4). It worked at 17:06. idun-login2 still offers the stored key. known_hosts is unchanged and nothing was connected to. 20:36: seen from inside idun-login2, login1 offered the stored key. Since then IDUN was used through idun-login2 with strict checking.
- 2026-11-04 20:46: idun-login1, idun.hpc.ntnu.no and idun-login2 all offer the stored key again and `ssh idun` works with strict checking. known_hosts holds the stored key. What the key KPQKCE was is not explained; the user was told to ask help@hpc.ntnu.no and to change the password if it was typed while that key was shown.
- 2026-11-04 21:10: full notebook runs of E0272 and E0270 differ from the pipeline files (Spearman 0.99937, 0.99857) although rehearsals with cached LP and MILP match. Public score is unchanged (0.99618 vs 0.99618, 0.99617 vs 0.99615). Ruled out: package versions and library files, LP and MILP of 24 test cases (identical, 0 of 288 columns move), node type. Also ruled out at 22:00: XGBoost alone (E0273 has none and differs, 0.99945), verify_venv (rehE0270v: Spearman 0.9999996). E0273 and E0275 notebook outputs: public equal to the pipeline files (0.99617, 0.99620). Running: whydiff2 (all 3647 cases against the cache).
- 2026-11-04 22:05: kaggle-submissions-notebook/ holds a notebook for every submission above VT1 and OVERSIKT.md, built by tools/build_submission_catalog.py. New notebooks E0210, E0210b, E0221, E0250, E0264, E0266, E0274 are running through verification and need the results pulled, SUBMISSIONS.md updated and the tool run again.
- 2026-11-06: all IDUN jobs of 4-5 Nov finished and were pulled (verify json and submission_from_notebook csv). All 31 catalog notebooks have a full run, all returncode 0.
  E0276 a/b on two H100 nodes 564/557 min, 30.9 GB, identical sha, Spearman 0.99944. E0277 570 min, 22.5 GB, 0.99950. E0266 530 min, 16.2 GB, 0.99902.
  E0274 564 min, 21.6 GB, 0.99941. E0221 100 min, 15.4 GB, 0.99949. E0250 478 min 1.0, E0264 529 min 1.0. E0210/E0210b on H100 0.99999/0.99994.
  E0272 b on the old pe630 node: 835 min (over 12 h), same sha as a. whydiff2: fresh LP and MILP equal the cache for all 3647 cases (5 decimals),
  rehearsals of E0250/E0264/E0266/E0274 with the cache match (>= 0.9999997). Every model with lpz/constr2/pk differs, models without them match; cause not confirmed.
  The notebook outputs of E0221, E0266, E0274, E0276, E0277 are not submitted to Kaggle, so their public score is unknown.
- 2026-11-06 00:16: notebook outputs submitted. E0276 0.99629 and E0277 0.99628 (equal to the pipeline files), E0266 0.99609 (-0.00002),
  E0274 0.99619 (+0.00003), E0221 0.99533 (+0.00003). By mistake the old notebook outputs E0046-E0133 and E0212 were also submitted
  (all equal to their pipeline files). kaggle-submissions-notebook/OVERSIKT.md now has a "Kan leveres" column: all 31 notebooks can be handed in.
- 2026-11-06 01:05: robustness runs of the hand-in candidates (all verify_notebook.py, 4 cpu, network blocked), IDUN is reinstalling many nodes:
  25936671 vfyE0274-b (pec6520, repeat), 25936672 vfyE0274-old (pe630), 25936673 vfyE0274-m28 (pec6520, 28 GB),
  25936674 vfyE0221-b (pec6520, repeat), 25936675 vfyE0221-old (pe630), 25936676 vfyE0277-a100 (A100, 28 GB),
  25936677 vfyE0277-fp32 (A100, copy of the notebook with BF16 = False in ../nbtest/E0277_fp32.ipynb, like a GPU without bfloat16),
  25936678 vfyE0277-v100 (V100; the venv torch 2.14.1 with cuDNN 9.24 may need compute capability >= 7.5, so this may fail).
- 2026-11-06 01:20: final candidates E0277, E0276, E0274, E0246, E0221. Reruns: 25936738 vfyE0276-c (A100), 25936739 vfyE0246-c (pec6520).
  When a rerun on the standard spec has passed, submit it with `python tools/submit_final.py <EXP> <suffix>`: file FINAL_<EXP>_nb<suffix>.csv,
  description starting "FINAL CANDIDATE". Planned: E0274 _b, E0221 _b, E0277 _a100m28, E0276 _c, E0246 _c. Test variants (_fp32, _v100) are not submitted.
