# Kaggle submissions (agent)

Message format: `<EXP_ID> <short git hash> cv=<dev cv mean>`. Daily cap for the agent: 50 (set by Alper 2026-10-27).

| date | exp | commit | dev CV mean | holdout 2022 | public LB | note |
|---|---|---|---|---|---|---|
| 2026-10-27 09:55 CET | E0001 | dd464cb | 0.91588 | 0.93338 | 0.95059 | proves the notebook system end to end (notebook verified on IDUN, Spearman 0.99999997). Beats VT6-VT10 on public (k=5). |
| 2026-10-27 10:58 CET | E0012 | 038647a | 0.97668 | 0.98480 | 0.98767 | first valid candidate (notebook verified on IDUN). Beats VT3-VT10 on public (k=8). |
| 2026-10-27 11:08 CET | E0018 | da6cc13 | 0.97857 | 0.98570 | 0.98822 | notebook verified on IDUN (4 cpu / 32 GB, 8.9 min, 6.9 GB). Beats VT3-VT10 on public (k=8). |
| 2026-10-27 12:23 CET | E0046 | 4921869 | 0.98117 | 0.98797 | 0.99061 | sys thresholds (Totak-Vinjevatn). Notebook verified on IDUN (4 cpu / 32 GB, 12.2 min, 9.4 GB, Spearman 0.9999999991), label shuffle 0.491. Beats VT1-VT10 on public (k=10). |
| 2026-10-27 15:44 CET | E0070 | 9daf901 | 0.98304 | 0.98931 | 0.99135 | combination of sub-threshold gains (+0.0019 vs E0046, 3/3 folds). Notebook verified on IDUN (4 cpu / 32 GB, 34.1 min, 13.3 GB, Spearman 0.99999977), label shuffle 0.541. Beats VT1-VT10 on public by 0.0010+. |
| 2026-10-27 16:22 CET | E0072 | bc554f9 | 0.98199 | 0.98855 | 0.99126 | diverse second candidate (XGBoost on E0070 features). Notebook verified on IDUN (4 cpu / 32 GB, 16.0 min, 14.4 GB, identical predictions), label shuffle 0.532. Beats VT1-VT10 on public. |
| 2026-10-27 18:31 CET | E0081 | 3f1190a | 0.98272 | 0.98862 | 0.99123 | XGBoost eta 0.05 / 800 rounds (replaces E0072 as diverse candidate on dev + holdout). Notebook verified on IDUN (4 cpu / 32 GB, 40.0 min, 14.4 GB, identical predictions), label shuffle 0.521. Public equal to E0072 within noise. |
| 2026-10-27 23:22 CET | E0088 | d24cabe | 0.98419 | 0.98941 | 0.99193 | plain logit average of E0070 + E0087 (two-stage weekly level model). Dev +0.0008 vs E0070 seed-avg (2/3 folds, gain mostly 2020), holdout +0.0001. Notebook verified on IDUN (4 cpu / 32 GB, 67.7 min, 18.4 GB, Spearman 0.9999999), E0087 label shuffle 0.479. |
| 2026-10-27 23:22 CET | E0085 | d24cabe | 0.98331 | 0.98931 | 0.99134 | E0070 at lr 0.025 / 1800 rounds (+0.00027, 3/3 folds). Notebook verified on IDUN (4 cpu / 32 GB, 77.3 min, 13.3 GB, Spearman 0.999999996), label shuffle 0.538. |
| 2026-10-28 14:20 CET | E0103 | 4a26b3a | 0.98345 | 0.98951 | 0.99131 | E0070 with min_data_in_leaf 2000, lambda_l2 10 (+0.0004, 3/3 folds). Notebook verified on IDUN (4 cpu / 32 GB, 40.2 min, 13.3 GB, Spearman 0.999999995), label shuffle 0.536. |
| 2026-10-28 16:07 CET | E0108 | 7a8e3e1 | 0.98440 | 0.98954 | 0.99182 | plain logit average of E0103 (regularised LightGBM) + E0106 (regularised two-stage level model). Dev +0.00021 vs E0088 (3/3 folds), holdout +0.00013. Notebook verified on IDUN (4 cpu / 32 GB, 92.5 min, 18.4 GB, Spearman 0.99999999), label shuffle E0103 0.536, E0106 0.466. Public equal to E0088 within noise. |
| 2026-10-29 00:55 CET | E0133 | 7af20c8 | 0.98476 | 0.98964 | 0.99196 | plain logit average of E0103 + E0132 (regularised level model with cross-unit stage-1 levels). Dev +0.00036 vs E0108 (3/3 folds), holdout +0.0001. Notebook verified on IDUN (4 cpu / 32 GB, 71.7 min, 18.9 GB, Spearman 0.99999999), label shuffle E0103 0.536, E0132 0.494. |
| 2026-10-29 10:55 CET | E0147 | f2acbe3 | 0.98843 | 0.98979 | 0.99278 | plain logit average of E0140 (E0103 + lpm) + E0141 (E0132 + lpm); lpm = LP effective margin from the full-system LP (shadow values of water). Dev +0.0037 vs E0133 (3/3 folds), holdout +0.00015. Label shuffle 0.544 / 0.477. Notebook verification running. |
| 2026-10-29 13:00 CET | E0151 | 52fcfa5 | 0.98835 | 0.98938 | 0.99243 | plain logit average of E0149 (E0081 + lpm) + E0150 (E0134 + lpm), XGBoost family. Dev +0.0047 vs E0135 (3/3), holdout +0.0006. Shuffle 0.529 / 0.487. Notebook verification running. |
| 2026-11-02 17:16 CET | E0210 | a593582 | 0.98883 | 0.99025 | 0.99311 | E0147 + 0.1 x unit NN E0203 (logit). Not yet a valid final candidate: no notebook / shuffle audit yet. |
| 2026-11-02 17:16 CET | E0210b | a593582 | 0.98887 | 0.99028 | 0.99325 | same with 0.2 x E0203. |
