E0211: 0.9 x E0147 + 0.1 x unit NN E0202 (seeds 0 and 1), logit space. This is Short_notebook_2.

Why E0202 with 2 seeds: CPU timing on IDUN (4 threads, real batch shape) gives 0.92 s per step for E0202 (2.8 h per seed
for a full fit) and 1.55 s for E0203 (7.9 h per seed). E0147 itself takes 100 min. E0203 with 3 seeds (E0210) would need
about 25 h; E0202 with 2 seeds about 7.3 h in total.

Blend gain by number of NN seeds and weight (E0202, mean over seed subsets):
w = 0.1: 1 seed 2019 +0.00010, 2020 +0.00083, 2021 -0.00007, 2022 +0.00038; 2 seeds +0.00012 / +0.00083 / +0.00001 / +0.00037;
3 seeds +0.00013 / +0.00083 / +0.00004 / +0.00037.
w = 0.2: 2021 is negative for every seed count (-0.00050 to -0.00016), so w = 0.1.

E0211 (seeds 0 and 1): 2019 0.99032 (+0.00010), 2020 0.98570 (+0.00082), 2021 0.99025 (+0.00005), dev mean 0.98876
(+0.00033 over E0147 0.98843); holdout 2022 0.99013 (+0.00034 over 0.98979).

artifacts/submission_gpu_reference.csv: same blend with the 3-seed GPU full fit of E0202, only used as the reference of
the notebook reproduction test (the notebook trains the NN on CPU with 2 seeds, so the NN part differs slightly).

Verified on IDUN (4 cpu, 32 GB, no network): 493 min, 15.7 GB, Spearman 0.99966 against the reference.
