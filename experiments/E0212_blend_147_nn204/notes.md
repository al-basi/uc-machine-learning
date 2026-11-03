E0212: 0.9 x E0147 + 0.1 x unit NN E0204 (seed 0), logit space. This is Short_notebook_2; the NN trains on one GPU.

Why: the course rules allow at most one modest GPU. E0204 is the best blend member of the NN sweep E0202-E0206 but
needs about 17 h per seed on 4 CPU cores, against 8.9 min (features included) on an A100.

Weight for E0204 seed 0 (gain over E0147 per year 2019 / 2020 / 2021 / holdout 2022):
w = 0.10: +0.00014 / +0.00106 / +0.00015 / +0.00051
w = 0.15: +0.00012 / +0.00128 / +0.00007 / +0.00056
w = 0.20: +0.00005 / +0.00134 / -0.00010 / +0.00049
w = 0.1 is the largest weight that keeps all three dev years clearly positive.

E0212: 2019 0.99035, 2020 0.98594, 2021 0.99036, dev mean 0.98889 (+0.00045 over E0147 0.98843); holdout 0.99030
(+0.00051 over 0.98979). E0211 (E0202, 2 seeds, CPU): dev 0.98876, holdout 0.99013.

Leakage audit of the unit NN (E0202, 1 seed, training labels permuted cell by cell within each year): 2019 0.532,
2020 0.415, 2021 0.730. Trees on the same audit: 0.40-0.57. Within-year shuffling keeps every year's ON rate, so a
model can still learn "years with these prices / water values run more". A one-feature check (each training year's ON
rate regressed on its log mean price, applied to the validation cases) gives 0.512 / 0.450 / 0.661, the same pattern,
so the 2021 value comes from the year-level ON rate, not from validation labels (folds are split by year). Audit with
labels permuted across all training years (cell_all): see below.

artifacts/submission_gpu_reference.csv: E0147 test predictions blended with the E0204 seed 0 full fit from
tools/run_nn.py on an A100 (src code); used as the reference of the notebook reproduction test.
Across all training years (cell_all, so no year keeps its ON rate): 2019 0.532, 2020 0.511, 2021 0.608 (seed 0; 2021 with
seeds 1-3 queued to see the spread).

Notebook: Short_notebook_2 verified on IDUN (NVIDIA A100-PCIE-40GB, 4 cpu / 32 GB, network blocked): 114.4 min, peak
15.8 GB, Spearman 0.99998 vs the reference (mean abs diff 0.0012, NN on GPU is not bit-reproducible).
Kaggle public: 0.99315 (submitted file: the notebook output, artifacts/submission_from_notebook.csv).

Shuffle audit with independent permutations (cell_all, 2021, p1-p6): 0.424, 0.458, 0.583, 0.506, 0.443, 0.373, mean about 0.47. The earlier high values (0.61, 0.58, 0.62, 0.69) came from one shared permutation. Passes.
