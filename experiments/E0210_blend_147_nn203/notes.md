E0210: E0147 (logit 0.5 E0140 + 0.5 E0141) blended in logit space with the unit NN E0203: (1 - w) x E0147 + w x E0203.
w = 0.1: dev 0.98883 (+0.00040; 2019 +0.00017, 2020 +0.00096, 2021 +0.00007), holdout 0.99025 (+0.00046), public 0.99311.
w = 0.2: dev 0.98887 (+0.00044), holdout 0.99028 (+0.00049), public 0.99325.
Test predictions: E0140 / E0141 artifacts and the E0203 full fit (GPU, run_nn --full-only). Logit correlation E0147 vs NN 0.972.
Open before it can be a final pick: label shuffle audit of the NN, a short notebook with the NN, CPU runtime check (4 cores, 32 GB).
