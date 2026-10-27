# REPORT NOTES (running, grouped by report section)

Numbers here come from scripts in this repo; re-run before quoting in the report.

## 1. Exploratory data analysis

### Domain knowledge
- Labels are unit commitment decisions from SINTEF's SHOP optimiser (v17.17.0) for the Tokke-Vinje system:
  17 reservoirs, 9 plants, 14 units, one-week cases (168 h) started every day 2015-2024.
- SHOP maximises market income minus the value of water used, with the end-of-week water value as the price
  of stored water. A unit is expected ON when the price exceeds the water value of the water it uses
  (plus start/stop costs and reservoir/flow limits).
- Topology (from `Tokke_Vinje_topology.yaml`), intake -> plant -> outlet:
  Bandak -> Hogga -> sea; Vinjevatn -> Tokke -> Bandak; Byrtevatn -> Lio -> river r_Vest_Vassdraget -> Bandak;
  Botnedalsvatn -> Byrte -> Byrtevatn; Vaamarvatn (fed from Totak by tunnel) -> Vinje -> Vinjevatn;
  Vatjern -> Haukeli -> Vinjevatn; Songavatn + Bitdalsvatn (tunnels) -> Songa -> Totak;
  Foersvatn -> Kjela -> Hyljelihyl; Kjelavatn -> Vesle Kjela -> Foersvatn.

### How the data was generated / intuitive checks
- Volume is realised (historical) storage, not SHOP's planned trajectory: the daily storage change plus
  inflow of an intake reservoir correlates only 0.0 to 0.28 with its plant's daily ON fraction.
- Water values are given in EUR/MWh and behave as plant-level thresholds: price minus intake end water value
  has single-feature AUC 0.89-0.99 for most units; converting with energy equivalents (cumulative head)
  makes it much worse (0.52-0.90).
- Water value series come in 9 identical groups: Kjelavatn=Staavatn; Langesae=Foersvatn=Bordalsvatn;
  Venemo=Vaamarvatn=Totak=Hyljelihyl; Bitdalsvatn=Songavatn; Langeidvatn=Vatjern; Botnedalsvatn; Vinjevatn;
  Bandak; Byrtevatn. These match the hydraulic sub-systems.
- Price is hourly until 2025-09-30 22:00 UTC, then quarter-hourly; resampled to hourly mean.
  No missing values in price, volume, water value or labels.

### Single features
- Target: ON rate 0.516; per unit from 0.26 (Vinje_G3) to 0.75 (Lio_G1); per year 0.34 (2022) to 0.63 (2018).
- Single-feature AUC of price minus intake end water value per unit: Byrte 0.989, Vesle Kjela 0.985,
  Songa 0.972, Kjela 0.955, Hogga/Tokke/Lio ~0.90, Haukeli 0.853, Vinje 0.76-0.78. Raw price alone 0.39-0.56.
- Water value at the start of the week is much weaker than at the end (e.g. Tokke 0.61 vs 0.90).

### Pairs and groups of features
- Unit x reservoir AUC matrix (price minus each group's water value): Vinje follows its outlet Vinjevatn
  (0.88) more than its intake (0.76). Tokke units follow Vinjevatn (0.90). Lio follows Byrtevatn (0.90).
- Tokke unit patterns (G1 G2 G3 G4): 1111 46.0 %, 0000 32.8 %, 1000 10.4 %, ... => start order G1, G3, G4, G2.
  Vinje: 000 51.4 %, 111 25.9 %, 110 16.1 %, 100 6.6 % => order G1, G2, G3. (from the AGENT_GOAL sandbox check)

### Cleaning
- Hyljelihyl and Vatjern storage is a constant 50 % placeholder; excluded from storage features.
- `total_calculation_time` exists only for training cases; dropped.

## 2. Feature engineering
- (see experiments E0004+)

## 3. Models (at least two predictor types)
- LightGBM (E0001+), per-unit logistic regression (E0003), unit x hour prior (E0002).

## 4. Hyperparameter search

## 5. Model interpretation

## 6. Ensembling and final selection

## 7. Validation design
- Purged year folds (dev 2019, 2020, 2021; holdout 2022; 7 day purge) because consecutive cases share 144
  of 168 hours.
