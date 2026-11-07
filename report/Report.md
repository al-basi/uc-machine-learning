# Predicting when hydropower units run in the Tokke-Vinje river system

<div class="subtitle">TDT4173 Modern Machine Learning in Practice, course project report, autumn 2026</div>

**Kaggle team name:** [52] The Kirks

| Name | Student ID |
|---|---|
| Alper Yarenbasi | 132483 |
| Larry Cheng | 139284 |
| Magnus Weedon-fekjaer | 159534 |

<div class="box">

A hydropower company uses SINTEF's scheduling tool SHOP to plan its power plants one week at a time. For each weekly plan we get the inputs (prices, water values, reservoir levels, inflows and constraints) and must predict, for each of the 14 generating units and each of the 168 hours, the probability that SHOP switches the unit ON. The score is the ROC AUC over all units and hours.

We turned the inputs into about 290 features per unit and hour. The most useful ones come from our own simplified version of SHOP's optimisation problem, which we solve for every week. Gradient-boosted trees (LightGBM and XGBoost) then learn the rest from the labels.

Our two selected submissions are below. Both run on the CPU alone, with 4 cores and 32 GB. Both finished within 12 hours on a laptop and on a server from 2016 (6.3).

| | Short_notebook_1 | Short_notebook_2 |
|---|---|---|
| internal name | E0274 | E0298 |
| models | LightGBM + two-stage LightGBM | LightGBM + two-stage XGBoost |
| feature groups | all 19 groups (288 features) | all 19 groups (288 features) |
| MILP stops at relative gap | 0.001 | 0.01 (about half the MILP time) |
| validation AUC, mean of 2019-2021 | 0.99410 | 0.99398 |
| holdout AUC, 2022 | 0.99323 | 0.99312 |
| public leaderboard (2023) | 0.99619 | 0.99610 |
| run time: laptop / server from 2016 | 4.9 h / 13.9 h | 2.9 h / 7.9 h |
| peak memory | 16.7 to 21.6 GB | 21.7 to 32.1 GB |

</div>

<div class="toc">

1. Exploratory data analysis: the data and the physics behind the labels
2. Feature engineering, including our optimisation model of the river system
3. Models (predictor types)
4. Hyperparameters
5. Model interpretation
6. Final models and selection, with the checks we ran
7. What did not work
8. Summary

</div>

### Terms used in this report

| term | meaning |
|---|---|
| case | one SHOP run: a plan for one week (168 hours) of all 14 units. A new case starts every day. |
| unit | one generator. The 9 plants have 14 units, e.g. `Tokke_G1` to `Tokke_G4`. |
| ON / OFF | the label: whether SHOP plans the unit to run in that hour. |
| AUC | area under the ROC curve. 0.5 is random guessing and 1.0 is a perfect ranking of ON hours above OFF hours. |
| water value | what a cubic metre of water in a reservoir is worth if it is saved for later, in EUR/MWh. |
| margin | price minus a water value. A positive margin means producing now earns more than saving the water. |
| LP / MILP | linear program / mixed-integer linear program. Our small version of SHOP's optimisation problem (section 2.2). |
| validation years | 2019, 2020 and 2021. Each is predicted by a model trained on the other years ("dev" score = their mean). |
| holdout | 2022. Used only as a final check, never to choose between ideas. |
| out-of-fold (OOF) | a prediction for a case made by a model that did not see that case's year. |
| logit average | averaging two models' predictions on the log-odds scale, log(p / (1 - p)), and converting back. |
| two-stage model | first predicts how many hours a unit runs in the week, then which hours (section 3.2). |

## 1. Exploratory data analysis

The six subsections follow the six EDA items in the course's grading guide.

### 1.1 Domain knowledge

The labels are planned ON/OFF decisions from SHOP, the short-term hydropower scheduling tool made by SINTEF. They cover the Tokke-Vinje river system in Telemark, Norway, which has 17 reservoirs, 9 power plants and 14 units ([[fig:system]]).

![A simplified map of the river system, drawn from the topology file in the dataset. Water flows from the mountain reservoirs at the top down to the sea. Each red arrow is a power plant that turns the water into power on its way to the next reservoir.](figures/system.png)

SHOP maximises the income from selling power minus the value of the water it uses. Water left in a reservoir at the end of the week is worth its water value. So a unit should run when the price is above the water value of the water it uses. Three things complicate this rule:

- Starting a unit costs money, so a unit may skip a short spell of high prices or keep running through a short dip.
- The plants are connected. Water used by Vinje ends up in Vinjevatn, where Tokke uses it again, and a full or empty reservoir further down the river changes what the water upstream is worth.
- Units in the same plant share tunnels. Each extra unit loses a bit more head (pressure), and the units start in a fixed order.

SHOP first decides which units are on (unit commitment) and then how much each produces. The course introduction describes our task as predicting these ON/OFF decisions. SINTEF has also published work on predicting them with neural networks (Barjaktarevic, Kong, Yang and Naversen, 2026). Our sources were the SHOP documentation (docs.shop.sintef.energy), the course introduction slides and the dataset description. We used them only to understand the problem: all features and labels come from the competition data, and every number in our LP and MILP comes from the case inputs and the topology file in the dataset.

| plant | units | takes water from | sends water to |
|---|---|---|---|
| Hogga | 1 | Bandak | the sea |
| Tokke | 4 | Vinjevatn | Bandak |
| Lio | 1 | Byrtevatn | a river into Bandak |
| Byrte | 1 | Botnedalsvatn | Byrtevatn |
| Vinje | 3 | Vaamarvatn | Vinjevatn |
| Haukeli | 1 | Vatjern | Vinjevatn |
| Songa | 1 | Songavatn | Totak |
| Kjela | 1 | Foersvatn | Hyljelihyl |
| Vesle Kjela | 1 | Kjelavatn | Foersvatn |

### 1.2 Check whether the data is intuitive

If the basic rule holds, the share of hours ON should jump from 0 to 1 where the price passes the water value of the unit's intake reservoir. [[fig:v2_on_vs_margin]] shows that it does for most units, such as Byrte and Songa. For Vinje and Haukeli, and partly Tokke, the curve is much flatter, so their decision depends on more than their own reservoir. Vinje and Haukeli both send their water into Vinjevatn, a small lake (9 million m³) right above Tokke. This pointed us to the connections between plants, which became the most important idea in the project (section 2.2).

![Share of hours ON against the price minus the water value of the unit's intake reservoir at the end of the week, 2015-2022. The AUC in the legend is that of this single number used as a prediction.](figures/v2_on_vs_margin.png)

### 1.3 How the data was generated

Each case is one SHOP run over 168 hours, and a new case starts every day. Two cases in a row therefore share 144 of their 168 hours. A random train/validation split would leak: the model would be tested on hours it has almost seen. So we always validate on whole years, with a 7-day gap between training and validation cases ([[fig:validation]]).

![Our validation design. For each of the validation years 2019, 2020 and 2021, a model is trained on all other years up to 2021 and predicts that year. 2022 is the holdout, used only as the last check. The final model is trained on 2015-2022 and predicts the Kaggle test cases, which are scored on the public and the private leaderboard.](figures/validation.png)

The inputs of a case are the hourly prices and inflows, the storage at the start, the water values at the start and end of the week, and minimum flow and volume constraints. Two facts about how they were made mattered:

- The storage file is the real history, which does not follow SHOP's plan. The change in storage over the week is only loosely related to how much a plant was planned to run (correlation 0.41 for Tokke, -0.10 for Vinje). We use only the storage at the start of the week.
- The water values are synthetic, as the file name says. They come from a model with a longer horizon, and SHOP uses them as given. The decisions therefore follow the margin over a water value more than the price itself.

### 1.4 Individual features

Overall the target is balanced (52 % of all unit-hours are ON), but it varies a lot between units and years ([[fig:v2_share_on]]). Prices were very low in 2020 and very high in 2022, and the water values followed them. The model has to work across all these price levels, which is one reason we judge every change on three separate validation years.

![Left: share of hours ON per unit and year. Right: monthly mean price and two of the water values. The price and the water values move together over the years.](figures/v2_share_on.png)

### 1.5 Pairs and groups of features

#### Price and water value

The two move together. Their daily Spearman correlation is 0.6-0.8 ([[fig:v2_price_wv_corr]]), so neither of them alone says whether a unit runs. The difference between them does. This is why most of our features are margins: the price minus some threshold.

![Correlation between the price and the water values, per year.](figures/v2_price_wv_corr.png)

#### Which water value each unit follows

[[fig:v2_wv_auc]] shows the AUC of "price minus the end water value of reservoir X" for every unit and reservoir. The bold numbers are for the unit's own intake. Most units follow their own intake. Vinje follows Vinjevatn, the lake below it, better than its own intake, and Tokke and Haukeli sit between two reservoirs. This led to the mixed thresholds in section 2, and later to the full model of the river system.

![AUC of price minus the end water value of each reservoir group (columns), per unit (rows). Bold: the unit's own intake reservoir.](figures/v2_wv_auc.png)

#### Start order within a plant

Units in the same plant start in a fixed order. For Tokke's four units, the ON/OFF pattern is nearly always "the first k units are on":

| plant | start order | most common patterns (share of hours) |
|---|---|---|
| Tokke | G1, G3, G4, G2 | all on 0.46, all off 0.33, only G1 0.10, G1+G3 0.05, three on 0.04 |
| Vinje | G1, G2, G3 | all off 0.51, all on 0.26, G1+G2 0.16, only G1 0.07, any other 0.001 |

So the number of units a plant runs in a week is worth predicting on its own. We use this in the two-stage model (section 3.2).

### 1.6 Cleaning the data

- Prices are hourly until 30 September 2025 and every 15 minutes after that. We take hourly means.
- The 17 water value series are only 9 different series (for example Venemo = Vaamarvatn = Totak = Hyljelihyl). We keep one per group.
- The storage of Hyljelihyl and Vatjern never changes, so we leave them out of the storage features.
- `total_calculation_time` (SHOP's run time) exists only for the training cases and comes from the same run as the label, so we drop it.
- There are no missing values in the labels, prices or water values for 2015-2022.

## 2. Feature engineering

We use one row per (case, unit, hour). That gives 2,922 × 14 × 168 = 6.9 million training rows. All features are computed from the inputs of the case's own week, which are also available for the test cases. No feature uses the labels.

### 2.1 The feature groups

We built the features in groups. Each group came from something we saw in the EDA or learned about SHOP:

| group | features | what it contains | idea from |
|---|---|---|---|
| `base` | 18 | unit, hour, day, price level, rank and z-score in the week, intake water value, price minus water value | 1.2 |
| `wv_all` | 27 | price minus the water value of each of the 9 water value groups | 1.5 |
| `econ` | 29 | runs of hours above the threshold (length, margin sum compared with the start cost), rolling and daily margins | 1.1 (start costs) |
| `constraints` | 14 | minimum flows and volumes, storage above the minimum volume | 1.1 |
| `mix`, `sys` (+ run versions) | 47 | thresholds between two water values, e.g. 0.35 × Totak + 0.65 × Vinjevatn | 1.2, 1.5 |
| storage, inflow, price shape | 42 | start storage of all reservoirs, weekly inflows, shape of the price curve | 1.3, 1.4 |
| `lpt` | 16 | the effective margin and planned power from our LP of the whole river system | 2.2 |
| `milpqn` | 5 | the ON/OFF schedule from our MILP of the same system | 2.2 |
| `xplant` | 45 | what the LP and MILP do in every plant, given to every unit (5 numbers per plant) | 1.5, 6.5 |
| `extra` | 17 | weekly price statistics (quantiles, min, max, daily swing), mean price of the 14 days before the case, head of the intake, run-of-river share | 1.1, 1.4 |
| `lpz` | 12 | from the LP: the hourly water value it implies, the rank of the hour's margin in the week, smoothed planned power | 2.2 |
| `constr2` | 5 | minimum flow through the unit's own intake gate, distance to the minimum volume in hours of full use, a river deficit downstream | 1.1 |
| `pk` | 11 | share of the week above the threshold in every plant; hours above the threshold minus the rank of this hour | 1.5 |

Both submissions use all 19 groups (288 features) in their plain LightGBM. Short_notebook_2 builds `milpqn` and `xplant` from a MILP that stops at a larger gap (2.2 and 6.3). Section 2.5 explains how the groups were chosen. Reading the feature names: `pmwv_X` is price minus the end water value of reservoir X, `wve`/`wvs` the end/start water value, `in_`/`out_` the margin over the intake/outlet water value, `run_len`, `run_msum` and `run_value` describe the current run of hours above the threshold, and `roll k` is a rolling mean over k hours.

### 2.2 Feature extraction with a model of the river system (LP and MILP)

The mixed thresholds in 2.1 are only an approximation, because SHOP optimises all reservoirs together. So we wrote a small version of SHOP's problem and solve it for every case. It contains:

- the water balance of all 17 reservoirs, hour by hour, with rivers and tunnels between them,
- unit capacities, minimum and maximum discharge, start costs,
- minimum flows and minimum volumes,
- the water value: every cubic metre left at the end of the week is worth the end water value of its reservoir.

All numbers come from the case's inputs and the topology file in the dataset. No number in it is fitted to the labels. The one thing taken from the labels is the start order of the Tokke and Vinje units (1.5). We solve it in two forms with HiGHS, a free solver that comes with SciPy:

#### LP (linear program)

The ON/OFF variables are allowed to take any value between 0 and 1. The solver then also returns the *shadow price* of water in each reservoir and hour: what one more cubic metre is worth there right now. From it we compute

> effective margin = price − intake water value − (shadow price at intake − shadow price at outlet), per MWh.

This is the threshold a unit really faces when the system is constrained, for example when Vinjevatn is full or empty. All 3,647 cases (train and test) solve in about five minutes on 16 cores.

#### MILP (mixed-integer linear program)

The ON/OFF variables must be 0 or 1, so start costs and minimum loads count in full. This gives an actual ON/OFF schedule. In Short_notebook_1 it runs with no time limit and a relative optimality gap of 0.001, and in Short_notebook_2 with a gap of 0.01. With no time limit, the solver stops at the same point on any machine, so the answer is the same. Most cases solve in seconds (median 6.6 s), but 207 of the 3,647 need more than a minute and the slowest needs 44 minutes.

Our first version scored 0.9874 with the LP margin (step "first LP" in [[fig:selection]]). When we compared its schedules with the labels, the share of ON hours per week was off by 0.28 on average, so the model itself was wrong. We looked for what SHOP includes and we had left out, and found three corrections:

1. Water that bypasses a plant pays for it. At first a plant could send its water around the plant below it at the small bypass cost in the topology file. The water reached the lower reservoir and kept its value without producing anything, so plants along a river behaved as if they were not connected. Now a river leaving a reservoir is charged the water value it skips. This matches what we saw in 1.5, where Vinje followed the lake below it.
2. Head losses. Water loses pressure in the shared tunnel, and the loss grows with the total flow. So each extra unit in a plant produces less from the same water, and a later unit in the start order needs a higher price. The loss factors come straight from the topology file.
3. The feeding tunnel and the efficiency curves. The tunnel from Totak to Vaamarvatn counts as a head loss for Vinje. The MILP also gets each unit's curve of power against water use (a fixed amount at minimum load, then two straight pieces up to full load).

[[fig:v2_lp_units]] shows the effect per unit of the LP and MILP results on their own, with no trained model. The Vinje units gain the most from correction 1 (from about 0.80 to 0.92-0.97). Lio only improves with the MILP, where its start cost counts in full.

![AUC of a single number per unit and hour from each version of the physics model, on 2015-2021, with no trained model. The MILP shown here had a 60-second time limit per case; the final MILP has none.](figures/v2_lp_units.png)

Because nothing in the physics model is fitted, we can compare early and late years directly. The corrections help in both, so they are not tuned to one period:

| physics model | LP margin AUC, 2015-2018 | LP margin AUC, 2019-2021 | MILP weekly error, 2015-2018 | MILP weekly error, 2019-2021 |
|---|---|---|---|---|
| first model | 0.902 | 0.879 | 0.285 | 0.275 |
| + correction 1 | 0.958 | 0.949 | 0.165 | 0.159 |
| + correction 2 | 0.967 | 0.959 | 0.134 | 0.132 |
| + correction 3 | 0.968 | 0.960 | 0.112 | 0.112 |

The weekly error is the root mean square error of each unit's share of ON hours in a case. In the full LightGBM model, the three corrections raised the validation AUC from 0.9874 to 0.9933.

We could also check correction 2 against the labels. For each unit and case up to 2018 we found the price threshold that best separates its ON and OFF hours, relative to the first unit of the plant. The head losses in our model predict the same order of the units as the labels (Tokke G1 < G3 < G4 < G2, Vinje G1 < G2 < G3), but a smaller spread (Tokke G2 needs 1.08 times the water of G1 in the model, while its threshold in the labels is 1.24 times). So the head losses explain the direction, and the trees learn the rest. The labels were used only for this check, not to set any number.

The later groups `xplant`, `lpz` and parts of `pk` are further summaries of the same LP and MILP solutions: what every other plant is doing, the water value the LP implies for each hour, and how the hour ranks within the week.

### 2.3 Features against the target

[[fig:single_auc]] shows the AUC of each feature on its own, on a random sample of 200,000 training rows (an AUC below 0.5 is flipped, so 0.5 means useless). The best single features all come from the LP and MILP: the smoothed LP power plan (`lpz_pf_r13`, 0.971), the share of the week the MILP runs the unit (`milpqn_u_wk`, 0.967) and the LP margin runs (`lpt_run_msum`, 0.966). The plain margin `p_minus_wve` reaches 0.868. Raw levels are weak on their own: price 0.55, intake water value 0.77, storage 0.64 and inflow 0.58.

![Left: the 25 strongest single features. Right: the strongest feature in each group. AUC of the feature alone on 200,000 random training rows.](figures/single_auc.png)

Some groups are weak alone but still help the model, because they change the meaning of other features. `extra` and `constr2` are examples. The gain of a group inside the model is what we used to select groups (2.5).

### 2.4 Correlation between features

[[fig:correlation]] shows the Spearman correlation between a selection of central features. It shows three patterns:

- The price hardly correlates with the margin `p_minus_wve` (-0.08) but does with the water value (0.67). A high price usually comes with a high water value, so the price level changes the threshold more than the decision.
- The margins over different thresholds are strongly correlated with each other. For example, the LP margin `lpt_m` and the plain margin correlate at 0.80, and the MILP decision `milpqn_u` follows the LP margin at 0.83. They carry the same signal with slightly different thresholds.
- Some LP summaries add information that the margin itself does not have: the rank of the hour's LP margin within the week (`lpz_m_rank`) correlates only 0.22 with the margin.

Tree models cope well with correlated features, because they split on whichever works best. So we kept or dropped whole groups by validation (2.5) instead of pruning correlated features one by one. The correlation is also why a partial dependence plot of a single margin is almost flat (section 5.2).

![Spearman correlation between central features, on the same 200,000 rows.](figures/correlation.png)

### 2.5 Feature selection

We selected whole groups, greedily. In each round we added the group that raised the validation AUC the most. A change was kept only if it passed our keep rule, which was fixed before the runs:

- the mean validation AUC (2019-2021) rises by at least 0.0002 (larger than the noise between random seeds, about 0.00005),
- it rises in at least 2 of the 3 validation years,
- the 2022 holdout does not drop.

[[fig:selection]] shows the validation AUC after each kept step. The first six steps are margins we built by hand. The next five are the LP and MILP of section 2.2. The last steps add the later summaries.

![Validation AUC after each kept step of the greedy group selection (LightGBM, same settings). The right panel zooms in on the last steps. "corr." = the corrections of section 2.2.](figures/selection.png)

Some steps need a comment:

- We removed the MILP's time limit so that the schedule, and with it the notebook output, is the same on any machine. The score stayed the same (0.99330 to 0.99331).
- `xplant` and `extra` passed one at a time (+0.00024 and +0.00009 in all three years) and together (+0.00034).
- `lpz`, `constr2` and `pk` each gained less than 0.0002 alone (+0.00017, +0.00010 and +0.00007). Together they gained +0.00027 for the plain model and passed the rule. For the two-stage model they gained +0.00019, just under the limit but positive in all three years and on the holdout, so we kept them there too.

Groups that we tried and dropped are listed in section 7.

## 3. Models (predictor types)

### 3.1 The model types we tried

All models were judged on the same validation years. The table shows the best result of each type with the features it was run on. Earlier types were run on older features, so the rows are not all on equal terms. Rows marked "final features" use the same 260-288 features as the submissions.

| model | features | 2019 | 2020 | 2021 | mean |
|---|---|---|---|---|---|
| unit × hour average (baseline, no inputs) | none | 0.622 | 0.598 | 0.559 | 0.593 |
| logistic regression per unit | 5 features | 0.920 | 0.878 | 0.895 | 0.898 |
| neural network over all units (1D CNN + BiGRU over the week) | first LP | 0.984 | 0.964 | 0.980 | 0.976 |
| neural network per unit, shared weights (dilated 1D CNN + BiGRU) | LP and MILP, no `xplant` | 0.992 | 0.987 | 0.989 | 0.990 |
| CatBoost | final features without `lpz`, `constr2`, `pk` | 0.994 | 0.991 | 0.994 | 0.993 |
| XGBoost | LP and MILP, no `xplant` | 0.994 | 0.990 | 0.995 | 0.993 |
| two-stage XGBoost without the MILP | final features without `milpqn`, `xplant` | 0.9942 | 0.9908 | 0.9943 | 0.9931 |
| **two-stage XGBoost** | final features | 0.9944 | 0.9916 | 0.9955 | **0.9938** |
| **LightGBM** | final features | 0.9945 | 0.9917 | 0.9956 | **0.9939** |
| **two-stage LightGBM** | final features | 0.9945 | 0.9917 | 0.9956 | **0.9939** |

All values are for one seed. Averaging 3 seeds, as the submissions do, adds about 0.0001.

Gradient-boosted trees on feature rows were clearly best. On the same features, LightGBM, XGBoost and CatBoost were close to each other: 0.9874, 0.9875 and 0.9862 on the first LP. On the final features the two-stage XGBoost scored 0.9938 against 0.9939 for LightGBM, and on the features without `lpz`, `constr2` and `pk` CatBoost scored 0.9931 against 0.9937 for LightGBM. LightGBM was slightly better and much faster on CPU, so we used it for most experiments. Short_notebook_2 pairs it with the two-stage XGBoost. Switching library moved the score far less than the feature work did. Leaving out the MILP cost 0.0007 for the two-stage XGBoost (0.9931 against 0.9938), so we kept it in both submissions even though it takes most of the run time.

We also compared the classic model types from the course on the final features. To keep the slow ones feasible, each model was trained on 200,000 random rows of the training years and scored on 200,000 random rows of the validation year. Missing values were filled with the training median, and all features were standardised on the training rows. LightGBM on the same sample is the reference:

| model (200,000 training rows) | 2019 | 2020 | 2021 | mean |
|---|---|---|---|---|
| Gaussian naive Bayes | 0.9639 | 0.9580 | 0.9100 | 0.9440 |
| SVM with RBF kernel (20,000 rows) | 0.9823 | 0.9800 | 0.9534 | 0.9719 |
| k-nearest neighbours (k = 50) | 0.9804 | 0.9778 | 0.9640 | 0.9741 |
| logistic regression | 0.9867 | 0.9831 | 0.9712 | 0.9803 |
| neural network (MLP, 256-128) | 0.9877 | 0.9850 | 0.9737 | 0.9822 |
| linear SVM | 0.9864 | 0.9828 | 0.9792 | 0.9828 |
| decision tree (depth 12) | 0.9861 | 0.9811 | 0.9848 | 0.9840 |
| random forest (300 trees) | 0.9914 | 0.9889 | 0.9928 | 0.9910 |
| AdaBoost (300 trees of depth 3) | 0.9912 | 0.9890 | 0.9933 | 0.9912 |
| **LightGBM** | 0.9936 | 0.9914 | 0.9950 | **0.9933** |

Ensembles of trees beat the single tree, and boosting beat bagging. The linear models, the distance-based models and naive Bayes lost the most in 2021. AdaBoost came closest to LightGBM but took about 1 hour per year on 200,000 rows, against 20 seconds for LightGBM.

### 3.2 The two-stage model

Most of the remaining error is in the number of hours a unit runs in a week. The order of the hours within the week is mostly right (section 6.5). This led to a two-stage model:

1. Stage 1 predicts each unit's share of ON hours in the week, from the weekly means of the hourly features (a small LightGBM).
2. Stage 2 is the hourly LightGBM, with the stage-1 predictions of all 14 units as extra features, so every unit sees how much the other units are expected to run.

To avoid leakage, stage 1 is trained on 5 blocks of time. Each training case gets its stage-1 prediction from a model that did not see it, as a test case would. Alone, the two-stage model scores about the same as the plain one, but the two make different errors, so their average is better than either (section 3.4). Stage 2 can also be XGBoost. Short_notebook_2 uses that version, with stage 1 unchanged.

### 3.3 Neural networks

We tried two neural networks that see the whole week at once. One takes all units together. The other runs once per unit with shared weights and a summary of the other units. Both need a GPU to train in reasonable time (we used NVIDIA A100 and H100 cards on NTNU's IDUN cluster). They were weaker than the trees alone. The per-unit network rose from 0.982 to 0.990 when given the corrected LP and MILP features, so the physics helped this model type as much as it helped the trees.

The network makes different errors from the trees. Adding it with a fixed weight of 0.1 to our best tree blend gave +0.00013 on validation and +0.00010 on the holdout, positive in all years. That is below our limit of 0.0002, and the network would make the notebook depend on a GPU. The final submissions therefore contain no neural network.

### 3.4 Combining models: blending and stacking

Each final submission averages a plain LightGBM and a two-stage model: two-stage LightGBM in Short_notebook_1 and two-stage XGBoost in Short_notebook_2. The average is taken on the logit scale with equal weights. We tested whether a fitted combination would do better, on our strongest blend at the time (LightGBM, two-stage XGBoost and 0.1 × the neural network, with weights fixed in advance). Everything that is fitted was fitted on two validation years and scored on the third. The holdout is the cleanest test, because its members were trained only on the validation years.

| method (compared with the fixed weights) | validation | holdout |
|---|---|---|
| hill climbing over 17 candidate members | -0.00001 | -0.00001 |
| logistic regression on the members' logits (stacking) | -0.00001 | -0.00000 |
| average of ranks | +0.00000 | -0.00010 |
| average of probabilities | -0.00003 | +0.00011 |
| smoothing over neighbouring hours | -0.00001 | -0.00004 |
| a second LightGBM on the members' predictions | -0.00039 | -0.00068 |
| a LightGBM on the remaining error | -0.00027 | -0.00033 |
| one logistic regression per plant | -0.00032 | -0.00029 |
| calibration per unit | -0.00049 | -0.00013 |

None passed the keep rule, and the more flexible methods lost the most. They fit the two training years too closely. Hill climbing ended close to the fixed weights. For the final submissions we kept the plain average with equal weights.

## 4. Hyperparameters

We first ran two Optuna searches (Tree-structured Parzen Estimator, 32 and 40 trials, objective = validation AUC). The best trials were at most 0.0007 better than the values we had set by hand. That is close to the noise, and the best parameters did not carry over to the next feature set, so they did not pass the keep rule. After that we changed one parameter at a time and used the same keep rule as for features (2.5). A cross-validated grid search would have cost too much: one LightGBM fit on 6.9 million rows takes about 10 minutes even on 28 cores, and each setting needs 3 years × 3 seeds.

| parameter tested (LightGBM) | result | decision |
|---|---|---|
| learning rate 0.1 → 0.05, with 900 rounds | better | kept |
| `min_data_in_leaf` 500 → 2000, `lambda_l2` 1 → 10 | better in all three years | kept |
| learning rate 0.025 with 1800 rounds (retested on the final features) | +0.00001 on the seed mean, 3× the training time | dropped |
| `min_data_in_leaf` 5000, `lambda_l2` 30 (final features) | -0.00007 | dropped |
| 63 or 255 leaves instead of 127 | no gain | dropped |
| 63 leaves, `min_data_in_leaf` 900, `feature_fraction` 0.5 together | -0.00007 | dropped |
| `feature_fraction` 0.5 (tested twice) | 0.0000 and worse | dropped |
| bagging fraction 0.5 | -0.0003 | dropped |
| `max_bin` 1023 | no gain | dropped |
| extra trees (random split points) | -0.00021 | dropped |
| higher weight on recent years | no gain | dropped |
| train on every third hour only | -0.00001 at two thirds of the time | not needed |

Stage 1 of the two-stage model is small and fast. Its settings were set once by hand and not tuned. The LP and MILP have a few settings of their own (the solver gap and whether there is a time limit). These were set by hand, never tuned on the labels.

#### The values in the short notebooks

| model | hyperparameters |
|---|---|
| LightGBM (plain model, and stage 2 of the two-stage model) | learning rate 0.05, 900 rounds, 127 leaves, `min_data_in_leaf` 2000, `feature_fraction` 0.8, bagging fraction 0.7 every round, `lambda_l2` 10, `max_bin` 255, `unit_id` as a categorical feature |
| stage 1 of the two-stage model (LightGBM) | learning rate 0.03, 600 rounds, 31 leaves, `min_data_in_leaf` 50, `feature_fraction` 0.7, bagging fraction 0.8, `lambda_l2` 1, 5 time blocks |
| XGBoost (stage 2 of Short_notebook_2) | learning rate 0.05, 800 rounds, leaf-wise growth with 127 leaves, `min_child_weight` 50, subsample 0.7, column sample 0.8, `lambda` 1, `max_bin` 256 |
| MILP (HiGHS) | no time limit; relative gap 0.001 in Short_notebook_1 and 0.01 in Short_notebook_2 |
| ensemble | 3 seeds per model; plain and two-stage model averaged in logit space with equal weights |

For all XGBoost runs in section 3 we used the same tree size as LightGBM, with the values in the table. For the per-unit neural network we compared six settings (width, recurrent layer size and depth, dropout, learning rate, epochs, batch size) and used width 256, a BiGRU of 256 × 2, dropout 0.2, learning rate 0.0005, 60 epochs and batch size 8.

## 5. Model interpretation

The analyses below use the plain LightGBM model inside Short_notebook_1 (E0274), with all 288 features. Short_notebook_2 (E0298) contains the same LightGBM model, with the MILP features computed at gap 0.01, so the results apply to both submissions. To explain predictions the model has not been trained on, we trained it on all years except 2021 and explained 300,000 random rows from 2021.

### 5.1 Feature importance with SHAP

SHAP splits each prediction into one contribution per feature (on the log-odds scale). We use the TreeSHAP implementation that comes with LightGBM. [[fig:shap]] shows the mean absolute contribution of the top features and the share of each feature group.

![SHAP values of the plain LightGBM model of Short_notebook_1. Left: the 25 features with the largest mean absolute SHAP value (green = the groups `lpt`, `milpqn`, `lpz` and `xplant`, built from the LP and MILP solutions). Right: share of the total importance per feature group.](figures/shap.png)

The most used feature is the MILP's decision for the hour (`milpqn_u`). Next come the unit's identity, the LP margin (`lpt_m`) and the power the LP plans for the unit (`lpt_pf`). The four groups built from the LP and MILP solutions (`lpt`, `milpqn`, `lpz` and `xplant`) carry 63 % of the total importance, and the 18 base features carry 11 %. SHAP splits the credit between correlated features, so these shares say what the model uses. What it would lose without a group is the gain measured in 2.5. `unit_id` ranks high because the share of ON hours differs a lot between units (1.4).

The MILP decision ranks first for all 14 units. The features in second and third place show where the units differ:

| unit | 2nd | 3rd |
|---|---|---|
| Hogga, Tokke G1, Tokke G3, Byrte, Vinje G2 | `lpt_m` | `lpt_pf` |
| Vinje G1 | `lpt_pf` | `lpt_m` |
| Tokke G2, Tokke G4, Vinje G3 | `lpt_m` | `lpt_m_z` |
| Vesle Kjela | `lpt_m_z` | `lpt_m` |
| Songa | `lpt_m` | `lpt_run_value` |
| Lio | `lpt_pf` | `milpqn_u_wk` |
| Kjela | `lpt_m` | `milpqn_u_wk` |
| Haukeli | `milpqn_u_wk` | `lpt_m` |

`lpt_m_z` is the LP margin scaled within the week, and `milpqn_u_wk` is the share of the week the MILP runs the unit. The later units in a start order (Tokke G2 and G4, Vinje G3) use the scaled margin, which ranks the hours within the week. Lio, Kjela and Haukeli use the MILP's weekly share. For Lio this fits 2.2, where only the MILP, with its full start cost, explained Lio well. Haukeli has the largest weekly error of all units (6.5), and its model leans most on this weekly summary.

### 5.2 Partial dependence: what happens when the price changes

A normal partial dependence plot changes one feature and keeps the others fixed. For a margin feature this is almost flat, because many other features carry the same information (2.4) and the model can use any of them. We checked this for the LP margin `lpt_m`: moving it across its whole range, with all other features fixed, changes the mean predicted ON probability by 0.007 to 0.034 for the six units we tested. For the plain margin and the mixed thresholds the change is at most 0.003.

We therefore made a "what-if" version that changes the input instead of a single feature. We add a constant to every hourly price of a case, rebuild all the features, solve the LP and MILP again at the new prices, and average the predicted ON probability for each unit over 150 cases from 2021 ([[fig:price_shift]]).

![What-if partial dependence on the price level. Each line is the mean predicted ON probability of one unit when every hourly price is shifted by the amount on the x-axis. Dashed lines are the second and later units of a plant.](figures/price_shift.png)

All 14 curves rise with the price, and none of them drops between two of the 17 steps. A higher price gives more hours ON, as the basic rule in 1.1 says it should. The model has no monotonicity constraint, so this comes from the features and the labels alone. The start order from 1.5 also holds at every price level: Tokke G1 lies above G3, G3 above G4 and G4 above G2, and Vinje G1 lies above G2 and G2 above G3.

The slopes differ a lot between units. Between -10 and +10 EUR/MWh, Songa, Hogga and Byrte gain 0.014 to 0.016 in mean ON probability per EUR/MWh, while Kjela, Vesle Kjela and Vinje G3 gain about 0.005. Songa flattens out above +10, at 0.56 to 0.65. Kjela is off most of the time at the real prices (0.11) and rises fastest at the top of the range, to 0.40 at +40. Vesle Kjela is the opposite case and still runs 37 % of the hours at -40. Vinje G3, the last unit in Vinje's start order, moves least of the three Vinje units (0.30 at the real prices, 0.52 at +40). It is also one of the two weakest units in 6.5.

## 6. Final models and selection

### 6.1 The two submissions

Both submissions have the same structure. The raw data go through the feature pipeline, including the LP and MILP. Then a plain LightGBM and a two-stage model are trained with 3 seeds each on all training years 2015-2022, and their logits are averaged with equal weights. The two-stage model is LightGBM in Short_notebook_1 and XGBoost in Short_notebook_2, and Short_notebook_2 stops the MILP at a gap of 0.01 instead of 0.001.

| | Short_notebook_1 (E0274) | Short_notebook_2 (E0298) |
|---|---|---|
| plain model | LightGBM, 288 features (all groups) | LightGBM, 288 features (all groups) |
| two-stage model | LightGBM, 271 features (all groups except `extra`) | stage 1 LightGBM, stage 2 XGBoost, 288 features |
| MILP gap | 0.001 | 0.01 |
| validation 2019 / 2020 / 2021 | 0.99460 / 0.99196 / 0.99574 | 0.99458 / 0.99183 / 0.99552 |
| validation mean | **0.99410** | 0.99398 |
| holdout 2022 | **0.99323** | 0.99312 |
| forward test, mean of 2019-2022 | **0.99377** | 0.99372 |
| public leaderboard (2023) | **0.99619** | 0.99610 |

The two-stage LightGBM leaves out `extra`, because adding it there lowered the holdout (0.99289 instead of 0.99300 per seed). The run times and memory use are in 6.3.

### 6.2 Why these two

We chose with the validation years and the holdout first, and used the public leaderboard only as a check. The public score covers only 2023, and we did not want to tune to it.

- Short_notebook_1 is the best model without a neural network on validation, and tied for best on the holdout. Its public score agrees.
- Short_notebook_2 replaces the two-stage LightGBM with the two-stage XGBoost, so the two submissions use different libraries for half of the blend. With the MILP at gap 0.001 this blend scored 0.99412 on validation and 0.99324 on the holdout, the same as Short_notebook_1, but its two-stage XGBoost alone took 12.4 hours on the server from 2016. At gap 0.01 the blend scores about 0.0001 lower and finishes in 7.9 hours there (6.3). The two submissions have a Spearman correlation of 0.998 on the test cases.

We also considered a fast choice: the two-stage XGBoost without the MILP (E0287). It ran in 1.7 hours on the server from 2016 and in 37 minutes on the laptop, but scored 0.0008 lower on validation and 0.0005 lower on public. Since both of our final notebooks finished well within 12 hours on the laptop, we chose the stronger one. Pairs with the neural network scored up to 0.00015 higher on validation, but they need a GPU.

#### Forward test and reweighted validation

The normal folds train on years after the validation year as well as before. To check that this does not flatter the score, we also ran a *forward* test, where each year is predicted by models trained only on earlier years. Both submissions lose at most 0.0003 in any year. The two stay within 0.00022 of each other in every year: Short_notebook_2 is slightly ahead in 2019 and 2020 and Short_notebook_1 in 2021 and 2022 (mean 0.99377 against 0.99372). We also scored the validation cases with weights that make their inputs (price and water value levels) look like the test period. Short_notebook_1 was ahead of the same blend without `lpz`, `constr2` and `pk` there too (0.99429 against 0.99418).

#### Limits

We have only four years with labels, and all of them were used while developing the models. The differences between years (about 0.0022 between the best and worst validation year) are far larger than the differences between our best candidate models (0.0002). The private leaderboard may rank the candidates differently.

### 6.3 Running the short notebooks

Both notebooks start from the raw data and need no GPU and no internet. All runs used 4 CPU cores and 32 GB of memory, with the packages in `requirements.txt` (LightGBM 4.7, XGBoost 3.4, SciPy 1.18 with the HiGHS solver, NumPy 2.5, pandas 3.0). On NTNU's IDUN cluster each run was in a container limited to 4 cores and 32 GB, with the network blocked, on a newer server (Intel, 2021 generation, Short_notebook_1 only) and on an older one (Intel, 2016 generation). One run of Short_notebook_1 had only 28 GB. We also ran both notebooks on a laptop (Intel Core Ultra 7 258V, 32 GB, Ubuntu 24.04), using only its 4 performance cores:

{{runs}}

The output column compares the notebook's file with the file from our training pipeline (Spearman correlation), or for the laptop runs, the public score. IDUN records the exact peak memory of the process. On the laptop (marked *) the memory was sampled once per minute, so short peaks can be missed. This matters for Short_notebook_2. Its peak of 32.1 GB on IDUN (29.9 GiB, 93 % of the 32 GiB limit) is most likely the short moment when XGBoost builds its training matrix from a copy of the 6.9 million training rows, and the laptop samples did not catch it.

Both notebooks finish within 12 hours on every machine we ran them on. The laptop is about twice as fast as the newer server, and the server from 2016 is about 1.5 times slower than the newer one. Most of the time goes to the LP and MILP (about 7.4 h of the 9.4 h for Short_notebook_1 on a newer server). The rest is feature building and training 12 models (2 models × 3 seeds, the two-stage model with its stage 1).

#### Making the MILP faster

We measured the time of every MILP case to see where the time goes. The median case takes 6.6 seconds, but the cases that need more than a minute take about half of the total time. About 90 % of the cases are solved at the root node, so a limit on the number of branch-and-bound nodes does not help. Better scheduling of the cases over the 4 cores saved only 2-3 %. Stopping the MILP at a relative gap of 0.01 instead of 0.001 halved its time. On a sample weighted towards the slowest cases, it changed 0.8 % of the unit-hours in the schedule. The blend of Short_notebook_1 then took 7.9 hours instead of 13.9 on the server from 2016 and scored about 0.0001 lower on validation and public. Short_notebook_2 uses this gap so that it stays within 12 hours on the server from 2016. Short_notebook_1 keeps the 0.001 gap, since it runs in 4.9 hours on the laptop.

#### Reproducing the Kaggle score

The three runs of Short_notebook_1 on IDUN give exactly the same file, byte for byte, and we submitted that file (public 0.99619, the score in our tables). For Short_notebook_2 we submitted the file from its IDUN run (public 0.99610). The laptop runs gave the same public scores. The notebook files are almost but not exactly the same as the files we first submitted from our training pipeline (Spearman correlation 0.9994 for both). The pipeline file of Short_notebook_1 scored 0.00003 lower on public, and that of Short_notebook_2 scored the same. The LP and MILP results agree to 5 decimals, so we think tiny floating-point differences are amplified by the rank features in `lpz`, but we have not confirmed this. The difference is far too small to change the ranking against the virtual teams.

### 6.4 Leakage checks

Nothing here uses labels of the validation years, the storage during the week, or `total_calculation_time`. As a further check, we retrained the models with the training labels shuffled at random and scored them against the real labels. A pipeline without leakage should then score about 0.5:

| model (shuffled labels) | permutations | AUC |
|---|---|---|
| plain LightGBM, Short_notebook_1 | 5 | 0.508 (mean; standard error about 0.010) |
| two-stage LightGBM, Short_notebook_1 | 1 | 0.500 |
| plain LightGBM, Short_notebook_2 | 3 | 0.503 (mean) |
| two-stage XGBoost, Short_notebook_2 | 3 | 0.495 (mean) |

All are close to 0.5. A single permutation varies by about ±0.03, which is why we ran several for the main models.

#### Overfitting

The validation mean and the 2022 holdout rose together across all three physics corrections, which contain no fitted numbers. Ideas that improved validation but lowered the holdout were dropped (red dots in [[fig:progress]]). We looked at the public score only after a model had been judged on validation and the holdout.

### 6.5 Where the model still errs

[[fig:errors]] shows the out-of-fold AUC of Short_notebook_1 per unit, year and month.

![Left: AUC per unit and year for Short_notebook_1 (2019-2021 out-of-fold, 2022 holdout). Right: AUC per month of the validation years.](figures/errors.png)

- The weekly level. If we shift each unit's predictions in each week so that their mean matches the true share of ON hours, the AUC rises from 0.992-0.996 to 0.998-0.999 in every validation year. The ranking of hours within a week is therefore nearly right, and most of the error is in how much a unit runs that week. The two-stage model and `xplant` were aimed at this error.
- Two units. Vinje G3 (0.959-0.985) and Haukeli (0.971-0.989) are the weakest, and they have the largest weekly errors (root mean square error of the weekly share 0.13 and 0.17, against 0.04-0.06 for Byrte, Lio and Tokke G1). Vinje G3 is the last unit to start in its plant. Haukeli was also the unit that the plain water value explained worst in 1.2. Lio dropped in 2022 (0.980), the year with the most extreme prices.
- Two months. July 2020 is the weakest month (0.970) and November 2020 the next (0.983). The mean price in July 2020 was only 1.4 EUR/MWh, the lowest of 2015-2021. Low prices alone do not explain it: June 2020 was just as low (1.45 EUR/MWh) and scores 0.989.

We also asked whether SHOP's plan from the day before could help, since daily cases share 144 hours. But neighbouring cases agree on only 87 % of their shared hours, and not more at the start of a case than later, so we did not build it as a feature.

## 7. What did not work

We logged {{n_experiments}} experiments. Each changed one thing and was judged by the same keep rule. [[fig:progress]] shows all of them: most ideas did not help, and the big jumps came from the LP (around experiment 140) and the physics corrections (around 210).

![Validation AUC of every experiment in the order we ran them. The line is the best model so far. Red: better on validation but worse on the 2022 holdout, so treated as overfitting and dropped.](figures/progress.png)

| idea | result |
|---|---|
| stacking a second model on out-of-fold predictions | better on validation, worse on 2022 (overfit) |
| fitted blend weights, rank or probability averages, a second LightGBM on top, calibration per unit | none better than the plain average (3.4) |
| adding XGBoost, CatBoost or per-plant models to the LightGBM blend | small gains, below the limit |
| adding the neural network to the trees | +0.00013, below the limit; needs a GPU |
| the schedule from the first MILP, before the corrections | better on validation, worse on 2022 (overfit) |
| head losses on top of the first LP, before correction 1 | within the noise (they helped after correction 1) |
| post-processing over the hours with a hidden Markov model | -0.00017 |
| learning the weekly threshold directly with a custom objective | about 0.97 as a model of its own, far below the trees |
| storage during the week (it is real history, not SHOP's plan) | strong alone, adds nothing on top of the other features |
| an LP with 4 × the start costs, for the own unit or for all plants | -0.00005 and 0.0000 |
| the full water balance of each plant in hours of full discharge | +0.00001 |
| water budget and spill pressure | +0.00002 |
| distance to the next switch in the LP and MILP plans | +0.00001 to +0.00002 |
| local Norwegian time and summer time (the data use UTC) | -0.00002 |
| fixed unit data (capacity, start cost, start order) as numbers | -0.00005 |
| all remaining small groups added to the final features at once | +0.00002, positive in only 2 of 3 years |
| more hyperparameter tuning | within the noise (section 4) |

Two ideas in this table worked later. The first MILP overfitted and head losses gave nothing while the model still let water bypass plants almost for free. After correction 1 both gave gains ([[fig:selection]]). For this reason we retested older ideas after each large change to the features.

## 8. Summary

The labels are the output of an optimisation, so the most useful features came from solving a simplified version of that optimisation ourselves. Three physical corrections to this LP/MILP raised the validation AUC from 0.9874 to 0.9933 without fitting any new numbers. Summaries of the same solutions for all plants raised a single LightGBM to 0.9939, and the final blend reaches 0.9941. A plain LightGBM and a two-stage LightGBM, averaged with equal weights, gave the best and most stable result. Fitted blends, stacking and more tuning did not beat it. Our second submission swaps the two-stage LightGBM for a two-stage XGBoost and stops the MILP earlier, so it runs in 7.9 hours even on a server from 2016. The remaining error is mostly about how many hours a unit runs in a given week, especially for Vinje G3 and Haukeli.

All experiments with their settings and scores are listed in `experiments/registry.csv` in our repository.
