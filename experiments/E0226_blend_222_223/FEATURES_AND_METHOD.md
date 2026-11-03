# Features og metode i E0226

E0226 er modellen vår med høyest public-score (0.99602). Den er et snitt av to LightGBM-modeller som bruker de samme 198 featurene. For hver case løser vi også en forenklet utgave av SHOP-problemet, og svaret brukes som features. De 21 featurene derfra står for 58 % av SHAP-verdien i E0222.

| Modell | Dev (snitt 2019-2021) | Holdout 2022 | Public (2023) |
|---|---|---|---|
| E0222, vanlig LightGBM | 0.99343 | 0.99321 | ikke sendt inn |
| E0223, to trinn | 0.99370 | 0.99308 | ikke sendt inn |
| **E0226, snittet av dem** | **0.99367** | **0.99320** | **0.99602** |

`registry.csv` kan vise litt andre dev-tall, fordi den bruker snitt per frø for medlemmene og en vektet blanding for E0226. 0.99367 gjelder det vi faktisk sendte inn.

## Features

Hver rad er én (case, enhet, time), og én case er 14 enheter × 168 timer. En case bygges bare fra sine egne data.

Ord som går igjen:

- **Vannverdi:** hva vannet i et magasin er verdt (EUR/MWh). `wve` er verdien ved slutten av uka (dag d+7), `wvs` ved starten.
- **Inntak og utløp:** magasinet enheten tar vann fra, og magasinet den slipper vannet til.
- **Margin:** pris minus en terskel. Er den positiv, lønner det seg å kjøre.
- **Økonomiblokken:** 13 features som beskriver én margin, med et prefiks foran:
  - `frac_above_wk`: andel av ukas timer med positiv margin
  - `run_len`, `run_msum`, `run_pos`: lengde, sum og posisjon i perioden med samme fortegn som denne timen
  - `run_value`: om den perioden betaler for en start (`run_msum` × p_max / startkostnad)
  - `m_z`: marginen delt på ukas prisstandardavvik
  - `roll3`, `roll7`, `roll13`, `roll25`: glidende snitt over så mange timer
  - `day_mean`, `day_max`, `day_frac_above`: døgnets snitt, maks og andel positive timer

**`base` (18 features, 13.9 % av SHAP).** Enhet, tid, pris og inntaksmagasin.

`unit_id`, `t`, `hod`, `dow`, `doy`, `price`, `wve_in`, `wvs_in`, `p_minus_wve`, `p_div_wve`, `p_minus_wvs`, `p_rank_wk`, `p_z_wk`, `p_mean_wk`, `p_std_wk`, `vol_in_frac`, `inflow_in`, `inflow_in_wk`

**`wv_all` (27 features, 7.5 % av SHAP).** For 9 magasiner, ett per gruppe med lik vannverdi: pris − sluttvannverdi (`pmwv_`), sluttvannverdi (`wve_`) og startvannverdi − sluttvannverdi (`wvtrend_`).

`pmwv_Kjelavatn`, `wve_Kjelavatn`, `wvtrend_Kjelavatn`, `pmwv_Foersvatn`, `wve_Foersvatn`, `wvtrend_Foersvatn`, `pmwv_Totak`, `wve_Totak`, `wvtrend_Totak`, `pmwv_Botnedalsvatn`, `wve_Botnedalsvatn`, `wvtrend_Botnedalsvatn`, `pmwv_Songavatn`, `wve_Songavatn`, `wvtrend_Songavatn`, `pmwv_Vatjern`, `wve_Vatjern`, `wvtrend_Vatjern`, `pmwv_Vinjevatn`, `wve_Vinjevatn`, `wvtrend_Vinjevatn`, `pmwv_Bandak`, `wve_Bandak`, `wvtrend_Bandak`, `pmwv_Byrtevatn`, `wve_Byrtevatn`, `wvtrend_Byrtevatn`

**`econ` (29 features, 3.9 % av SHAP).** Økonomiblokken mot inntaket (`in_`) og utløpet (`out_`), pluss utløpets sluttvannverdi og to enkle marginer.

`in_frac_above_wk`, `in_run_len`, `in_run_msum`, `in_run_pos`, `in_run_value`, `in_m_z`, `in_roll3`, `in_roll7`, `in_roll13`, `in_roll25`, `in_day_mean`, `in_day_max`, `in_day_frac_above`, `out_frac_above_wk`, `out_run_len`, `out_run_msum`, `out_run_pos`, `out_run_value`, `out_m_z`, `out_roll3`, `out_roll7`, `out_roll13`, `out_roll25`, `out_day_mean`, `out_day_max`, `out_day_frac_above`, `wve_out`, `p_minus_wve_out`, `wv_in_minus_out`

**`constraints` (14 features, 1.2 % av SHAP).** Minstevannføring i 6 elver (`minf_`), underskudd mot eget tilsig i r_Vest_Vassdraget (`rvest_deficit`), minstevolum i 3 magasiner (`minv_`) og avstanden ned til det (`minv_headroom_`).

`minf_b_Kjelavatn`, `minf_b_Hyljelihyl`, `minf_b_Vinjevatn`, `minf_b_Byrtevatn`, `minf_b_Bandak`, `minf_r_Vest_Vassdraget`, `rvest_deficit`, `rvest_deficit_wk`, `minv_Totak`, `minv_headroom_Totak`, `minv_Byrtevatn`, `minv_headroom_Byrtevatn`, `minv_Staavatn`, `minv_headroom_Staavatn`

**`mix` (4 features, 0.6 % av SHAP).** Pris − en blanding av inntakets og utløpets vannverdi. Tallet er prosent utløp.

`mix20_m`, `mix40_m`, `mix60_m`, `mix80_m`

**`mix_econ` (13 features, 1.7 % av SHAP).** Økonomiblokken over 40 % inntak + 60 % utløp.

`mix60_frac_above_wk`, `mix60_run_len`, `mix60_run_msum`, `mix60_run_pos`, `mix60_run_value`, `mix60_m_z`, `mix60_roll3`, `mix60_roll7`, `mix60_roll13`, `mix60_roll25`, `mix60_day_mean`, `mix60_day_max`, `mix60_day_frac_above`

**`sys` (4 features, 1.3 % av SHAP).** Pris − felles terskler for systemet: Totak og Vinjevatn (`sys_tv`, tallet er prosent Vinjevatn), og Vatjern og Vinjevatn (`sys_hv50`).

`sys_tv50_m`, `sys_tv65_m`, `sys_tv80_m`, `sys_hv50_m`

**`sys_econ` (13 features, 4.2 % av SHAP).** Økonomiblokken over 35 % Totak + 65 % Vinjevatn.

`sys_frac_above_wk`, `sys_run_len`, `sys_run_msum`, `sys_run_pos`, `sys_run_value`, `sys_m_z`, `sys_roll3`, `sys_roll7`, `sys_roll13`, `sys_roll25`, `sys_day_mean`, `sys_day_max`, `sys_day_frac_above`

**`sys_econ_hv` (13 features, 1.4 % av SHAP).** Økonomiblokken over 50 % Vatjern + 50 % Vinjevatn.

`syshv_frac_above_wk`, `syshv_run_len`, `syshv_run_msum`, `syshv_run_pos`, `syshv_run_value`, `syshv_m_z`, `syshv_roll3`, `syshv_roll7`, `syshv_roll13`, `syshv_roll25`, `syshv_day_mean`, `syshv_day_max`, `syshv_day_frac_above`

**`vol_all` (15 features, 1.8 % av SHAP).** Startvolum som andel av maks. Hyljelihyl og Vatjern er utelatt fordi de ligger fast på 50 % i dataene.

`vol0_Kjelavatn`, `vol0_Staavatn`, `vol0_Langesae`, `vol0_Foersvatn`, `vol0_Venemo`, `vol0_Botnedalsvatn`, `vol0_Bitdalsvatn`, `vol0_Vaamarvatn`, `vol0_Langeidvatn`, `vol0_Totak`, `vol0_Songavatn`, `vol0_Vinjevatn`, `vol0_Bandak`, `vol0_Bordalsvatn`, `vol0_Byrtevatn`

**`inflow_all` (18 features, 1.4 % av SHAP).** Ukas snittilsig til alle 17 magasiner og elven.

`infwk_Kjelavatn`, `infwk_Staavatn`, `infwk_Langesae`, `infwk_Foersvatn`, `infwk_Venemo`, `infwk_Botnedalsvatn`, `infwk_Bitdalsvatn`, `infwk_Vaamarvatn`, `infwk_Langeidvatn`, `infwk_Totak`, `infwk_Songavatn`, `infwk_Vinjevatn`, `infwk_Bandak`, `infwk_Bordalsvatn`, `infwk_Byrtevatn`, `infwk_Hyljelihyl`, `infwk_Vatjern`, `infwk_r_Vest_Vassdraget`

**`price_shape` (9 features, 3.2 % av SHAP).** Formen på priskurven: rang og z-skår i døgnet, døgnsnitt mot uka, endring til forrige og neste time, glidende snitt, og rang blant timene som gjenstår.

`p_rank_day`, `p_z_day`, `p_day_mean_rel`, `p_diff_prev`, `p_diff_next`, `p_roll5_rel`, `p_roll11_rel`, `p_roll25_rel`, `p_rank_remaining`

**`lpt` (16 features, 37.3 % av SHAP).** Fra LP-en: effektiv margin (`lpt_m`), effekt som andel av p_max (`lpt_pf`), hvor mye nettet flytter terskelen (`lpt_shadow`), pluss økonomiblokken over `lpt_m`.

`lpt_m`, `lpt_pf`, `lpt_shadow`, `lpt_frac_above_wk`, `lpt_run_len`, `lpt_run_msum`, `lpt_run_pos`, `lpt_run_value`, `lpt_m_z`, `lpt_roll3`, `lpt_roll7`, `lpt_roll13`, `lpt_roll25`, `lpt_day_mean`, `lpt_day_max`, `lpt_day_frac_above`

**`milpq` (5 features, 20.8 % av SHAP).** Fra MILP-en: på/av (`milpq_u`), effekt (`_pf`), andel av verkets enheter som er på (`_plant_frac`), andel av uka enheten er på (`_u_wk`) og snitt over 5 timer (`_u_roll5`).

`milpq_u`, `milpq_pf`, `milpq_plant_frac`, `milpq_u_wk`, `milpq_u_roll5`

**Bare i E0223 (15 features).** Prediksjoner fra trinn 1, ikke fasit: enhetens eget ukenivå (`level_z`) og ukenivået til alle de 14 enhetene (`level_u0-13`).

`level_z`, `level_u0`, `level_u1`, `level_u2`, `level_u3`, `level_u4`, `level_u5`, `level_u6`, `level_u7`, `level_u8`, `level_u9`, `level_u10`, `level_u11`, `level_u12`, `level_u13`

**Bygget, men ikke i E0226** (`src/features.py`):

- Eldre utgaver av LP og MILP: `lpm`, `lpv`, `lpl`, `milp`, `milpv`, `milpl`
- Uten tidsgrense på MILP-en: `milpqn` (brukt i E0232-E0235), `milpln` (bare brukt til en sammenligning)
- Testet, men ga for liten eller ingen gevinst: `lp`, `lp_hk`, `lpmwk`, `lpmw`, `lpmx`, `lpmf`, `lpsys`, `hl`, `ucdp`, `pdp`, `prehist`, `volume_future`, `sys_hogga`, `wkdist`, `budget`, `spill`, `inflow_hr`

## Metoden

**1. Validering.** Nabocaser deler 144 av 168 timer, så tilfeldig KFold ville lekke. Vi holder derfor ut hele år (2019, 2020, 2021) og fjerner treningscaser innenfor 7 dager fra året. 2022 er holdout. Vi velger etter dev, og public er bare en sjekk. En endring ble godtatt når dev-gevinsten var minst max(0.0002, 2 × standardavviket mellom frø) og positiv i minst 2 av 3 år, og holdout ikke falt.

**2. Fysikk.** For hver case modellerer vi hele vassdraget over 168 timer: 17 magasiner, elver, tunneler, 9 kraftverk og 14 enheter. Modellen maksimerer inntekt minus start-, stopp- og vannføringskostnader og verdien av vannet som brukes, og løses med HiGHS. Den løses på to måter:

- **LP (`lpt`):** enhetene kan være delvis på. Skyggeverdiene på vannet gir enhetens effektive margin, altså terskelen når for eksempel plass i et magasin eller minstevannføring binder.
- **MILP (`milpq`):** enhetene er av eller på, og det gir en kjøreplan. Grensene er 60 sekunder per case og 0.1 % gap.

Tre ting gjør modellen mer lik SHOP:

- Elver betaler vannverdien de hopper over.
- Enheter som startes senere, får mer falltap, og tunnelen inn til Vaamarvatn teller med.
- MILP-en bruker PQ-kurver i stedet for fast virkningsgrad.

Dev for E0222-linjen viser effekten:

| Steg | Dev |
|---|---|
| Uten fysikk (E0103) | 0.98345 |
| Første LP (E0140) | 0.98741 |
| Elver betaler vannverdi (E0213) | 0.99064 |
| Falltap og MILP-plan (E0219) | 0.99265 |
| Tunnel og PQ-kurver (E0222) | 0.99332 |

LP og MILP tilpasser ingen parametre til fasit, men oppsettet er valgt ved å sammenligne med treningsfasiten. Startrekkefølgen til Tokke og Vinje er ett eksempel.

**3. Modell 1, E0222.** LightGBM (binary) på de 198 featurene, med `unit_id` som kategorisk. `learning_rate` 0.05, 900 runder, `num_leaves` 127, `min_data_in_leaf` 2000, `feature_fraction` 0.8, `bagging_fraction` 0.7, `lambda_l2` 10, frø 0, 1 og 2.

**4. Modell 2, E0223.** Mesteparten av feilen ligger i hvor mye en enhet kjører per uke, ikke i hvilke timer. Derfor er det to trinn:

- **Trinn 1:** en mindre LightGBM predikerer andelen av uka hver enhet er på, fra ukessnittet av featurene. Treningscasene deles i 5 tidsblokker, og hver blokk får prediksjoner fra en modell som ikke trente på den, så trinn 2 ikke ser for gode tall.
- **Trinn 2:** samme timemodell som E0222, med de 15 ekstra featurene.

**5. Blanding.** Likevektet snitt i logit-rom: `0.5 × logit(E0222) + 0.5 × logit(E0223)`. Vektene er ikke tilpasset. Tilpassede vekter ga bare +0.00003 på dev, langt under grensen.

**6. Endelig modell.** Begge modellene trenes på alle 2922 treningscaser og predikerer de 725 testcasene. Notatboken kjørte på 4 CPU og 32 GB uten nett, og brukte 286 minutter og 15.75 GB RAM.

## Verdt å vite

- **Notatboken gir 0.99599, ikke 0.99602.** Tidsgrensen på MILP-en gjør at resultatet avhenger av maskinen. E0235 er samme modell uten tidsgrense: dev 0.99367, holdout 0.99315, public 0.99599. Det tallet er fra pipelinen, og testen av E0235-notatboken var ikke ferdig da dette ble skrevet.
- **Label shuffle** skal gi omtrent 0.5, og ga 0.521 for E0222 og 0.476 for E0223. 2019 i E0222 ligger på 0.581. Årsaken er ikke undersøkt.
- **Public er bare 2023.** Karakteren settes på 2024 (private), så små forskjeller på public sier lite.
- **Ikke brukt:** `total_calculation_time`, lagring etter casens første dag, og fasit eller input fra andre caser.

## Hvor ting ligger

- Features: `src/features.py`
- LP og MILP: `src/shop_milp.py`
- Modeller: `src/models.py`
- Folder: `src/folds.py`
- Kjøring og blanding: `tools/run_exp.py`, `tools/blend.py`
- Notatboken: `experiments/E0226_blend_222_223/Short_notebook.ipynb`
