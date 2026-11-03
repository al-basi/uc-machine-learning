# Modellen vår: metode og features

Dette er oppskriften på modellen vår med høyest public-score (0.99602) i TDT4173 Unit Commitment (Tokke-Vinje). Den er skrevet for å kunne leses alene, også av en AI, uten tilgang til koden vår.

## 1. Oversikt

Sluttmodellen er et likevektet snitt av to LightGBM-modeller som bruker de samme 198 featurene. Tre sidemodeller lager input til dem:

| Del | Type | Hva den gjør |
|---|---|---|
| **Hovedmodell A** | LightGBM | Predikerer P(på) per (case, enhet, time) |
| **Hovedmodell B** | LightGBM i to trinn | Som A, men får også et estimat av ukenivået |
| **Sidemodell 1: LP** | Lineær optimering per case | Gir hver enhet en effektiv margin per time. 16 features |
| **Sidemodell 2: MILP** | Heltallsoptimering per case | Gir en konkret kjøreplan med på/av. 5 features |
| **Sidemodell 3: ukemodell** | LightGBM | Predikerer andelen av uka hver enhet er på. Brukes bare i B. 15 features |

Fasiten er laget av optimeringsverktøyet SHOP, så oppgaven er i praksis å etterligne en optimering. Derfor løser vi en forenklet utgave av problemet selv og lar trærne rette opp feilene. LP og MILP står for 58 % av SHAP-verdien i modell A, selv om de bare er 21 av 198 features.

| Modell | Dev (snitt 2019-2021) | Holdout 2022 | Public |
|---|---|---|---|
| A | 0.99343 | 0.99321 | ikke sendt inn |
| B | 0.99370 | 0.99308 | ikke sendt inn |
| **A + B** | **0.99367** (0.99433 / 0.99124 / 0.99544) | **0.99320** | **0.99602** |

Public lå altså 0.002-0.003 over valideringen.

## 2. Data og validering

Hver rad er én (case, enhet, time). Én case er 14 enheter × 168 timer som starter dag d. Trening er 2922 caser (6.9 millioner rader) og test er 725 caser. Vi bruker alle timene, uten å tynne ut rader.

**Input per case:** timepris, timetilsig, startvolum, vannverdi ved start (d) og slutt (d+7), krav til minstevannføring og minstevolum, og topologien i YAML-filen.

**Ikke brukt:** `total_calculation_time`, volum etter dag d, fasit fra andre caser og input fra nabocaser.

**Validering:** Nabocaser deler 144 av 168 timer, så tilfeldig KFold lekker. Vi holder ut ett helt år om gangen (2019, 2020, 2021) og trener på alle de andre årene, unntatt 2022. Treningscaser innenfor 7 dager fra valideringsåret fjernes. Også senere år brukes altså til trening. 2022 er holdout, og da trenes det på alle dev-casene.

**Akseptregel:** en endring ble godtatt når dev-gevinsten var minst max(0.0002, 2 × standardavviket mellom frø) og positiv i minst 2 av 3 år, og holdout ikke falt. Public var bare en sjekk.

## 3. Sidemodell 1 og 2: LP og MILP

For hver case modellerer vi hele vassdraget time for time, på enhetsnivå: 17 magasiner, elver, tunneler, 9 kraftverk og 14 enheter. Begge løses med HiGHS gjennom SciPy (`linprog` og `milp`).

### Variabler og krav

Per time har vi:

- **Enheter:** u (på/av), p (MW), su og sd (start og stopp)
- **Vann:** vannføring i hver elv, strøm i hver tunnel og volum V i hvert magasin
- **Slakk:** slakkvariabler med store straffekostnader

Kravene er:

- **Effekt:** `pmin × u ≤ p ≤ pmax × u`
- **Start og stopp:** `su[h] ≥ u[h] − u[h−1]` og `sd[h] ≥ u[h−1] − u[h]`. Tilstanden før første time er fri.
- **Startrekkefølge:** Tokke G1 ≥ G3 ≥ G4 ≥ G2 og Vinje G1 ≥ G2 ≥ G3
- **Vannbalanse:** `V[r,h] = V[r,h−1] + 0.0036 × (tilsig + inn − ut)`, med V i Mm3 og vannføring i m3/s
- **Myke krav:** maksvolum og minstevolum (straff 1e6 EUR per Mm3) og minstevannføring (straff 1e4 EUR per m3/s × h)

### Målfunksjon

Vi maksimerer `Σ pris × p − startkostnad × su − stoppkostnad × sd − vannkostnad − elvekostnad − straff`.

Vannet som står igjen i magasinet ved slutten av uka har ingen egen verdi. I stedet koster hver MWh enheten produserer inntakets sluttvannverdi, ganget med en tapsfaktor. Vi valgte dette fordi inntakets vannverdi alene var beste terskel for 10 av 14 enheter på 2015-2018.

### Tre ting som gjorde modellen mer lik SHOP

**1. Elver betaler vannverdien de hopper over.** Uten dette kan et kraftverk kjøre og sende vannet forbi verket under nesten gratis. For hvert magasin regner vi ut hva vannet blir belastet på hovedveien til sjøen:

```
charge(p)  = e_p × wv_end[inntak til p]         e_p = MWh per Mm3 i verk p
pot(r)     = charge(p) + pot(utløp fra p)       hvis r mater verk p
pot(r)     = pot(neste magasin på hovedveien)   ellers (0 ved sjøen)
elvekostnad = max(0, pot(kilde) − pot(der elva ender)) × 0.0036
```

**2. Falltap per startet enhet.** Konverteringen c_g (MW per m3/s) regnes ut fra startvolumet. Enhetene legges til i startrekkefølgen, hver ved sin beste virkningsgrad, og hver får den effekten den legger til:

```
head  = max(høyde(inntak) − max(outlet_line, høyde(utløp)), 1)
total = Σ 9.81e-3 × (head − main_loss × Q² − penstock_loss × Q_pen²) × eta_j × q_j
c_g   = (total med enheten − total uten) / q_g
```

Tapsfaktoren er `(beste c_g i verket) / c_g`, så en senere enhet trenger høyere pris. For Vinje legges tapet i tunnelen Totak-Vaamarvatn til hovedtapet.

**3. Konvekse PQ-kurver, bare i MILP-en.** I stedet for fast virkningsgrad følger vannføringen tre punkter fra turbin- og generatorkurvene: minstelast, beste punkt og full last. Vannverdien betales på vannføringen. Med `s1` og `s2` som effekt over minstelasten på de to stigningene:

```
p = p0 × u + s1 + s2
q = q0 × u + s1 × (q1 − q0) / (p1 − p0) + s2 × (q2 − q1) / (p2 − p1)
```

### Hva vi henter ut

**LP:** enhetene kan være delvis på (u mellom 0 og 1). Skyggeprisene på vannbalansen gir enhetens effektive margin per time:

```
v[r,h] = −dual(vannbalansen for r i time h)     EUR per Mm3
lpt_m  = pris − wv_end[inntak] × tapsfaktor − (v[inntak,h] − v[utløp,h]) × 0.0036 / c_g
```

Marginen viser terskelen når for eksempel plass i et magasin eller minstevannføring binder. Har enheten utløp til sjøen, er `v[utløp]` = 0. Alle 3647 caser ble løst.

**MILP:** u er binær, og vi bruker planen direkte. Grensene er 60 sekunder per case og 0.1 % gap. 3440 caser ble ferdige innenfor grensen, og i de 207 andre bruker vi den beste planen som var funnet.

### Hvor fasiten er brukt

LP og MILP tilpasser ingen parametre til fasit og leser den ikke når de kjører. Men oppsettet er valgt ved å sammenligne med treningsfasiten, som startrekkefølgen og hvilke varianter vi beholdt.

## 4. Hovedmodell A

LightGBM med `objective=binary` på alle 198 features, med `unit_id` som kategorisk:

```
learning_rate 0.05, num_boost_round 900, num_leaves 127, min_data_in_leaf 2000,
feature_fraction 0.8, bagging_fraction 0.7, bagging_freq 1, lambda_l2 10, max_bin 255
```

Vi trener med frø 0, 1 og 2 og tar snittet av sannsynlighetene. Høy `min_data_in_leaf` og `lambda_l2` gjør delingene mindre årsspesifikke. Optuna-parametre fra et tidligere søk ga −0.00006 da vi prøvde dem på et senere featuresett, så vi beholdt de håndsatte verdiene.

## 5. Hovedmodell B og sidemodell 3: to trinn

Mesteparten av feilen ligger i hvor mye en enhet kjører per uke, ikke i hvilke timer. Derfor får timemodellen et eget estimat av ukenivået.

**Trinn 1, ukemodellen:**

- Én rad per (case, enhet), med ukessnittet av alle de 198 featurene
- Målet er andelen av ukas timer enheten er på
- LightGBM med `objective=cross_entropy`, `learning_rate` 0.03, `num_leaves` 31, `min_data_in_leaf` 50, `feature_fraction` 0.7, `bagging_fraction` 0.8, `bagging_freq` 1, `lambda_l2` 1, 600 runder
- Treningscasene deles i 5 sammenhengende tidsblokker. Hver blokk får prediksjoner fra en modell som ikke trente på den, ellers ville trinn 2 stolt for mye på tallene.
- Nye caser får snittet av de 5 blokkmodellene
- Alt dette gjøres på nytt inne i hver fold

**Trinn 2, timemodellen:** samme LightGBM som A, med 15 ekstra kolonner:

- `level_z`: logiten fra trinn 1 for denne enheten
- `level_u0` til `level_u13`: logitene for alle de 14 enhetene i casen, i fast rekkefølge. Enhetene deler magasiner og marked, så hver enhet får se hva de andre er predikert å gjøre.

## 6. Blanding og endelig modell

`logit(p) = 0.5 × logit(p_A) + 0.5 × logit(p_B)`

Vektene er ikke tilpasset. Tilpassede vekter ga bare +0.00003 på dev, langt under grensen. Blandingen er omtrent like god som den beste av A og B på hvert mål: −0.00003 mot B på dev og −0.00001 mot A på holdout.

Til slutt trenes begge på alle 2922 caser med 3 frø, med faste parametre og antall runder. En notatbok gjør hele jobben fra rådata. Den brukte 286 minutter og 15.75 GB RAM på 4 CPU uten GPU.

## 7. Hva som ga hva

Modell A, dev som snitt per frø (derfor litt lavere enn i tabellen øverst):

| Steg | Dev | Holdout | Public |
|---|---|---|---|
| Grunnfeatures | 0.91588 | 0.93338 | 0.95059 |
| + vannverdier i alle magasiner | 0.97202 | 0.98313 | |
| + start/stopp-økonomi | 0.97668 | 0.98480 | 0.98767 |
| + krav til vannføring og volum | 0.97857 | 0.98570 | 0.98822 |
| + blandede terskler | 0.98117 | 0.98797 | 0.99061 |
| + startvolum, tilsig, prisform, lr 0.05 og 900 runder | 0.98304 | 0.98931 | 0.99135 |
| + sterkere regularisering | 0.98345 | 0.98951 | 0.99131 |
| + første LP med skyggepriser | 0.98741 | 0.98961 | |
| + elver betaler vannverdi | 0.99064 | 0.99197 | |
| + falltap per enhet og MILP-plan | 0.99265 | 0.99295 | |
| + tunneltap og PQ-kurver | 0.99332 | 0.99321 | |

Public for A + B langs de tre siste stegene var 0.99530, 0.99565 og 0.99602.

**Har du allerede en LP med skyggepriser**, er dette det som ga oss mest videre:

1. Elver betaler vannverdien de hopper over (+0.0032 på dev)
2. Falltap per startet enhet, på enhetsnivå i stedet for per kraftverk, sammen med en ekte MILP-plan som features (+0.0020)
3. Tunneltap og PQ-kurver (+0.0007)
4. Ukemodellen (+0.0003) og at hver enhet ser nivået til de andre (+0.00068, mest i 2020)

## 8. Alle features

Ord som går igjen:

- **Vannverdi:** hva vannet i et magasin er verdt (EUR/MWh). `wve` er verdien ved slutten av uka (d+7), `wvs` ved starten (d).
- **Inntak og utløp:** magasinet enheten tar vann fra, og magasinet den slipper vannet til.
- **Margin:** pris minus en terskel. Er den positiv, lønner det seg å kjøre.

| Kraftverk | Inntak | Utløp |
|---|---|---|
| Hogga | Bandak | sjøen |
| Tokke | Vinjevatn | Bandak |
| Lio | Byrtevatn | Bandak (via r_Vest_Vassdraget) |
| Byrte | Botnedalsvatn | Byrtevatn |
| Vinje | Vaamarvatn | Vinjevatn |
| Haukeli | Vatjern | Vinjevatn |
| Songa | Songavatn | Totak |
| Kjela | Foersvatn | Hyljelihyl |
| Vesle Kjela | Kjelavatn | Foersvatn |

**Økonomiblokken** er 13 features som beskriver én margin, med et prefiks foran:

- `frac_above_wk`: andel av ukas timer med positiv margin
- `run_len`, `run_msum`, `run_pos`: lengde, sum og posisjon (0-1) i den sammenhengende perioden med samme fortegn som denne timen
- `run_value`: `run_msum` × p_max / startkostnad, altså om perioden betaler for en start
- `m_z`: marginen / ukas prisstandardavvik
- `roll3`, `roll7`, `roll13`, `roll25`: sentrert glidende snitt over så mange timer
- `day_mean`, `day_max`, `day_frac_above`: døgnets snitt, maks og andel positive timer

De viktigste enkeltfeaturene etter SHAP i modell A er `lpt_pf`, `unit_id`, `milpq_u`, `milpq_u_wk` og `lpt_m`.

**`base` (18 features, 13.9 % av SHAP).** Enhet, tid, pris og inntaksmagasin. `p_minus_wve` = pris − `wve_in`, `p_div_wve` = pris / `wve_in`, `p_minus_wvs` = pris − `wvs_in`. `p_rank_wk` og `p_z_wk` er rang og z-skår av timeprisen i uka. `vol_in_frac` er startvolum / maksvolum i inntaket. `inflow_in` og `inflow_in_wk` er tilsig til inntaket, per time og som ukessnitt.

`unit_id`, `t`, `hod`, `dow`, `doy`, `price`, `wve_in`, `wvs_in`, `p_minus_wve`, `p_div_wve`, `p_minus_wvs`, `p_rank_wk`, `p_z_wk`, `p_mean_wk`, `p_std_wk`, `vol_in_frac`, `inflow_in`, `inflow_in_wk`

**`wv_all` (27 features, 7.5 % av SHAP).** For 9 magasiner, ett per gruppe med identisk vannverdiserie: pris − sluttvannverdi (`pmwv_`), sluttvannverdi (`wve_`) og startvannverdi − sluttvannverdi (`wvtrend_`).

`pmwv_Kjelavatn`, `wve_Kjelavatn`, `wvtrend_Kjelavatn`, `pmwv_Foersvatn`, `wve_Foersvatn`, `wvtrend_Foersvatn`, `pmwv_Totak`, `wve_Totak`, `wvtrend_Totak`, `pmwv_Botnedalsvatn`, `wve_Botnedalsvatn`, `wvtrend_Botnedalsvatn`, `pmwv_Songavatn`, `wve_Songavatn`, `wvtrend_Songavatn`, `pmwv_Vatjern`, `wve_Vatjern`, `wvtrend_Vatjern`, `pmwv_Vinjevatn`, `wve_Vinjevatn`, `wvtrend_Vinjevatn`, `pmwv_Bandak`, `wve_Bandak`, `wvtrend_Bandak`, `pmwv_Byrtevatn`, `wve_Byrtevatn`, `wvtrend_Byrtevatn`

**`econ` (29 features, 3.9 % av SHAP).** Økonomiblokken mot inntaket (`in_`) og utløpet (`out_`), pluss `wve_out`, `p_minus_wve_out` og `wv_in_minus_out`. Hogga går til sjøen, så utløpsverdien er 0 her.

`in_frac_above_wk`, `in_run_len`, `in_run_msum`, `in_run_pos`, `in_run_value`, `in_m_z`, `in_roll3`, `in_roll7`, `in_roll13`, `in_roll25`, `in_day_mean`, `in_day_max`, `in_day_frac_above`, `out_frac_above_wk`, `out_run_len`, `out_run_msum`, `out_run_pos`, `out_run_value`, `out_m_z`, `out_roll3`, `out_roll7`, `out_roll13`, `out_roll25`, `out_day_mean`, `out_day_max`, `out_day_frac_above`, `wve_out`, `p_minus_wve_out`, `wv_in_minus_out`

**`constraints` (14 features, 1.2 % av SHAP).** Minstevannføring i 6 elver (`minf_`). `rvest_deficit` er minstevannføring − eget tilsig i r_Vest_Vassdraget, per time og som ukessnitt. `minv_` er minstevolum / maksvolum i 3 magasiner, og `minv_headroom_` er (startvolum − minstevolum) / maksvolum.

`minf_b_Kjelavatn`, `minf_b_Hyljelihyl`, `minf_b_Vinjevatn`, `minf_b_Byrtevatn`, `minf_b_Bandak`, `minf_r_Vest_Vassdraget`, `rvest_deficit`, `rvest_deficit_wk`, `minv_Totak`, `minv_headroom_Totak`, `minv_Byrtevatn`, `minv_headroom_Byrtevatn`, `minv_Staavatn`, `minv_headroom_Staavatn`

**`mix` (4 features, 0.6 % av SHAP).** Pris − ((1 − a) × inntak + a × utløp) på sluttvannverdiene, med a = 0.2, 0.4, 0.6 og 0.8. For Hogga settes utløpet lik inntaket. Vinje følger a = 0.6: enkelt-feature AUC 0.963 for Vinje_G1, mot 0.760 på inntak og 0.880 på utløp.

`mix20_m`, `mix40_m`, `mix60_m`, `mix80_m`

**`mix_econ` (13 features, 1.7 % av SHAP).** Økonomiblokken over a = 0.6.

`mix60_frac_above_wk`, `mix60_run_len`, `mix60_run_msum`, `mix60_run_pos`, `mix60_run_value`, `mix60_m_z`, `mix60_roll3`, `mix60_roll7`, `mix60_roll13`, `mix60_roll25`, `mix60_day_mean`, `mix60_day_max`, `mix60_day_frac_above`

**`sys` (4 features, 1.3 % av SHAP).** Pris − felles terskler, like for alle enheter: (1 − a) × Totak + a × Vinjevatn med a = 0.5, 0.65 og 0.8 (`sys_tv`), og 0.5 × Vatjern + 0.5 × Vinjevatn (`sys_hv50`). Vinjevatn er lite (9.4 Mm3), så Tokke og Vinje oppfører seg som ett system. Enkelt-feature AUC for Tokke_G1 på 2015-2018 var 0.930 med a = 0.65, mot 0.872 på inntak.

`sys_tv50_m`, `sys_tv65_m`, `sys_tv80_m`, `sys_hv50_m`

**`sys_econ` (13 features, 4.2 % av SHAP).** Økonomiblokken over 0.35 × Totak + 0.65 × Vinjevatn.

`sys_frac_above_wk`, `sys_run_len`, `sys_run_msum`, `sys_run_pos`, `sys_run_value`, `sys_m_z`, `sys_roll3`, `sys_roll7`, `sys_roll13`, `sys_roll25`, `sys_day_mean`, `sys_day_max`, `sys_day_frac_above`

**`sys_econ_hv` (13 features, 1.4 % av SHAP).** Økonomiblokken over 0.5 × Vatjern + 0.5 × Vinjevatn.

`syshv_frac_above_wk`, `syshv_run_len`, `syshv_run_msum`, `syshv_run_pos`, `syshv_run_value`, `syshv_m_z`, `syshv_roll3`, `syshv_roll7`, `syshv_roll13`, `syshv_roll25`, `syshv_day_mean`, `syshv_day_max`, `syshv_day_frac_above`

**`vol_all` (15 features, 1.8 % av SHAP).** Startvolum / maksvolum. Hyljelihyl og Vatjern er utelatt fordi de ligger fast på 50 % i dataene.

`vol0_Kjelavatn`, `vol0_Staavatn`, `vol0_Langesae`, `vol0_Foersvatn`, `vol0_Venemo`, `vol0_Botnedalsvatn`, `vol0_Bitdalsvatn`, `vol0_Vaamarvatn`, `vol0_Langeidvatn`, `vol0_Totak`, `vol0_Songavatn`, `vol0_Vinjevatn`, `vol0_Bandak`, `vol0_Bordalsvatn`, `vol0_Byrtevatn`

**`inflow_all` (18 features, 1.4 % av SHAP).** Ukas snittilsig til alle 17 magasiner og r_Vest_Vassdraget.

`infwk_Kjelavatn`, `infwk_Staavatn`, `infwk_Langesae`, `infwk_Foersvatn`, `infwk_Venemo`, `infwk_Botnedalsvatn`, `infwk_Bitdalsvatn`, `infwk_Vaamarvatn`, `infwk_Langeidvatn`, `infwk_Totak`, `infwk_Songavatn`, `infwk_Vinjevatn`, `infwk_Bandak`, `infwk_Bordalsvatn`, `infwk_Byrtevatn`, `infwk_Hyljelihyl`, `infwk_Vatjern`, `infwk_r_Vest_Vassdraget`

**`price_shape` (9 features, 3.2 % av SHAP).** `p_rank_day` og `p_z_day` er rang og z-skår i døgnet. `p_day_mean_rel` er (døgnsnitt − ukesnitt) / ukas standardavvik. `p_diff_prev` og `p_diff_next` er endring fra forrige og til neste time, delt på ukas standardavvik. `p_roll5_rel`, `p_roll11_rel` og `p_roll25_rel` er (glidende snitt − timepris) / ukas standardavvik. `p_rank_remaining` er andelen av timene fra nå til slutten av uka med lavere pris.

`p_rank_day`, `p_z_day`, `p_day_mean_rel`, `p_diff_prev`, `p_diff_next`, `p_roll5_rel`, `p_roll11_rel`, `p_roll25_rel`, `p_rank_remaining`

**`lpt` (16 features, 37.3 % av SHAP).** Fra LP-en. `lpt_m` er effektiv margin, `lpt_pf` er effekt / p_max, og `lpt_shadow` er `lpt_m` − (pris − inntakets sluttvannverdi), altså hvor mye nettet flytter terskelen. Resten er økonomiblokken over `lpt_m`.

`lpt_m`, `lpt_pf`, `lpt_shadow`, `lpt_frac_above_wk`, `lpt_run_len`, `lpt_run_msum`, `lpt_run_pos`, `lpt_run_value`, `lpt_m_z`, `lpt_roll3`, `lpt_roll7`, `lpt_roll13`, `lpt_roll25`, `lpt_day_mean`, `lpt_day_max`, `lpt_day_frac_above`

**`milpq` (5 features, 20.8 % av SHAP).** Fra MILP-en. `milpq_u` er på/av, `milpq_pf` er effekt / p_max, `milpq_plant_frac` er andelen av verkets enheter som er på, `milpq_u_wk` er andelen av uka enheten er på, og `milpq_u_roll5` er et sentrert snitt over 5 timer.

`milpq_u`, `milpq_pf`, `milpq_plant_frac`, `milpq_u_wk`, `milpq_u_roll5`

## 9. Hvor den gjenstående feilen ligger

- **Ukenivået.** Med riktig ukeandel for hver (case, enhet) ville dev vært 0.99846. Det er en øvre grense, ikke et mål. Med riktig nivå bare per case og kraftverk blir det 0.99780, så mest ligger i kraftverkets totale kjøring.
- **Lavprisår.** I 2019 og 2020 ligger 88-96 % av nivåfeilen i uker der mange timer er nær terskelen. Der bommer modellen på terskelen med en median på 0.14-0.85 EUR/MWh.
- **2022.** Her ligger feilen mest i uker der enheten går deler av tiden, langt fra terskelen. Modellen har heller ikke sett prisnivået før.
- **Svakeste enheter (AUC).** På dev: Vinje_G3 0.970, Haukeli_G1 0.983, Hogga_G1 0.984. På holdout: Haukeli_G1 0.971, Lio_G1 0.981.

## 10. Det vi prøvde uten å få gevinst

Tallene er endring i dev mot modellen vi hadde da, så de ble ofte målt før de beste LP-featurene var med.

**Andre modelltyper på de samme featurene:**

| Modell | Dev | Merknad |
|---|---|---|
| XGBoost | 0.99318 | Snitt per frø |
| XGBoost i to trinn | 0.99367 | Snitt over frø, holdout 0.99274, public 0.99598 |
| CatBoost | 0.99286 | Snitt over frø |
| CatBoost i to trinn | 0.99300 | Snitt per frø |
| Nevralt nett med GRU per enhet | 0.98986 | Snitt over frø, på en litt eldre utgave av LP og MILP |

Blandinger av LightGBM med XGBoost eller CatBoost ga høyst +0.00012. Det nevrale nettet ga +0.00018 med vekt 0.1. Begge deler er under grensen.

**Features:**

- Liten LP for bare Tokke-Vinje, også med Haukeli: +0.00006 og +0.00001
- Ukessammendrag av LP-en: +0.00007 og −0.00014
- LP med vannverdier × 0.9 og × 1.1: −0.00016 og −0.00002
- LP-effekt for alle enheter i samme time, søskensnitt og rang i verket: +0.0001 og −0.0002
- LP med enhetene låst til MILP-planen: +0.00005 og −0.00003
- Skyggeverdier i 6 nøkkelmagasiner direkte: +0.00024 og +0.00016
- Falltapsskalerte terskler lagt på etter LP-en: +0.00003 og +0.00022
- Dynamisk programmering for start/stopp per enhet: +0.00038 og +0.00011, per kraftverk: +0.00005 og −0.00019
- Prisene 24 timer før casen: +0.00025 og −0.0003
- Faktisk volum inne i uka: +0.017 alene på grunnmodellen, men −0.00003 når de andre featurene var med
- Kvantiler av marginen over uka: −0.00003
- Vannbudsjett målt i timer: −0.0001 og −0.0004
- Overløpsrisiko: −0.00002 og −0.0002
- Timetilsig relativt til ukessnittet: −0.0004

**Ukemodellen:** daglig nivå (−0.00017), ukekvantiler i trinn 1 (−0.0003), logiten som startscore (+0.00006) og rang × nivå (−0.00003).

**MILP-en:** strammere gap ga ikke bedre plan. Nivåfeilen var 0.0399 med 0.1 % gap og 0.0403 med 0.01 % på 197 caser, og 0.0392 mot 0.0395 med 0.001 % på 192 caser.

## 11. Verdt å vite

- **Tidsgrensen gjør MILP-en avhengig av maskinen.** Notatboken ga public 0.99599 i stedet for 0.99602. Uten tidsgrense gir MILP-en samme plan ved hver kjøring: alle de 3440 casene som ble ferdige innen grensen, ble identiske på nytt. Da blir det 28.9 CPU-timer for alle casene, med 2900 sekunder som lengste case. Den utgaven ga dev 0.99367, holdout 0.99315 og public 0.99599.
- **LightGBM kan gjentas.** Med `deterministic=True`, `force_row_wise=True` og 4 tråder fikk vi samme prediksjoner to ganger og på to nodetyper, testet med 40 runder.
- **Label shuffle** bør gi omtrent 0.5. Med cellene permutert innenfor hvert år, ett frø og én permutasjon fikk vi 0.521 for A og 0.476 for B. 2019 for A lå på 0.581, og årsaken er ikke undersøkt.
- **Public er bare ett år.** Så vidt vi vet er public 2023 og private 2024, så små forskjeller på public sier lite. 2024 har 2.4 % timer med negativ pris, mot høyst 0.1 % i treningsårene.
