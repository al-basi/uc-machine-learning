# Oversikt: toppmodeller, innlevering og tester

Sist oppdatert 2026-11-04 00:00. Dev = snitt av 2019, 2020 og 2021. Holdout = 2022. Public = 2023, private = 2024, og private er det som teller. Karakteren bruker den beste av våre to valgte innleveringer på private.

Alle scorer per eksperiment står i `MODELS_AND_SCORES.md`. Tallene under er for snittet av seeds der ikke annet står.

## 1. Toppscorere med full trening

| Modell | Hva det er | Dev | Holdout | Public | Notebook på 4 CPU / 32 GB |
|---|---|---|---|---|---|
| **E0265** | E0242 + E0244: begge med resultatet for alle anlegg og prisstatistikk | 0,99389 | 0,99315 | **0,99612** | Kjører |
| **E0246** | E0242 + E0241: begge med resultatet for alle anlegg, E0242 også med prisstatistikk | 0,99389 | 0,99320 | 0,99610 | Kjører, to kjøringer |
| **E0250** | Totrinns XGBoost + `xplant` + `extra` | 0,99380 | 0,99291 | 0,99608 | Ikke laget. Notebook for E0234 er nesten lik og gikk på 8,1 t |
| E0264 | E0242 + E0233 | 0,99384 | 0,99325 | 0,99607 | Ikke laget |
| E0226 | LightGBM + totrinns LightGBM | 0,99367 | 0,99320 | 0,99602 | Godkjent: 286 min, notebook-resultat 0,99599. MILP har tidsgrense |
| E0235 | Som E0226, men MILP uten tidsgrense | 0,99367 | 0,99315 | 0,99599 | Første kjøring: 520 min, 15,7 GB, public 0,99599. Andre kjøring går |
| E0234 | Totrinns XGBoost, MILP uten tidsgrense | 0,99367 | 0,99274 | 0,99598 | Første kjøring: 489 min, 17,8 GB, public 0,99598. Andre kjøring går |

## 2. Nye medlemmer: de små gruppene samlet

`lpz` + `constr2` + `pk` lagt til hver av modellene. Gevinst per seed mot modellen uten gruppene. Krav: +0,0002, positiv i minst 2 av 3 år, holdout faller ikke. Full trening og shuffle-test kjører.

| Modell | Dev per seed | Gevinst | 2019 / 2020 / 2021 | Holdout per seed | Dev snitt | Holdout snitt | Vurdering |
|---|---|---|---|---|---|---|---|
| **E0266** LightGBM | 0,99392 | **+0,00027** | +0,00007 / +0,00060 / +0,00014 | 0,99321 (+0,00001) | 0,99403 | 0,99330 | **Består** |
| E0267 totrinns uten `extra` | 0,99391 | +0,00019 | +0,00008 / +0,00035 / +0,00014 | 0,99295 (+0,00009) | 0,99402 | 0,99305 | Rett under, positiv alle år |
| E0268 totrinns med `extra` | 0,99391 | +0,00013 | +0,00007 / +0,00028 / +0,00003 | 0,99297 (+0,00016) | 0,99401 | 0,99308 | Under, men retter opp mye av fallet på holdout |
| E0270 XGBoost | 0,99383 | +0,00015 | +0,00008 / +0,00036 / −0,00000 | 0,99290 (+0,00008) | 0,99395 | 0,99299 | Under, men holdout opp |

Mye av gevinsten kommer fortsatt fra 2020, men nå er alle tre årene positive for de tre LightGBM-modellene.

## 3. De fire høyest rangerte for innlevering

Rangert på dev, holdout og robusthetstesten, ikke på public. Foreløpig, siden blandingene av de nye medlemmene ikke er ferdig testet. De kan gå forbi alle disse.

| Rang | Modell | Hvorfor | Risiko |
|---|---|---|---|
| 1–2 | **E0265** | Lik dev som E0246. Høyest i fremover-validering av de to (0,99361 mot 0,99359) og vektet mot 2024 | E0244 falt alene på holdout 2022. Notebooken går |
| 1–2 | **E0246** | Lik dev, holdout 0,00005 høyere enn E0265 | Shuffle-testen for E0242 ga 0,563 innen år (0,510 over alle år). Notebooken går |
| 3 | **E0250** | Annet bibliotek. Holder seg nesten helt i fremover-validering, og vinner 2020 der | Svakere holdout (0,99291). Ingen notebook ennå |
| 4 | E0264 | Best holdout (0,99325) | Lavere dev. Ingen notebook |

Reserver: E0235 er uten de nye featurene og har snart godkjent notebook. E0226 har allerede godkjent notebook.

### Par

**Anbefaling nå: E0246 eller E0265, sammen med XGBoost (E0250, eller E0270 hvis den består).** Dette erstatter forrige anbefaling om E0235 som nummer to.

| Par | Forventet maks, fremover | Nummer to vinner i | Vurdering |
|---|---|---|---|
| E0246 + E0250 | 0,99355 | 34 % av trekkene | Klart mest reell forsikring |
| E0265 + E0250 | 0,99355 | 31 % | Omtrent likt |
| E0265 + E0235 | 0,99349 | 14 % | Forsikrer mot svikt i de nye featurene, men gir mindre |
| E0246 + E0235 | 0,99347 | 9 % | Samme |

**Hvorfor byttet:** med vanlige folder så alle parene like ut, men når modellen bare ser fortiden, faller LightGBM-blandingene omtrent 0,00013, mens XGBoost nesten ikke faller. Forskjellen kommer særlig fra 2020. XGBoost-modellen E0250 bruker også `xplant` og `extra`, så den forsikrer ikke mot svikt i disse. Den forsikringen har bare E0235 og E0234.

Regelen krever at minst én av notebookene gjentar vår beste Kaggle-score.

## 4. Robusthetstest 2

Kjøres med `tools/analysis/robustness.py`. Snitt per år med vanlige folder og fremover-folder (trener bare på tidligere år). 2021 og 2022 er like i begge, så bare 2019 og 2020 gir ny informasjon.

| Modell | Vanlig 2019 / 2020 / 2021 | Fremover 2019 / 2020 | Holdout | Snitt 4 år, vanlig | Snitt 4 år, fremover | Vektet 2024 |
|---|---|---|---|---|---|---|
| E0246 | 0,99453 / 0,99151 / 0,99562 | 0,99440 / 0,99116 | 0,99320 | 0,99372 | 0,99359 | 0,99418 |
| E0265 | 0,99455 / 0,99150 / 0,99563 | 0,99443 / 0,99123 | 0,99315 | 0,99371 | 0,99361 | 0,99420 |
| E0264 | 0,99445 / 0,99147 / 0,99560 | 0,99441 / 0,99115 | 0,99325 | 0,99369 | 0,99360 | 0,99411 |
| E0235 | 0,99429 / 0,99127 / 0,99546 | 0,99438 / 0,99081 | 0,99315 | 0,99354 | 0,99345 | 0,99397 |
| E0234 | 0,99424 / 0,99134 / 0,99543 | 0,99416 / 0,99122 | 0,99274 | 0,99344 | 0,99339 | 0,99397 |
| E0250 | 0,99440 / 0,99144 / 0,99557 | 0,99428 / 0,99149 | 0,99291 | 0,99358 | 0,99356 | 0,99414 |
| E0242 + E0250 | 0,99450 / 0,99156 / 0,99567 | 0,99439 / 0,99144 | 0,99321 | 0,99373 | **0,99368** | 0,99422 |
| E0242 + E0241 + E0250 | 0,99453 / 0,99161 / 0,99567 | 0,99441 / 0,99142 | 0,99318 | 0,99375 | 0,99367 | 0,99423 |
| E0242 + E0244 + E0250 | 0,99454 / 0,99160 / 0,99567 | 0,99443 / 0,99145 | 0,99314 | 0,99374 | 0,99367 | 0,99424 |
| E0246 + 0,1 x nevralt nett E0247 | 0,99462 / 0,99169 / 0,99581 | Kjører | **0,99333** | **0,99386** | Kjører | **0,99437** |
| E0246 + 0,1 x nevralt nett E0248 | 0,99457 / 0,99162 / 0,99580 | Ikke kjørt | 0,99325 | 0,99381 | Ikke kjørt | 0,99434 |
| E0246 + 0,1 x CatBoost E0251 | 0,99451 / 0,99160 / 0,99560 | Ikke kjørt | 0,99323 | 0,99374 | Ikke kjørt | 0,99419 |

**Nevralt nett:** kravet var satt før kjøringen: dev +0,0002 med fast vekt 0,1. Resultatet er +0,00015 (+0,00009 / +0,00018 / +0,00019) med holdout +0,00013, så det **består ikke** kravet, selv om alle fire år er positive. Det testes på nytt oppå de nye medlemmene.

**Blanding med XGBoost:** gir lite med vanlige folder (+0,00002 til +0,00005 på dev), men +0,00008 til +0,00009 i fremover-snittet.

**CatBoost:** gir +0,00001 på dev og droppes.

### Uenighet på testdata (Spearman, 2023 / 2024)

E0246 mot E0235: 0,9987 / 0,9987. E0246 mot E0250: 0,9934 / 0,9953. E0246 mot E0234: 0,9930 / 0,9936.

### Vekting mot 2023 som sjekk av metoden

Modellene med full trening ble rangert nesten som på public: E0265 > E0246 > E0264 > E0250 og E0235 > E0226 > E0234. Metoden har E0250 under E0264 og E0226 under E0235, så den treffer ikke alt. Nivået ligger omtrent 0,0004–0,0005 for lavt.

**Begrensning:** det finnes bare fire validerte år, og alle årene var med i utviklingen av modellene. Testen kan vise om en modell er klart svakere, men den kan ikke garantere private-scoren.

## 5. Tester som kjører nå

| Test | Hvorfor |
|---|---|
| Full trening av E0266, E0267, E0268, E0270 og nevralt nett E0247 | Trengs for public-sjekk og for blandingene |
| Fremover-validering av E0266, E0267, E0268, E0270 og E0247 | Samme sjekk som over |
| Shuffle-test av E0266, E0268 og E0270 | De nye gruppene må sjekkes for lekkasje før de tas i bruk |
| Robusthetstest 3 | Blandinger av de nye medlemmene, med og uten XGBoost og nevralt nett. Avgjør hvilken modell vi lager notebook for |
| Notebook: E0246 (a, b), E0265 (a), E0234 (b), E0235 (b) | Under 12 timer, og samme resultat |

## 6. Resultater fra kompisens fil

Sammenlignet med E0242 (dev 0,99365), snitt per seed.

| Test | Hva | Gevinst dev | Holdout per seed | Vurdering |
|---|---|---|---|---|
| E0255 | `lpz`: vannverdi per time fra LP, rang av margin, glattet plan | +0,00017 | −0,00001 | Med i kombinasjonen |
| E0258 | `constr2`: minstevannføring i egen luke, r_Vest over 24 t | +0,00010 | −0,00009 | Med i kombinasjonen |
| E0254 | `pk`: andel av uka over terskel per anlegg | +0,00007 | −0,00005 | Med i kombinasjonen |
| E0252 | `budget` + `spill` | +0,00002 | | Forkastet |
| E0253 | `wbal`: vannbalanse i timer full drift | +0,00001 | | Forkastet |
| E0256 | `xp4`: alle anlegg fra LP med 4x startkostnad | 0,00000 | | Forkastet |
| E0262 | feature_fraction 0,5 | 0,00000 | | Forkastet |
| E0263 | Trening på hver 3. time | −0,00001 | −0,00001 | **Nyttig ved tidsmangel:** 6,3 mot 9,6 min per år |
| E0269 | Totrinns (E0241) på hver 3. time | −0,00003 | +0,00014 | Samme, 6,1 min per år |
| E0271 | Hver 3. time med 6 seeds | Snitt +0,00002 mot E0242 | | Ikke verdt tiden |
| E0257 | `localt`: norsk tid og sommertid | −0,00002 | | Forkastet |
| E0259 | `ustat`: aggregatdata som tall | −0,00005 | | Forkastet |
| E0260 | `wkdist` + `prehist` + `inflow_hr` + `sys_hogga` | −0,00006 | | Forkastet |
| E0261 | Kompisens parametre | −0,00007 | | Forkastet |

## 7. Testet og forkastet tidligere

| Test | Resultat |
|---|---|
| `plan`: avstand til skifte i LP- og MILP-planen | +0,00001 |
| `lpt4`: LP med 4x startkostnad for egen enhet | −0,00005 |
| `rel_wk`: netto slipp per magasin (bruker fremtidig volum) | −0,00011 |
| `ucdp` + `lpsys` + `hl` oppå E0242 (E0245) | +0,00007, under kravet |
| E0248 nevralt nett + `xplant` + `extra` | −0,00040 mot E0247 |
| Bagging 0,5 (E0113) | −0,0003 |
