# Oversikt: toppmodeller, innlevering og tester

Sist oppdatert 2026-11-03 20:30. Dev = snitt av 2019, 2020 og 2021. Holdout = 2022. Public = 2023, private = 2024, og private er det som teller. Karakteren bruker den beste av våre to valgte innleveringer på private.

Alle scorer per eksperiment står i `MODELS_AND_SCORES.md`.

## 1. Toppscorere

| Modell | Hva det er | Dev | Holdout | Public | Notebook på 4 CPU / 32 GB |
|---|---|---|---|---|---|
| **E0246** | LightGBM + totrinns LightGBM, med resultatet for alle anlegg og prisstatistikk | 0,99389 | 0,99320 | **0,99610** | Kjører, tid ukjent |
| E0226 | LightGBM + totrinns LightGBM | 0,99367 | 0,99320 | 0,99602 | Godkjent: 286 min, notebook-resultat 0,99599. MILP har tidsgrense, så resultatet varierer litt med maskinen |
| E0235 | Som E0226, men MILP uten tidsgrense | 0,99367 | 0,99315 | 0,99599 | Kjører |
| E0234 | Totrinns XGBoost, MILP uten tidsgrense | 0,99367 | 0,99274 | 0,99598 | Første kjøring ferdig: 489 min, 17,8 GB, public 0,99598, nesten identisk med Kaggle-filen. Andre kjøring går |

## 2. De fire høyest rangerte for innlevering

Foreløpig rangering, satt på dev og holdout. Robusthetstesten i punkt 6 kan endre den.

| Rang | Modell | Hvorfor | Risiko |
|---|---|---|---|
| 1 | E0246 | Best på dev, og holdout som E0226 | Ingen ferdig notebook ennå. Shuffle-testen for E0242 ga 0,563 innen år (0,510 over alle år). Gevinsten er liten |
| 2 | E0234 | Annet bibliotek, så feilene skiller seg mest fra de andre | Svakest på holdout |
| 3 | E0235 | Samme modelltyper som E0246, men uten prisstatistikken. Skal gi samme resultat på hver kjøring | Ligner E0246, så den gir lite ekstra som nummer to |
| 4 | E0226 | Eneste med ferdig godkjent notebook, en trygg reserve | Nesten samme modell som E0235, og MILP-en har tidsgrense |

### Par

Siden bare den beste av de to teller, bør nummer to være god og feile på andre steder enn nummer én. To nesten like modeller gir nesten ingen ekstra sjanse.

| Par | Tanke | Foreløpig vurdering |
|---|---|---|
| **E0246 + E0234** | Høyest score + annet bibliotek | Foreløpig førstevalg, avhenger av punkt 6 |
| E0246 + E0235 | Høyest score + samme modell uten prisstatistikk | Beskytter mot at prisfeaturene slår feil i 2024 |
| E0235 + E0234 | Begge uten prisstatistikk | Reserve hvis E0246 ikke holder seg innenfor 12 timer |

Regelen krever at minst én av notebookene gjentar vår beste Kaggle-score. E0246 kan derfor bare være med hvis notebooken blir godkjent.

## 3. Tester som kjører nå

| Test | Hva | Basert på | Krav |
|---|---|---|---|
| E0247 | Nevralt nett på `lpt` + `milpqn` | GPU, A100 | Inn i E0246 med vekt 0,1: dev +0,0002, positiv i minst 2 av 3 år, holdout faller ikke |
| E0248 | Som E0247 + `xplant` + `extra` | GPU, A100 | Som E0247 |
| E0249 | Totrinns XGBoost + `xplant` | E0234 | Slå E0234, og kandidat til par |
| E0250 | Totrinns XGBoost + `xplant` + `extra` | E0234 | Slå E0234, og kandidat til par |
| E0251 | CatBoost + `xplant` + `extra` | GPU, P100 | Sammenlignes med E0229 |
| E0252 | `budget` + `spill` | E0242 | Felles krav, se under |
| E0253 | `wbal`: vannbalanse i timer full drift, med anlegg over og plass under | E0242 | Felles krav |
| E0254 | `pk`: andel av uka over terskel per anlegg, timer over terskel minus rang | E0242 | Felles krav |
| E0255 | `lpz`: vannverdi per time fra LP, rang av margin, glattet plan | E0242 | Felles krav |
| E0256 | `xp4`: alle anlegg fra LP med 4x startkostnad | E0242 | Felles krav |
| E0257 | `localt`: norsk tid og sommertid | E0242 | Felles krav |
| E0258 | `constr2`: minstevannføring i egen luke, underskudd i r_Vest over 24 t | E0242 | Felles krav |
| E0259 | `ustat`: aggregatdata som tall | E0242 | Felles krav |
| E0260 | `wkdist` + `prehist` + `inflow_hr` + `sys_hogga` | E0242 | Felles krav |
| E0261 | Kompisens parametre: 63 blader, min_data 900, feature_fraction 0,5 | E0242 | Felles krav |
| E0262 | feature_fraction 0,5 | E0242 | Felles krav |
| E0263 | Trening på hver 3. time, omtrent 3x raskere | E0242 | Scoren må holde. Gir plass innenfor 12 timer |
| Fremover-validering | Trener bare på tidligere år, for E0232, E0233, E0234, E0241, E0242 og E0244 | Robusthet | Se punkt 6 |
| Notebook-kjøringer | E0234, E0235 og E0246 på 4 CPU / 32 GB, to kjøringer hver | Regelkrav | Under 12 timer, og begge kjøringene må gi samme resultat |

**Felles krav:** dev-gevinst på minst max(0,0002, 2 x seed-std), positiv i minst 2 av 3 år, holdout faller ikke. Holdout kjøres etter dev. Små positive grupper testes også samlet, siden det virket for `xplant` + `extra`.

## 4. Bør testes etter dette

| Test | Hvorfor | Avhenger av |
|---|---|---|
| Samle de små positive gruppene fra punkt 3 | Det ga gevinst sist | Resultatene fra E0252–E0260 |
| De beste gruppene i totrinnsmodellen | Holdout falt for `extra` der, så hver gruppe må sjekkes | Samme |
| E0246 + beste XGBoost, tre modeller i snittet | Kan gi mer enn to modeller, men koster tid | E0249, E0250 |
| E0246 + nevralt nett | Krever GPU i notebooken | E0247, E0248 |
| Flere seeds med trening på hver 3. time | Gir kanskje mer stabil score for samme tid | E0263 |
| Hvorfor `extra` feiler i totrinnsmodellen | Mistanke: 2022 hadde snittpris 211 EUR/MWh, mot 9–75 i dev. 2024 hadde 50, så problemet treffer kanskje ikke private | Fremover-validering av E0244 |

## 5. Testet og forkastet

| Test | Resultat |
|---|---|
| `plan`: avstand til skifte i LP- og MILP-planen | +0,00001 |
| `lpt4`: LP med 4x startkostnad for egen enhet | −0,00005 |
| `rel_wk`: netto slipp per magasin (bruker fremtidig volum) | −0,00011 |
| `xplant` + `extra` i totrinnsmodellen (E0244) | Dev +0,00016, men holdout −0,00019 per seed |
| `ucdp` + `lpsys` + `hl` oppå E0242 (E0245) | +0,00007, under kravet |
| Vanlig LightGBM på eldre features, feature_fraction 0,5 (E0111) | −0,0007, testes på nytt i E0262 |
| Bagging 0,5 (E0113) | −0,0003 |

## 6. Robusthetstest

Kjøres med `tools/analysis/robustness.py`. Resultat kommer her.

1. **Fremover-validering:** trener bare på årene før valideringsåret, slik private faktisk er. Viser om en modell er avhengig av å ha sett fremtidige år.
2. **Trekk av pseudo-år:** trekker ett av årene 2019–2022 og 12 måneder med tilbakelegging, 2000 ganger. Gir spredning, hvor ofte hver modell er best, og forventet maks for hvert par. Dette svarer direkte på hvilket par som er best når bare den beste teller.
3. **Vekting mot 2024:** bruker bare inputdata (pris, tilsig, magasin, vannverdi) til å vekte valideringsukene så de ligner 2024. Samme metode mot 2023 sjekkes mot public-scorene.
4. **Uenighet på testdata:** hvor ulike prediksjonene er på 2023 og på 2024, uten fasit.

**Begrensning:** det finnes bare fire validerte år med ulike regimer, og forskjellene mellom modellene er små. Testen kan vise om et par er klart bedre eller om forskjellen er for liten til å skille dem, men den kan ikke garantere private-scoren.
