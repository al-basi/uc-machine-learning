# Oversikt: toppmodeller, innlevering og tester

Sist oppdatert 2026-11-03 20:40. Dev = snitt av 2019, 2020 og 2021. Holdout = 2022. Public = 2023, private = 2024, og private er det som teller. Karakteren bruker den beste av våre to valgte innleveringer på private.

Alle scorer per eksperiment står i `MODELS_AND_SCORES.md`.

## 1. Toppscorere

| Modell | Hva det er | Dev | Holdout | Public | Notebook på 4 CPU / 32 GB |
|---|---|---|---|---|---|
| **E0246** | E0242 + E0241: begge med resultatet for alle anlegg, E0242 også med prisstatistikk | 0,99389 | 0,99320 | **0,99610** | Kjører, tid ukjent |
| E0265 | E0242 + E0244: begge med resultatet for alle anlegg og prisstatistikk | 0,99389 | 0,99315 | Full trening kjører | Ikke laget |
| E0264 | E0242 + E0233: bare den vanlige modellen med de nye featurene | 0,99384 | 0,99325 | Blanding kjører | Ikke laget |
| E0226 | LightGBM + totrinns LightGBM | 0,99367 | 0,99320 | 0,99602 | Godkjent: 286 min, notebook-resultat 0,99599. MILP har tidsgrense, så resultatet varierer litt med maskinen |
| E0235 | Som E0226, men MILP uten tidsgrense | 0,99367 | 0,99315 | 0,99599 | Kjører |
| E0234 | Totrinns XGBoost, MILP uten tidsgrense | 0,99367 | 0,99274 | 0,99598 | Første kjøring ferdig: 489 min, 17,8 GB, public 0,99598, nesten identisk med Kaggle-filen. Andre kjøring går |

## 2. De fire høyest rangerte for innlevering

Rangert på dev, holdout og robusthetstesten, ikke på public. Fremover-valideringen mangler, så rangeringen er foreløpig. Forskjellene mellom de tre øverste er for små til å skille dem sikkert.

| Rang | Modell | Hvorfor | Risiko |
|---|---|---|---|
| 1 | **E0246** | Best samlet på dev og holdout. Høyest snitt i pseudo-år | Notebooken må bli godkjent og holde seg under 12 timer. Shuffle-testen for E0242 ga 0,563 innen år (0,510 over alle år) |
| 2 | E0265 | Oftest best i pseudo-år (45 %), og høyest når ukene vektes mot 2024 (0,99420) | Totrinnsmodellen E0244 falt alene på holdout 2022. Ingen notebook ennå |
| 3 | E0264 | Best holdout (0,99325) | Litt lavere dev og litt lavere enn E0246 vektet mot 2024. Ingen notebook ennå |
| 4 | **E0235** | Uten de nye featurene, så den er uavhengig av om de slår feil i 2024. Gir samme resultat hver kjøring | Lavere enn de tre over i alle målinger. Taper mot E0246 i 96 % av trekkene |

Reserver: E0226 har allerede godkjent notebook. E0234 er eneste modell fra et annet bibliotek, men taper mot E0246 i 98,5 % av trekkene.

### Par

**Hovedanbefaling nå: E0246 + E0235.** E0246 er den sterkeste modellen, og E0235 er forsikringen hvis de nye featurene svikter i 2024. Parene kan vurderes på nytt når fremover-valideringen er klar.

| Par | Forventet maks i pseudo-år | Vurdering |
|---|---|---|
| E0246 alene | 0,99359 | Referanse |
| E0246 + E0242 | 0,99361 | Høyest, men nesten samme modell, så det er lite reell forsikring |
| E0246 + E0265 | 0,99361 | Høyest med E0242, men også nesten samme modell |
| E0246 + E0226 | 0,99360 | Ferdig godkjent reserve |
| **E0246 + E0235** | 0,99359 | Null målt gevinst, men beskytter mot svikt i `xplant` og `extra` |
| E0246 + E0234 | 0,99359 | Null målt gevinst. Annet bibliotek, men svakere enn E0235 i 68 % av trekkene |

**Viktigste funn:** forskjellen mellom parene er bare 0,00002, mens spredningen mellom år er rundt 0,0022. Hvilket år det er betyr altså mye mer enn hvilket par vi velger. Målingene kan derfor ikke skille parene, og valg av nummer to handler om forsikring mot noe historikken ikke viser.

Dette endrer min forrige vurdering: E0246 + E0234 var førstevalg fordi XGBoost er mest ulik, men E0234 slår nesten aldri E0246, og E0235 gir samme forsikring med høyere score.

Regelen krever at minst én av notebookene gjentar vår beste Kaggle-score, så E0246 kan bare være med hvis notebooken blir godkjent. Hvis den ikke rekker 12 timer, er E0235 + E0226 eller E0235 + E0234 reservene.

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
| E0264, E0265 | Full trening og blanding, så public kan brukes som sjekk | E0242 | Bare sjekk, public velger ikke |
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
| Notebook for E0265 eller E0264 | Trengs hvis de går forbi E0246 | Fremover-validering |
| Hvorfor `extra` feiler i totrinnsmodellen | Mistanke: 2022 hadde snittpris 211 EUR/MWh, mot 9–75 i dev. 2024 hadde 50, så problemet treffer kanskje ikke private | Fremover-validering av E0244 |

## 5. Testet og forkastet

| Test | Resultat |
|---|---|
| `plan`: avstand til skifte i LP- og MILP-planen | +0,00001 |
| `lpt4`: LP med 4x startkostnad for egen enhet | −0,00005 |
| `rel_wk`: netto slipp per magasin (bruker fremtidig volum) | −0,00011 |
| `xplant` + `extra` i totrinnsmodellen alene (E0244) | Dev +0,00016, men holdout −0,00019 per seed. Vurderes videre i blandingen E0265 |
| `ucdp` + `lpsys` + `hl` oppå E0242 (E0245) | +0,00007, under kravet |
| Vanlig LightGBM på eldre features, feature_fraction 0,5 (E0111) | −0,0007, testes på nytt i E0262 |
| Bagging 0,5 (E0113) | −0,0003 |

## 6. Robusthetstest

Kjøres med `tools/analysis/robustness.py`. Del 2–4 er ferdige med vanlige folder. Del 1 mangler fremover-resultatene.

**1. Fremover-validering** (kjører): trener bare på årene før valideringsåret, slik private faktisk er. Viser om en modell er avhengig av å ha sett fremtidige år.

**2. Pseudo-år:** trekker ett av årene 2019–2022 og 12 måneder med tilbakelegging, 2000 ganger.

| Modell | Snitt | Spredning | 5 % dårligste | Oftest best |
|---|---|---|---|---|
| E0246 | 0,99359 | 0,00221 | 0,98954 | 15 % |
| E0265 (E0242 + E0244) | 0,99358 | 0,00224 | 0,98953 | 45 % |
| E0264 (E0242 + E0233) | 0,99357 | 0,00221 | 0,98951 | 5 % |
| E0242 alene | 0,99351 | 0,00227 | 0,98929 | 21 % |
| E0241 alene | 0,99350 | 0,00221 | 0,98943 | 11 % |
| E0226 | 0,99342 | 0,00224 | 0,98930 | 3 % |
| E0235 | 0,99341 | 0,00225 | 0,98921 | 0 % |
| E0234 | 0,99331 | 0,00226 | 0,98922 | 0,5 % |

**3. Vekting mot testårene:** bruker bare inputdata (pris, tilsig, magasin, vannverdi) til å vekte valideringsukene.

| Modell | Vektet mot 2023 | Faktisk public (2023) | Vektet mot 2024 |
|---|---|---|---|
| E0265 | 0,99570 | Kommer | 0,99420 |
| E0246 | 0,99567 | 0,99610 | 0,99418 |
| E0264 | 0,99566 | Kommer | 0,99411 |
| E0226 | 0,99555 | 0,99602 | 0,99400 |
| E0235 | 0,99557 | 0,99599 | 0,99397 |
| E0234 | 0,99544 | 0,99598 | 0,99397 |

2024-vektingen legger mest på 2019 (44 %), deretter 2020 (26 %) og 2021 (23 %), og bare 7 % på 2022. Mot 2023 traff metoden topp og bunn blant de fire med public-score, men E0226 og E0235 byttet plass, og nivået ligger omtrent 0,0004–0,0005 for lavt. Fire punkter er for lite til å stole mye på dette.

**4. Uenighet på testdata** (Spearman, 2023 / 2024): E0246 mot E0235 0,9987 / 0,9987. E0246 mot E0234 0,9930 / 0,9936. E0234 er altså klart mest ulik, men scorer lavest.

**Begrensning:** det finnes bare fire validerte år, og alle årene var med i utviklingen av modellene. Testen kan vise om en modell er klart svakere, men den kan ikke garantere private-scoren.
