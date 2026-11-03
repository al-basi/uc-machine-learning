# Oversikt: toppmodeller, innlevering og tester

Sist oppdatert 2026-11-03 22:35. Dev = snitt av 2019, 2020 og 2021. Holdout = 2022. Public = 2023, private = 2024, og private er det som teller. Karakteren bruker den beste av våre to valgte innleveringer på private.

Alle scorer per eksperiment står i `MODELS_AND_SCORES.md`.

## 1. Toppscorere

| Modell | Hva det er | Dev | Holdout | Public | Notebook på 4 CPU / 32 GB |
|---|---|---|---|---|---|
| **E0265** | E0242 + E0244: begge med resultatet for alle anlegg og prisstatistikk | 0,99389 | 0,99315 | **0,99612** | Startet 22:20 |
| **E0246** | E0242 + E0241: begge med resultatet for alle anlegg, E0242 også med prisstatistikk | 0,99389 | 0,99320 | 0,99610 | Kjører, startet 19:53 |
| E0264 | E0242 + E0233: bare den vanlige modellen med de nye featurene | 0,99384 | 0,99325 | 0,99607 | Ikke laget |
| E0226 | LightGBM + totrinns LightGBM | 0,99367 | 0,99320 | 0,99602 | Godkjent: 286 min, notebook-resultat 0,99599. MILP har tidsgrense |
| E0235 | Som E0226, men MILP uten tidsgrense | 0,99367 | 0,99315 | 0,99599 | Første kjøring: 520 min, 15,7 GB, public 0,99599. Andre kjøring går |
| E0234 | Totrinns XGBoost, MILP uten tidsgrense | 0,99367 | 0,99274 | 0,99598 | Første kjøring: 489 min, 17,8 GB, public 0,99598. Andre kjøring går |

## 2. De fire høyest rangerte for innlevering

Rangert på dev, holdout og robusthetstesten, ikke på public. E0246 og E0265 kan ikke skilles sikkert.

| Rang | Modell | Hvorfor | Risiko |
|---|---|---|---|
| 1–2 | **E0246** | Lik dev som E0265, og holdout 0,00005 høyere. Høyest snitt i pseudo-år | Notebooken er ikke ferdig. Shuffle-testen for E0242 ga 0,563 innen år (0,510 over alle år) |
| 1–2 | **E0265** | Lik dev som E0246. Totrinnsmodellen slår E0241 i alle tre år i fremover-validering. Høyest vektet mot 2024 | Totrinnsmodellen E0244 falt alene på holdout 2022. Notebooken er nettopp startet |
| 3 | E0264 | Best holdout (0,99325) | Lavere dev og lavere vektet mot 2024. Ingen notebook |
| 4 | **E0235** | Uten de nye featurene, så den er forsikring hvis de svikter i 2024. Første notebook-kjøring ga samme public som Kaggle-filen | Lavere enn de tre over i alle målinger. Taper mot E0246 i 96 % av trekkene |

Reserver: E0226 har allerede godkjent notebook. E0234 er fra et annet bibliotek, men taper mot E0246 i 98,5 % av trekkene.

### Par

**Hovedanbefaling nå: E0246 eller E0265, sammen med E0235.** Nummer én avgjøres av fremover-testen for blandingene og av hvilken notebook som blir godkjent.

| Par | Forventet maks i pseudo-år | Vurdering |
|---|---|---|
| E0246 alene | 0,99359 | Referanse |
| E0246 + E0265 | 0,99361 | Høyest, men nesten samme modell, så det er lite reell forsikring |
| E0246 + E0226 | 0,99360 | Ferdig godkjent reserve |
| **E0246 + E0235** | 0,99359 | Null målt gevinst, men beskytter mot svikt i `xplant` og `extra` |
| E0246 + E0234 | 0,99359 | Null målt gevinst. Annet bibliotek, men svakere enn E0235 i 68 % av trekkene |

**Viktigste funn:** forskjellen mellom parene er bare 0,00002, mens spredningen mellom år er rundt 0,0022. Hvilket år det er betyr mye mer enn hvilket par vi velger. Valg av nummer to handler derfor om forsikring mot noe historikken ikke viser.

Regelen krever at minst én av notebookene gjentar vår beste Kaggle-score. Hvis verken E0246 eller E0265 rekker 12 timer, er E0235 + E0226 eller E0235 + E0234 reservene.

## 3. Resultater fra kompisens fil

Alle er sammenlignet med E0242 (dev 0,99365), snitt per seed. Kravet er dev +0,0002, positiv i minst 2 av 3 år og at holdout ikke faller.

| Test | Hva | Gevinst dev | 2019 / 2020 / 2021 | Vurdering |
|---|---|---|---|---|
| E0255 | `lpz`: vannverdi per time fra LP, rang av margin, glattet plan | +0,00017 | −0,00002 / +0,00049 / +0,00004 | Under kravet, med i kombinasjonen |
| E0258 | `constr2`: minstevannføring i egen luke, r_Vest over 24 t | +0,00010 | −0,00001 / +0,00023 / +0,00008 | Under kravet, med i kombinasjonen |
| E0254 | `pk`: andel av uka over terskel per anlegg | +0,00007 | −0,00003 / +0,00020 / +0,00005 | Under kravet, med i kombinasjonen |
| E0252 | `budget` + `spill` | +0,00002 | −0,00004 / −0,00000 / +0,00009 | Forkastet |
| E0253 | `wbal`: vannbalanse i timer full drift | +0,00001 | −0,00007 / +0,00004 / +0,00007 | Forkastet |
| E0256 | `xp4`: alle anlegg fra LP med 4x startkostnad | 0,00000 | −0,00005 / +0,00004 / +0,00002 | Forkastet |
| E0262 | feature_fraction 0,5 | 0,00000 | −0,00008 / +0,00001 / +0,00007 | Forkastet |
| E0263 | Trening på hver 3. time | −0,00001 | −0,00006 / +0,00003 / −0,00001 | **Nyttig:** 6,3 mot 9,6 min per år, samme score |
| E0257 | `localt`: norsk tid og sommertid | −0,00002 | −0,00003 / −0,00004 / +0,00002 | Forkastet |
| E0260 | `wkdist` + `prehist` + `inflow_hr` + `sys_hogga` | −0,00006 | −0,00012 / −0,00007 / +0,00001 | Forkastet |
| E0261 | Kompisens parametre | −0,00007 | −0,00014 / −0,00003 / −0,00003 | Forkastet |

**Mønster:** de tre positive gruppene tjener nesten alt på 2020, og alle er svakt negative i 2019.

## 4. Andre modelltyper på de nye featurene

| Test | Dev | Sammenlignet med | Holdout | Vurdering |
|---|---|---|---|---|
| E0250 XGBoost + `xplant` + `extra` | 0,99369 | E0234 +0,00013 (+0,00015 / +0,00008 / +0,00015) | 0,99282 mot 0,99265 per seed | Under kravet, men positiv alle år og bedre holdout. Bør erstatte E0234 som XGBoost-valg |
| E0249 XGBoost + `xplant` | 0,99356 | E0234 0,00000 | 0,99278 mot 0,99265 | Holdout opp, dev flat |
| E0251 CatBoost + `xplant` + `extra` | 0,99305 | E0229 +0,00038, men MILP-en er også byttet | Ikke lest ennå | Fortsatt 0,0006 under LightGBM |
| E0247 nevralt nett på `lpt` + `milpqn` | 0,98958 | E0225 +0,00078 | Blandingstest kjører | Kravet avgjøres i blanding med E0246 |
| E0248 nevralt nett + `xplant` + `extra` | 0,98918 | E0247 −0,00040 | 0,98734 mot 0,98784 | Forkastet |

## 5. Tester som kjører nå

| Test | Hva | Hvorfor |
|---|---|---|
| E0266 | E0242 + `lpz` + `constr2` + `pk` | Små positive grupper samlet |
| E0267 | E0241 + `lpz` + `constr2` + `pk` | Samme i totrinnsmodellen |
| E0268 | E0244 + `lpz` + `constr2` + `pk` | Samme i totrinnsmodellen med prisstatistikk |
| E0270 | E0250 + `lpz` + `constr2` + `pk` | Samme i XGBoost |
| E0269 | E0241 på hver 3. time | Mindre tid i notebooken |
| E0271 | E0263 med 6 seeds | Flere seeds for omtrent samme tid |
| E0259 | `ustat` på nytt | Første forsøk feilet på et navn som fantes fra før |
| Holdout | E0254, E0255, E0258, E0263 | Sjekk på 2022 |
| Full trening | E0250 | Public-sjekk og mulig XGBoost-valg |
| Robusthetstest 2 | Blandinger med fremover-validering, nevralt nett og XGBoost | Svarer på E0246 mot E0265 og kravet for E0247 |
| Notebook | E0246 (to kjøringer), E0265, og andre kjøring av E0234 og E0235 | Under 12 timer, og samme resultat |

## 6. Bør testes etter dette

| Test | Hvorfor | Avhenger av |
|---|---|---|
| Notebook for vinneren av kombinasjonene | Trengs hvis de går forbi E0246 og E0265 | E0266–E0268 |
| E0246 + XGBoost i snitt | Tre modeller, trolig plass innenfor 12 timer | Robusthetstest 2 |
| Hvorfor `extra` faller på 2022 i totrinnsmodellen | Mistanke: 2022 hadde snittpris 211 EUR/MWh, mot 9–75 i dev. 2024 hadde 50 | Ikke testet |

## 7. Testet og forkastet tidligere

| Test | Resultat |
|---|---|
| `plan`: avstand til skifte i LP- og MILP-planen | +0,00001 |
| `lpt4`: LP med 4x startkostnad for egen enhet | −0,00005 |
| `rel_wk`: netto slipp per magasin (bruker fremtidig volum) | −0,00011 |
| `ucdp` + `lpsys` + `hl` oppå E0242 (E0245) | +0,00007, under kravet |
| Bagging 0,5 (E0113) | −0,0003 |

## 8. Robusthetstest

Kjøres med `tools/analysis/robustness.py`.

**1. Fremover-validering:** trener bare på årene før valideringsåret, slik private faktisk er. Snitt per seed. 2021 er lik vanlig fold, fordi 2022 uansett er holdt ute, så bare 2019 og 2020 gir ny informasjon.

| Modell | 2019 | 2020 | 2021 |
|---|---|---|---|
| E0232 (vanlig, uten nye) | 0,99421 | 0,98997 | 0,99520 |
| E0242 (vanlig, med nye) | 0,99428 | 0,99072 | 0,99546 |
| E0233 (totrinns, uten nye) | 0,99430 | 0,99091 | 0,99538 |
| E0241 (totrinns, `xplant`) | 0,99427 | 0,99095 | 0,99541 |
| E0244 (totrinns, `xplant` + `extra`) | 0,99434 | 0,99113 | 0,99548 |
| E0234 (XGBoost) | 0,99408 | 0,99106 | 0,99532 |

De nye featurene holder seg når modellen bare ser fortiden: E0242 slår E0232 med +0,00036 i snitt, omtrent som +0,00034 med vanlige folder. E0244 slår E0241 i alle tre år, mens E0241 slår E0244 på holdout 2022 med 0,00011. Blandingene kommer i robusthetstest 2.

**2. Pseudo-år:** trekker ett av årene 2019–2022 og 12 måneder med tilbakelegging, 2000 ganger, med vanlige folder.

| Modell | Snitt | Spredning | 5 % dårligste | Oftest best |
|---|---|---|---|---|
| E0246 | 0,99359 | 0,00221 | 0,98954 | 15 % |
| E0265 | 0,99358 | 0,00224 | 0,98953 | 45 % |
| E0264 | 0,99357 | 0,00221 | 0,98951 | 5 % |
| E0242 alene | 0,99351 | 0,00227 | 0,98929 | 21 % |
| E0241 alene | 0,99350 | 0,00221 | 0,98943 | 11 % |
| E0226 | 0,99342 | 0,00224 | 0,98930 | 3 % |
| E0235 | 0,99341 | 0,00225 | 0,98921 | 0 % |
| E0234 | 0,99331 | 0,00226 | 0,98922 | 0,5 % |

**3. Vekting mot testårene:** bruker bare inputdata (pris, tilsig, magasin, vannverdi) til å vekte valideringsukene.

| Modell | Vektet mot 2023 | Faktisk public (2023) | Vektet mot 2024 |
|---|---|---|---|
| E0265 | 0,99570 | 0,99612 | 0,99420 |
| E0246 | 0,99567 | 0,99610 | 0,99418 |
| E0264 | 0,99566 | 0,99607 | 0,99411 |
| E0226 | 0,99555 | 0,99602 | 0,99400 |
| E0235 | 0,99557 | 0,99599 | 0,99397 |
| E0234 | 0,99544 | 0,99598 | 0,99397 |

2024-vektingen legger mest på 2019 (44 %), deretter 2020 (26 %) og 2021 (23 %), og bare 7 % på 2022. Mot 2023 traff metoden samme rekkefølge som public blant de seks, bortsett fra at E0226 og E0235 byttet plass. Nivået ligger omtrent 0,0004–0,0005 for lavt. Seks modeller er for lite til å stole mye på dette, men det peker riktig vei.

**4. Uenighet på testdata** (Spearman, 2023 / 2024): E0246 mot E0235 0,9987 / 0,9987. E0246 mot E0234 0,9930 / 0,9936. E0234 er klart mest ulik, men scorer lavest.

**Begrensning:** det finnes bare fire validerte år, og alle årene var med i utviklingen av modellene. Testen kan vise om en modell er klart svakere, men den kan ikke garantere private-scoren.
