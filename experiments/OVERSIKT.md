# Oversikt: toppmodeller, innlevering og tester

Sist oppdatert 2026-11-04 22:05. Alle innsendinger over VT1 med notebook, maskinvare og tid ligger i `kaggle-submissions-notebook/OVERSIKT.md`. Dev = snitt av 2019, 2020 og 2021. Holdout = 2022. Public = 2023, private = 2024, og private er det som teller. Karakteren bruker den beste av våre to valgte innleveringer på private.

Alle scorer per eksperiment står i `MODELS_AND_SCORES.md`. Dev og holdout under er for snittet av seeds der ikke annet står.

## 1. Toppscorere med full trening

| Modell | Hva det er | Dev | Holdout | Public | Notebook på 4 CPU / 32 GB |
|---|---|---|---|---|---|
| **E0276** | 0,45 E0266 + 0,45 E0270 + 0,1 nevralt nett E0247 | **0,99425** | 0,99334 | **0,99629** | Kjører, to kjøringer på A100 |
| **E0277** | 0,45 E0266 + 0,45 E0268 + 0,1 nevralt nett E0247 | 0,99421 | **0,99336** | 0,99628 | Kjører på A100 |
| E0275 | E0266 + E0268 + E0270 | 0,99412 | 0,99322 | 0,99620 | Notebook-fil 0,99620, men ikke lik Kaggle-filen (del 5) |
| **E0272** | E0266 + E0270: LightGBM + totrinns XGBoost | 0,99412 | 0,99324 | 0,99618 | Notebook-fil 0,99618, men ikke lik Kaggle-filen (del 5). Gammel node kjører |
| E0273 | E0266 + E0268 | 0,99409 | 0,99324 | 0,99617 | Kjører |
| E0274 | E0266 + E0267 | 0,99410 | 0,99323 | 0,99616 | Ikke laget |
| E0270 | Totrinns XGBoost med `xplant`, `extra`, `lpz`, `constr2`, `pk` | 0,99395 | 0,99299 | 0,99615 | Notebook-fil 0,99617, men ikke lik Kaggle-filen (del 5) |
| **E0265** | E0242 + E0244 | 0,99389 | 0,99315 | 0,99612 | Godkjent: 557 min, 20,2 GB, notebook-resultat 0,99612 |
| E0266 | LightGBM med `xplant`, `extra`, `lpz`, `constr2`, `pk` | 0,99403 | 0,99330 | 0,99611 | Ikke laget |
| **E0246** | E0242 + E0241 | 0,99389 | 0,99320 | 0,99610 | Godkjent to ganger: 524 og 823 min, 19,6 GB, notebook-resultat 0,99610 |
| E0250 | Totrinns XGBoost + `xplant` + `extra` | 0,99380 | 0,99291 | 0,99608 | Ikke laget |
| E0264 | E0242 + E0233 | 0,99384 | 0,99325 | 0,99607 | Ikke laget |
| E0226 | LightGBM + totrinns LightGBM, MILP med tidsgrense | 0,99367 | 0,99320 | 0,99602 | Godkjent: 286 min, notebook-resultat 0,99599 |
| E0235 | Som E0226, MILP uten tidsgrense | 0,99367 | 0,99315 | 0,99599 | Godkjent to ganger: 520 og 787 min, notebook-resultat 0,99599 |
| E0234 | Totrinns XGBoost, MILP uten tidsgrense | 0,99367 | 0,99274 | 0,99598 | Godkjent to ganger: 489 og 708 min, notebook-resultat 0,99598 |

## 2. Nye medlemmer: de små gruppene samlet

`lpz` + `constr2` + `pk` lagt til hver av modellene. Gevinst per seed mot modellen uten gruppene. Krav: +0,0002, positiv i minst 2 av 3 år, holdout faller ikke.

| Modell | Dev per seed | Gevinst | 2019 / 2020 / 2021 | Holdout per seed | Dev snitt | Holdout snitt | Vurdering |
|---|---|---|---|---|---|---|---|
| **E0266** LightGBM | 0,99392 | **+0,00027** | +0,00007 / +0,00060 / +0,00014 | 0,99321 (+0,00001) | 0,99403 | 0,99330 | **Består** |
| E0267 totrinns uten `extra` | 0,99391 | +0,00019 | +0,00008 / +0,00035 / +0,00014 | 0,99295 (+0,00009) | 0,99402 | 0,99305 | Rett under, positiv alle år |
| E0268 totrinns med `extra` | 0,99391 | +0,00013 | +0,00007 / +0,00028 / +0,00003 | 0,99297 (+0,00016) | 0,99401 | 0,99308 | Under, men retter opp mye av fallet på holdout |
| E0270 XGBoost | 0,99383 | +0,00015 | +0,00008 / +0,00036 / −0,00000 | 0,99290 (+0,00008) | 0,99395 | 0,99299 | Under, men holdout opp |

Mye av gevinsten kommer fortsatt fra 2020.

### Shuffle-test

Treningsetikettene er permutert, og scoren er mot de ekte etikettene. Forventet rundt 0,5 over alle år.

| Modell | Over alle år, per permutasjon | Snitt | Innen år |
|---|---|---|---|
| E0242 | 0,51041 / 0,48269 / 0,49345 | 0,49552 | 0,56272 |
| E0241 | 0,51776 | | 0,46677 |
| **E0266** | 0,53529 / 0,49999 / 0,48873 / 0,52624 / 0,48823 | **0,50770** | 0,55034 |
| E0268 | 0,50082 | | 0,41988 |
| E0270 | 0,50249 / 0,48684 / 0,47494 | 0,48809 | |

**E0266 er avklart.** Den første verdien på 0,535 var støy: snittet av fem permutasjoner er 0,508, med standardfeil rundt 0,010.

## 3. De fire høyest rangerte for innlevering

Rangert på dev, holdout og robusthetstesten. Public er bare en sjekk.

| Rang | Modell | Hvorfor | Risiko |
|---|---|---|---|
| 1 | **E0276** | Høyest på dev og i fremover-snittet (0,99396). Beste i 41 % av trekkene | Nevralt nett består ikke kravet, men er godkjent av oss. Trenger GPU. Notebook kjører |
| 2 | **E0277** | Nesten lik E0276, best holdout | Som E0276, og to LightGBM i stedet for XGBoost |
| 3 | **E0272** | Best uten nevralt nett (fremover 0,99383). Bare CPU | Notebook-filen har public 0,99618, men er ikke lik Kaggle-filen. Årsak ikke funnet |
| 4 | **E0246** | Uten de nye gruppene. Notebook godkjent, a og b er identiske | Lavere dev (0,99389). Over 12 t på den gamle noden |

E0265 er likeverdig med E0246, men er bare kjørt på den nye noden.

### Nevralt nett

Kravet var satt før kjøringen: dev +0,0002 med fast vekt 0,1. **Det er ikke oppfylt i noen av testene.**

| 0,1 nevralt nett på | Dev | Per år | Holdout | Public |
|---|---|---|---|---|
| E0272 (gir E0276) | +0,00013 | +0,00009 / +0,00011 / +0,00019 | +0,00010 | +0,00011 |
| E0273 (gir E0277) | +0,00013 | +0,00008 / +0,00012 / +0,00019 | +0,00012 | +0,00011 |
| E0246 | +0,00015 | +0,00009 / +0,00018 / +0,00019 | +0,00013 | Ikke sendt inn |

Gevinsten er liten, men positiv overalt. Regelen sier også at en notebook må gjenta vår beste Kaggle-score, og den beste er nå E0276. **Avgjort 2026-11-04: nevralt nett tas i bruk selv om det er under kravet.**

### Par

**Anbefaling nå: E0276 + E0246.** Reserve uten GPU: E0272 + E0246.

| Par | Forventet maks, fremover | Nummer to vinner i |
|---|---|---|
| E0276 + E0266 | 0,99385 | 10 % |
| E0276 + E0277 | 0,99385 | 30 % |
| E0276 + E0272 | 0,99384 | 10 % |
| E0276 + E0246 | 0,99384 | 4 % |
| E0276 + E0265 | 0,99384 | 4 % |
| E0272 + E0246 | 0,99371 | 8 % |

Parene skiller seg med høyst 0,00001, så tallene avgjør ikke valget av nummer to. E0246 velges fordi den er den eneste uten `lpz`, `constr2` og `pk`, og fordi notebooken allerede er godkjent. Det er en forsikring mot at de nye gruppene svikter i 2024, ikke noe tallene her kan vise.

## 4. Robusthetstest 3

Kjøres med `tools/analysis/robustness.py`. Vanlige folder og fremover-folder (trener bare på tidligere år). 2021 og 2022 er like i begge, så bare 2019 og 2020 gir ny informasjon.

| Modell | Vanlig 2019 / 2020 / 2021 | Fremover 2019 / 2020 | Holdout | Snitt 4 år, vanlig | Snitt 4 år, fremover | Vektet 2024 |
|---|---|---|---|---|---|---|
| E0276 | 0,99466 / 0,99214 / 0,99594 | 0,99452 / 0,99204 | 0,99334 | 0,99402 | **0,99396** | 0,99447 |
| E0277 | 0,99470 / 0,99205 / 0,99590 | 0,99452 / 0,99194 | 0,99336 | 0,99400 | 0,99393 | 0,99446 |
| E0272 | 0,99457 / 0,99203 / 0,99575 | 0,99447 / 0,99186 | 0,99324 | 0,99390 | 0,99383 | 0,99430 |
| E0275 | 0,99461 / 0,99201 / 0,99573 | 0,99449 / 0,99185 | 0,99322 | 0,99389 | 0,99382 | 0,99431 |
| E0273 | 0,99462 / 0,99193 / 0,99571 | 0,99448 / 0,99176 | 0,99324 | 0,99388 | 0,99380 | 0,99428 |
| E0274 | 0,99460 / 0,99196 / 0,99574 | 0,99447 / 0,99166 | 0,99323 | 0,99388 | 0,99377 | 0,99429 |
| E0266 | 0,99454 / 0,99185 / 0,99569 | 0,99442 / 0,99162 | 0,99330 | 0,99385 | 0,99376 | 0,99420 |
| E0270 | 0,99447 / 0,99181 / 0,99557 | 0,99438 / 0,99170 | 0,99299 | 0,99371 | 0,99366 | 0,99421 |
| E0265 | 0,99455 / 0,99150 / 0,99563 | 0,99443 / 0,99123 | 0,99315 | 0,99371 | 0,99361 | 0,99420 |
| E0246 | 0,99453 / 0,99151 / 0,99562 | 0,99440 / 0,99116 | 0,99320 | 0,99372 | 0,99359 | 0,99418 |
| E0250 | 0,99440 / 0,99144 / 0,99557 | 0,99428 / 0,99149 | 0,99291 | 0,99358 | 0,99356 | 0,99414 |

**Blanding med XGBoost:** E0272 og E0273 er nesten like på dev, men E0272 vinner i 2020 fremover (0,99186 mot 0,99176). Tredje medlem (E0275) gir ingenting på dev eller holdout.

### Uenighet på testdata (Spearman, 2023 / 2024)

E0266 mot E0270: 0,9914 / 0,9945. E0246 mot E0270: 0,9937 / 0,9948. E0246 mot E0266: 0,9974 / 0,9974.

**Begrensning:** det finnes bare fire validerte år, og alle årene var med i utviklingen av modellene. Testen kan vise om en modell er klart svakere, men den kan ikke garantere private-scoren. Forskjellen mellom årene er rundt 0,0022, langt større enn forskjellene mellom modellene.

## 5. Notebook-kjøringer og tester som kjører nå

Alle kjørt på 4 CPU og 32 GB uten nettverk. Node a er nyere, node b er gammel.

| Notebook | Node a | Node b | a = b | Public |
|---|---|---|---|---|
| E0234 | 489 min, 17,8 GB | 708 min | Ja | 0,99598 |
| E0235 | 520 min, 15,7 GB | **787 min** | Ja | 0,99599 |
| E0246 | 524 min, 19,6 GB | **823 min** | Ja | 0,99610 |
| E0265 | 557 min, 20,2 GB | Ikke kjørt | | 0,99612 |
| E0272 | 522 min, 32,4 GB | Kjører | | 0,99618 |
| E0270 | 488 min, 31,8 GB | Ikke kjørt | | 0,99617 |
| E0273 | 577 min, 22,2 GB | Ikke kjørt | | 0,99617 |
| E0275 | 599 min, 32,6 GB | Ikke kjørt | | 0,99620 |

Resultatene er identiske mellom nodetypene. **E0235 og E0246 går over 12 timer på den gamle noden** (13,1 og 13,7 t). E0272 og E0276 blir lengre enn E0265. Trening på hver 3. time er reserven, men den sparer bare en liten del av tiden.

| Kjører nå | Status |
|---|---|
| Notebook på 4 CPU / 32 GB, ny node: E0250, E0264, E0266, E0274, E0221 | Startet 21:56 |
| Notebook på H100: E0210, E0210b | Startet 21:56 |
| Notebook på gammel node: E0272 | Startet 11:50 |
| Notebook på A100 eller H100 og 4 CPU / 32 GB: E0276 (to kjøringer), E0277 | Startet 17:04 og 17:37 |
| LP og MILP for alle 3647 caser mot lageret | Startet 20:57 |
| Prøvekjøring av E0250, E0264, E0266, E0274 | Startet 21:56 |

### Avvik i notebook-kjøringene

| Notebook | Spearman mot Kaggle-filen | Største forskjell | Public, Kaggle-fil | Public, notebook-fil |
|---|---|---|---|---|
| E0272 | 0,99937 | 0,218 | 0,99618 | 0,99618 |
| E0270 | 0,99857 | 0,463 | 0,99615 | 0,99617 |
| E0273 | 0,99945 | 0,235 | 0,99617 | 0,99617 |
| E0275 | 0,99956 | 0,272 | 0,99620 | 0,99620 |

Public-scoren endrer seg ikke, men filene er ikke like, og avviket er bredt: alle 725 caser har største forskjell over 0,01. Prøvekjøringene med LP og MILP fra lageret traff 1,0.

Utelukket så langt: pakkeversjoner og bibliotekfiler, LP og MILP for 24 testcaser (identiske, 0 av 288 kolonner flytter seg), nodetype (`memE0272` og `vfyE0270-a` gikk på samme node), XGBoost alene (E0273 er uten XGBoost og avviker også) og verifiseringsmiljøet (E0270 med lagret LP og MILP i det miljøet: Spearman 0,9999996). Åpent: LP og MILP for treningscasene.

Minnetallene fra verifiseringen er i GB (10^9), så 32,4 GB er 30,2 GiB.

### Prøvekjøringer med LP og MILP fra lageret

| Notebook | Tid uten LP og MILP | Toppminne | Spearman mot Kaggle-filen | Største forskjell |
|---|---|---|---|---|
| E0276 på A100 | 159 min, nettet 34 av dem | **30,3 GiB av 32** | 0,9999998 | 0,0030 |
| E0275 på ny node | 158 min | 28,7 GiB av 32 | 1,0 | 0,0022 |
| E0272 på ny node | 109 min | 29,9 GiB av 32 | 1,0 | 0,0032 |
| E0277 på idun-01-06 | 146 min | 20,9 GiB av 32 | 0,999989 | 0,0442 |

E0276, E0275 og E0272 gir samme prediksjon som på Kaggle. E0277 avviker litt mer, og årsaken er ikke sjekket. **Minnet er for nært grensen for modellene med XGBoost.** Minnemålingen av E0272 viser at toppen kommer når XGBoost-trinnet bygger dataene sine. E0277 uten XGBoost holder seg på 20,9 GiB.

### Siste tester på modellene

| Test | Dev mot utgangspunktet | Vurdering |
|---|---|---|
| E0278: E0266 + alle gjenværende små grupper | +0,00002 (−0,00011 / +0,00002 / +0,00013) | Forkastet |
| E0279: læringsrate 0,025, 1800 runder | +0,00006 per seed, +0,00001 på snittet | Forkastet, omtrent 3 ganger så lang trening |
| E0280: `min_data_in_leaf` 5000, `lambda_l2` 30 | −0,00007 | Forkastet |
| E0281: `extra_trees` | −0,00021. I E0276: −0,00001 med vekt 0,1 | Forkastet |
| E0282: XGBoost med dybdegrense | +0,00005. I stedet for E0270 i E0276: 0,00000 | Ikke brukt |
| E0283: nevralt nett med tre nye seeds | Seks seeds i E0276: +0,00001. Med vekt 0,15: +0,00002 | Ikke brukt |

Kolonnesjekk: alle 288 kolonnene i notebooken er identiske med modellene på Kaggle, og treningskoden til alle seks kandidatene er kjørt på et lite utvalg.

## 5b. Blending og stacking mot E0276

Dev 0,99425, holdout 0,99334. Alt som tilpasses er tilpasset på to år og scoret på det tredje. Holdout er den rene testen, fordi medlemmene der er trent bare på dev-årene. Kjøres med `tools/analysis/stack_tests.py`. **Ingenting består kravet på +0,0002.**

| Metode | Dev | Holdout | Vurdering |
|---|---|---|---|
| Hill climbing over 17 medlemmer | −0,00001 | −0,00001 | Finner nesten samme vekter som E0276 (0,375 / 0,375 / 0,125 + 0,125 E0267) |
| Logistisk stacking av de tre medlemmene | −0,00001 | −0,00000 | Samme |
| Rangsnitt | +0,00000 | −0,00010 | Forkastet |
| Snitt av sannsynligheter | −0,00003 | +0,00011 | 2021 −0,00018, forkastet |
| Vekt på nettet 0,15 i stedet for 0,1 | +0,00001 | −0,00002 | Ingen gevinst |
| Nettet med 2 seeds i stedet for 3 | 0,00000 | 0,00000 | Kan spare omtrent 11 min på A100 |
| Glatting over nabotimer | −0,00001 | −0,00004 | Forkastet |
| Ukenivå-stacking, 25 % av justeringen | −0,00008 | −0,00001 | Forkastet |
| Ukenivå-stacking, 100 % av justeringen | −0,00116 | −0,00146 | Forkastet |
| LightGBM på restfeilen | −0,00027 | −0,00033 | Forkastet |
| LightGBM som nivå 2 | −0,00039 | −0,00068 | Forkastet |
| Logistisk per anlegg | −0,00032 | −0,00029 | Forkastet |
| Kalibrering per enhet | −0,00049 | −0,00013 | Forkastet |

Den enkle blandingen ligger på et platå: mer tilpassede metoder taper, og de overtilpasser på de to treningsårene.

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
