# Kaggle-innsendinger over VT1

Sist oppdatert 2026-11-06 14:30. VT1 har 0,99040 på public. Dette gjelder 31 modeller, og hver har en notebook i denne mappen. Notebookene er laget av `tools/build_short_notebooks.py`, og denne filen av `tools/build_submission_catalog.py`.

For å kjøre en notebook herfra: sett `UC_DATA_DIR` til datamappen, eller legg `data/` ved siden av notebooken. `requirements.txt` ligger her også.

## 1. Kort oppsummert

- **Alle 31 notebookene er kjørt ferdig på 4 CPU / 32 GB, og alle kan leveres** (kolonnen «Kan leveres» i del 2). Ingen notebook-fil endrer public med mer enn 0,00003, og alle ligger minst 0,0002 over VT1.
- **E0276 og E0277 treffer public nøyaktig: notebook-filene fikk 0,99629 og 0,99628, samme som Kaggle-filene.** De brukte 564 og 570 min med H100 og 30,9 og 22,5 GB. E0276 er kjørt to ganger på to ulike noder og ga nøyaktig samme fil.
- **Alle modellene med `lpz`, `constr2` og `pk` gir en litt annen fil enn pipelinen** (Spearman 0,9986–0,9996), men public endrer seg med høyst 0,00003. Modellene uten disse gruppene (E0246, E0250, E0264, E0265) gir samme fil.
- **Alle modellene her slår alle de 10 VT-ene på public.** Poengene regnes på private, så det er marginen der som teller, og den kan vi ikke se.
- **Anbefaling nå: E0274 + E0246, begge uten GPU.** Den beste av de to må kunne reproduseres, og de to ligger så nær hverandre at begge må det. Begge er kjørt på 4 CPU / 32 GB på under 10 timer og under 22 GB. E0276 og E0277 er bare 0,0001 bedre, men trenger GPU. Valget gjøres på Kaggle av dere.

## 2. Scorer

Sortert etter høyeste public. Dev er snittet av 2019, 2020 og 2021. Holdout er 2022, altså vårt eget testår, som er holdt utenfor dev-foldene. Public er 2023. Private er 2024 og vises først etter fristen. Enkeltmodeller er målt på snittet av seedene, altså det som faktisk sendes inn.

«Kan leveres» følger reglene: notebooken er kjørt ferdig på 4 CPU / 32 GB på under 12 timer og under 32 GiB minne, og notebook-filen slår de samme VT-ene som Kaggle-filen («A small difference (not affecting your ranking against VTs) is acceptable»). Der notebook-filen ikke er sendt inn, regnes den som lik når Spearman er minst 0,9999. Merknadene er ting å vite, men stopper ikke leveringen.

| Modell | 2019 | 2020 | 2021 | Dev | Holdout 2022 (test) | Public, Kaggle-fil | Public, notebook-fil | Over VT1 | Kan leveres |
|---|---|---|---|---|---|---|---|---|---|
| E0276 | 0,99466 | 0,99214 | 0,99594 | **0,99425** | 0,99334 | 0,99629 | 0,99629 | +0,0059 | **Ja**, trenger GPU |
| E0277 | 0,99470 | 0,99205 | 0,99590 | **0,99421** | 0,99336 | 0,99628 | 0,99628 | +0,0059 | **Ja**, trenger GPU |
| E0275 | 0,99461 | 0,99201 | 0,99573 | **0,99412** | 0,99322 | 0,99620 | 0,99620 | +0,0058 | **Ja**, over 32 GB, men under 32 GiB |
| E0274 | 0,99460 | 0,99196 | 0,99574 | **0,99410** | 0,99323 | 0,99616 | 0,99619 | +0,0058 | **Ja** |
| E0272 | 0,99457 | 0,99203 | 0,99575 | **0,99412** | 0,99324 | 0,99618 | 0,99618 | +0,0058 | **Ja**, over 12 t på gammel node, over 32 GB, men under 32 GiB |
| E0270 | 0,99447 | 0,99181 | 0,99557 | **0,99395** | 0,99299 | 0,99615 | 0,99617 | +0,0058 | **Ja** |
| E0273 | 0,99462 | 0,99193 | 0,99571 | **0,99409** | 0,99324 | 0,99617 | 0,99617 | +0,0058 | **Ja** |
| E0265 | 0,99455 | 0,99150 | 0,99563 | **0,99389** | 0,99315 | 0,99612 | 0,99612 | +0,0057 | **Ja** |
| E0266 | 0,99454 | 0,99185 | 0,99569 | **0,99403** | 0,99330 | 0,99611 | 0,99609 | +0,0057 | **Ja** |
| E0246 | 0,99453 | 0,99151 | 0,99562 | **0,99389** | 0,99320 | 0,99610 | 0,99610 | +0,0057 | **Ja**, over 12 t på gammel node |
| E0250 | 0,99440 | 0,99144 | 0,99557 | **0,99380** | 0,99291 | 0,99608 | Ikke sendt inn | +0,0057 | **Ja**, public ikke målt, men Spearman ≥ 0,9999 |
| E0264 | 0,99445 | 0,99147 | 0,99560 | **0,99384** | 0,99325 | 0,99607 | Ikke sendt inn | +0,0057 | **Ja**, public ikke målt, men Spearman ≥ 0,9999 |
| E0226 | 0,99433 | 0,99124 | 0,99544 | **0,99367** | 0,99320 | 0,99602 | 0,99599 | +0,0056 | **Ja**, MILP-tidsgrense |
| E0235 | 0,99429 | 0,99127 | 0,99546 | **0,99367** | 0,99315 | 0,99599 | 0,99599 | +0,0056 | **Ja**, over 12 t på gammel node |
| E0234 | 0,99424 | 0,99134 | 0,99543 | **0,99367** | 0,99274 | 0,99598 | 0,99598 | +0,0056 | **Ja** |
| E0224 | 0,99426 | 0,99048 | 0,99472 | **0,99316** | 0,99293 | 0,99565 | 0,99563 | +0,0053 | **Ja**, MILP-tidsgrense |
| E0221 | 0,99350 | 0,98736 | 0,99403 | **0,99163** | 0,99192 | 0,99530 | 0,99533 | +0,0049 | **Ja** |
| E0210b | 0,99041 | 0,98622 | 0,98999 | **0,98887** | 0,99028 | 0,99325 | Ikke sendt inn | +0,0029 | **Ja**, public ikke målt, men Spearman ≥ 0,9999, trenger GPU |
| E0212 | 0,99035 | 0,98594 | 0,99036 | **0,98889** | 0,99030 | 0,99315 | 0,99315 | +0,0028 | **Ja**, trenger GPU |
| E0210 | 0,99039 | 0,98584 | 0,99027 | **0,98883** | 0,99025 | 0,99311 | Ikke sendt inn | +0,0027 | **Ja**, public ikke målt, men Spearman ≥ 0,9999, trenger GPU |
| E0147 | 0,99022 | 0,98488 | 0,99020 | **0,98843** | 0,98979 | 0,99278 | Ikke sendt inn | +0,0024 | **Ja**, public ikke målt, men Spearman ≥ 0,9999 |
| E0151 | 0,98980 | 0,98536 | 0,98990 | **0,98835** | 0,98938 | 0,99243 | Ikke sendt inn | +0,0020 | **Ja**, public ikke målt, men Spearman ≥ 0,9999 |
| E0133 | 0,98841 | 0,97640 | 0,98947 | **0,98476** | 0,98964 | 0,99196 | 0,99196 | +0,0016 | **Ja** |
| E0088 | 0,98826 | 0,97513 | 0,98917 | **0,98419** | 0,98941 | 0,99193 | 0,99193 | +0,0015 | **Ja** |
| E0108 | 0,98832 | 0,97542 | 0,98946 | **0,98440** | 0,98954 | 0,99182 | 0,99182 | +0,0014 | **Ja** |
| E0070 | 0,98853 | 0,97266 | 0,98892 | **0,98337** | 0,98931 | 0,99135 | 0,99135 | +0,0010 | **Ja** |
| E0085 | 0,98852 | 0,97289 | 0,98901 | **0,98347** | 0,98931 | 0,99134 | 0,99134 | +0,0009 | **Ja** |
| E0103 | 0,98860 | 0,97345 | 0,98912 | **0,98373** | 0,98951 | 0,99131 | 0,99131 | +0,0009 | **Ja** |
| E0072 | 0,98751 | 0,97316 | 0,98699 | **0,98255** | 0,98855 | 0,99126 | 0,99126 | +0,0009 | **Ja** |
| E0081 | 0,98747 | 0,97387 | 0,98763 | **0,98299** | 0,98862 | 0,99123 | 0,99123 | +0,0008 | **Ja** |
| E0046 | 0,98743 | 0,96929 | 0,98902 | **0,98191** | 0,98797 | 0,99061 | 0,99061 | +0,0002 | **Ja** |

## 3. Notebook, maskinvare og tid

Tid og minne er målt på hele notebooken med nettverket blokkert. Minnet er i GB (10^9), så 32,6 GB er 30,3 GiB. Kaggle-filen er laget i pipelinen, som regel med flere CPU-er enn notebooken. Node-typene: pec6520 er nyere, pe630 er den gamle og tregeste.

| Modell | Notebook | Kaggle-fil trent på | Notebook kjørt på | Tid | Minne | Spearman mot Kaggle-fil | Største forskjell | Status |
|---|---|---|---|---|---|---|---|---|
| E0276 | `E0276_blend_266_270_nn247.ipynb` | 16 CPU, 28 CPU, GPU (A100) | idun-01-03 (H100), 4 CPU / 32 GB + GPU<br>idun-01-06 (H100), 4 CPU / 32 GB + GPU | 564 min (9,4 t)<br>557 min (9,3 t) | 30,9 GB<br>30,8 GB | 0,9994354<br>0,9994354 | 0,1955<br>0,1955 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet. Kjøring a og b er like |
| E0277 | `E0277_blend_266_268_nn247.ipynb` | 28 CPU, GPU (A100) | idun-01-06 (H100), 4 CPU / 32 GB + GPU | 570 min (9,5 t) | 22,5 GB | 0,9994992 | 0,2055 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0275 | `E0275_blend_266_268_270.ipynb` | 16 CPU, 28 CPU | idun-04-05 (pec6520), 4 CPU / 32 GB | 599 min (10,0 t) | 32,6 GB | 0,9995568 | 0,2725 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0274 | `E0274_blend_266_267.ipynb` | 28 CPU | idun-03-07 (pec6520), 4 CPU / 32 GB | 564 min (9,4 t) | 21,6 GB | 0,9994124 | 0,2428 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0272 | `E0272_blend_266_270.ipynb` | 16 CPU, 28 CPU | idun-04-24 (pec6520), 4 CPU / 32 GB<br>idun-12-01 (pe630, gammel), 4 CPU / 32 GB | 522 min (8,7 t)<br>835 min (13,9 t), **over 12 t** | 32,4 GB<br>32,3 GB | 0,9993695<br>0,9993695 | 0,2176<br>0,2176 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet. Kjøring a og b er like |
| E0270 | `E0270_xgb_extra_lpz_constr2_pk.ipynb` | 16 CPU | idun-04-09 (pec6520), 4 CPU / 32 GB | 488 min (8,1 t) | 31,8 GB | 0,9985728 | 0,4635 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0273 | `E0273_blend_266_268.ipynb` | 28 CPU | idun-04-06 (pec6520), 4 CPU / 32 GB | 577 min (9,6 t) | 22,2 GB | 0,9994527 | 0,2350 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0265 | `E0265_blend_242_244.ipynb` | 28 CPU | idun-04-05 (pec6520), 4 CPU / 32 GB | 557 min (9,3 t) | 20,2 GB | 1,0000000 | 0,0017 | Gir samme resultat som Kaggle-filen |
| E0266 | `E0266_lgbm_lpz_constr2_pk.ipynb` | 28 CPU | idun-03-04 (pec6520), 4 CPU / 32 GB | 530 min (8,8 t) | 16,2 GB | 0,9990164 | 0,2688 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0246 | `E0246_blend_242_241.ipynb` | 28 CPU | idun-04-05 (pec6520), 4 CPU / 32 GB<br>idun-12-01 (pe630, gammel), 4 CPU / 32 GB | 524 min (8,7 t)<br>823 min (13,7 t), **over 12 t** | 19,6 GB<br>19,5 GB | 1,0000000<br>1,0000000 | 0,0031<br>0,0031 | Gir samme resultat som Kaggle-filen. Kjøring a og b er like |
| E0250 | `E0250_xgb_level_xplant_extra.ipynb` | 16 CPU | idun-03-02 (pec6520), 4 CPU / 32 GB | 478 min (8,0 t) | 28,8 GB | 0,9999997 | 0,0000 | Gir samme resultat som Kaggle-filen |
| E0264 | `E0264_blend_242_233.ipynb` | 28 CPU | idun-03-03 (pec6520), 4 CPU / 32 GB | 529 min (8,8 t) | 17,9 GB | 1,0000000 | 0,0020 | Gir samme resultat som Kaggle-filen |
| E0226 | `E0226_blend_222_223.ipynb` | 28 CPU | idun-05-35 (per670), 4 CPU / 32 GB | 286 min (4,8 t) | 15,8 GB | 0,9993892 | 0,7672 | Avhenger av maskinens fart: MILP har tidsgrense |
| E0235 | `E0235_blend_232_233.ipynb` | 28 CPU | idun-03-05 (pec6520), 4 CPU / 32 GB<br>idun-12-02 (pe630, gammel), 4 CPU / 32 GB | 520 min (8,7 t)<br>787 min (13,1 t), **over 12 t** | 15,7 GB<br>15,7 GB | 0,9999999<br>0,9999999 | 0,0050<br>0,0050 | Gir samme resultat som Kaggle-filen. Kjøring a og b er like |
| E0234 | `E0234_xgb_level_lpt_milpqn.ipynb` | 4 CPU | idun-04-05 (pec6520), 4 CPU / 32 GB<br>idun-12-02 (pe630, gammel), 4 CPU / 32 GB | 489 min (8,1 t)<br>708 min (11,8 t) | 17,8 GB<br>17,7 GB | 0,9999999<br>0,9999999 | 0,0000<br>0,0000 | Gir samme resultat som Kaggle-filen. Kjøring a og b er like |
| E0224 | `E0224_blend_219_220.ipynb` | 28 CPU | idun-05-35 (per670), 4 CPU / 32 GB | 196 min (3,3 t) | 15,7 GB | 0,9994746 | 0,2247 | Avhenger av maskinens fart: MILP har tidsgrense |
| E0221 | `E0221_blend_213_214.ipynb` | 28 CPU | idun-03-06 (pec6520), 4 CPU / 32 GB | 100 min (1,7 t) | 15,4 GB | 0,9994907 | 0,3050 | Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet |
| E0210b | `E0210b_blend_147_nn203_w20.ipynb` | 16 CPU, GPU (A100) | idun-01-06 (H100), 4 CPU / 32 GB + GPU | 110 min (1,8 t) | 15,8 GB | 0,9999439 | 0,0968 | Nesten lik Kaggle-filen. Nettet på GPU gir små forskjeller |
| E0212 | `E0212_blend_147_nn204.ipynb` | 16 CPU, GPU (H100) | IDUN A100 + 4 CPU / 32 GB | 114 min (1,9 t) | 15,8 GB | 0,9999800 |  | Gir samme resultat som Kaggle-filen |
| E0210 | `E0210_blend_147_nn203_w10.ipynb` | 16 CPU, GPU (A100) | idun-01-03 (H100), 4 CPU / 32 GB + GPU | 117 min (2,0 t) | 15,8 GB | 0,9999854 | 0,0522 | Nesten lik Kaggle-filen. Nettet på GPU gir små forskjeller |
| E0147 | `E0147_blend_140_141.ipynb` | 16 CPU | idun-03-03 (pec6520), 4 CPU / 32 GB | 94 min (1,6 t) | 20,7 GB | 1,0000000 | 0,0022 | Gir samme resultat som Kaggle-filen |
| E0151 | `E0151_blend_149_150.ipynb` | 16 CPU | idun-03-17 (pec6520), 4 CPU / 32 GB | 85 min (1,4 t) | 21,9 GB | 1,0000000 | 0,0000 | Gir samme resultat som Kaggle-filen |
| E0133 | `E0133_blend_103_132.ipynb` | 16 CPU | idun-05-33 (per670), 4 CPU / 32 GB | 72 min (1,2 t) | 18,9 GB | 1,0000000 | 0,0028 | Gir samme resultat som Kaggle-filen |
| E0088 | `E0088_blend_70_87.ipynb` | 16 CPU | idun-05-33 (per670), 4 CPU / 32 GB | 68 min (1,1 t) | 18,4 GB | 0,9999999 | 0,0048 | Gir samme resultat som Kaggle-filen |
| E0108 | `E0108_blend_103_106.ipynb` | 16 CPU | idun-05-10 (pec6420), 4 CPU / 32 GB | 92 min (1,5 t) | 18,4 GB | 1,0000000 | 0,0031 | Gir samme resultat som Kaggle-filen |
| E0070 | `E0070_lgbm_combo_all.ipynb` | 16 CPU | idun-05-33 (per670), 4 CPU / 32 GB | 34 min (0,6 t) | 13,3 GB | 0,9999998 | 0,0083 | Gir samme resultat som Kaggle-filen |
| E0085 | `E0085_lgbm70_lr025.ipynb` | 16 CPU | idun-03-01 (pec6520), 4 CPU / 32 GB | 77 min (1,3 t) | 13,3 GB | 1,0000000 | 0,0028 | Gir samme resultat som Kaggle-filen |
| E0103 | `E0103_lgbm70_reg.ipynb` | 16 CPU | idun-03-11 (pec6520), 4 CPU / 32 GB | 40 min (0,7 t) | 13,3 GB | 1,0000000 | 0,0026 | Gir samme resultat som Kaggle-filen |
| E0072 | `E0072_xgb_combo_all.ipynb` | 16 CPU | idun-05-35 (per670), 4 CPU / 32 GB | 16 min (0,3 t) | 14,4 GB | 1,0000000 | 0,0000 | Gir samme resultat som Kaggle-filen |
| E0081 | `E0081_xgb72_eta05.ipynb` | 16 CPU | idun-03-11 (pec6520), 4 CPU / 32 GB | 40 min (0,7 t) | 14,4 GB | 1,0000000 | 0,0000 | Gir samme resultat som Kaggle-filen |
| E0046 | `E0046_lgbm_mix_sys_econ.ipynb` | 16 CPU | idun-04-03 (pec6520), 4 CPU / 32 GB | 12 min (0,2 t) | 9,4 GB | 1,0000000 | 0,0048 | Gir samme resultat som Kaggle-filen |

## 4. Modeller og features

Alle bruker 3 seeds per medlem, bortsett fra nettet i E0212. Antall features er per medlem. Et totrinnsmedlem får i tillegg 15 features fra stage 1 i stage 2.

| Modell | Type | Medlemmer | Antall features | Spesielle features | Hva gjør den unik | Shuffle-test |
|---|---|---|---|---|---|---|
| E0276 | Blanding, LightGBM + totrinns XGBoost + nevralt nett | 0,45 E0266 + 0,45 E0270 + 0,1 E0247 | 288 + 288 + 198 | `lpz`, `constr2`, `pk`, nett på sekvens per enhet | Høyest på dev og public, og nesten høyest på holdout. Nettet er under kravet vårt (dev +0,00013), men godkjent av oss. Trenger GPU og har høyt minne. | 0,508 / 0,488 / E0247 ikke testet |
| E0277 | Blanding, LightGBM + totrinns LightGBM + nevralt nett | 0,45 E0266 + 0,45 E0268 + 0,1 E0247 | 288 + 288 + 198 | `lpz`, `constr2`, `pk`, nett på sekvens per enhet | Nesten lik E0276, best holdout, uten XGBoost og derfor lavt minne (22,5 GB i full kjøring). Trenger GPU. | 0,508 / 0,501 / E0247 ikke testet |
| E0275 | Blanding, LightGBM + totrinns LightGBM + totrinns XGBoost | E0266 + E0268 + E0270 | 288 + 288 + 288 | `lpz`, `constr2`, `pk` | Tre medlemmer. Høyest public av notebookene som er ferdige. Tredje medlem gir ingenting på dev. Høyt minne. | 0,508 / 0,501 / 0,488 |
| E0274 | Blanding, LightGBM + totrinns LightGBM | E0266 + E0267 | 288 + 271 | `lpz`, `constr2`, `pk`, totrinnsmodellen uten `extra` | Som E0273, men medlemmene ser litt ulike features. | 0,508 / ikke registrert |
| E0272 | Blanding, LightGBM + totrinns XGBoost | E0266 + E0270 | 288 + 288 | `lpz`, `constr2`, `pk` | Best i fremover-testen uten nett. Mangfold fra to biblioteker. Høyt minne. | 0,508 / 0,488 |
| E0270 | Totrinns XGBoost |  | 288 | `lpz`, `constr2`, `pk` | Høyest public av enkeltmodellene. Gir mangfold mot LightGBM. | 0,488 (3 perm.) |
| E0273 | Blanding, LightGBM + totrinns LightGBM | E0266 + E0268 | 288 + 288 | `lpz`, `constr2`, `pk` | Samme nivå som E0272 uten XGBoost, og derfor mye lavere minne. | 0,508 / 0,501 (1 perm.) |
| E0265 | Blanding, 2 LightGBM | E0242 + E0244 | 260 + 260 | `xplant`, `extra` | Som E0246, men begge medlemmene har `extra`. | 0,496 / ikke registrert |
| E0266 | LightGBM |  | 288 | `lpz`, `constr2`, `pk` | Beste enkeltmodell med LightGBM. Bare én modell, så notebooken er den enkleste av de nye. | 0,508 (5 perm.) |
| E0246 | Blanding, 2 LightGBM | E0242 + E0241 | 260 + 243 | `xplant`, `extra` | Uten `lpz`, `constr2` og `pk`, og notebooken er kjørt to ganger med samme resultat. Den tryggeste av de nye. | 0,496 (3 perm.) / 0,518 |
| E0250 | Totrinns XGBoost |  | 260 | `xplant`, `extra` | E0234 med de nye gruppene. | Ikke registrert |
| E0264 | Blanding, 2 LightGBM | E0242 + E0233 | 260 + 198 | `xplant`, `extra` bare i det ene medlemmet | Medlemmene ser ulike features, noe som gir høy holdout. | 0,496 / ikke registrert |
| E0226 | Blanding, 2 LightGBM | E0222 + E0223 | 198 + 198 | `lpt`, `milpq`: tunneltap og konvekse PQ-kurver | E0224 med bedre fysikk. Tidsgrense på 60 s per case, så resultatet avhenger av maskinen. | 0,521 / 0,476 |
| E0235 | Blanding, 2 LightGBM | E0232 + E0233 | 198 + 198 | `lpt`, `milpqn` | E0226 uten tidsgrense, så resultatet ikke avhenger av maskinens fart. | Ikke registrert |
| E0234 | Totrinns XGBoost |  | 198 | `lpt`, `milpqn`: MILP uten tidsgrense | Første XGBoost på MILP. Stage 1 er LightGBM, stage 2 er XGBoost. Bare én modell, altså ingen blanding. | Ikke registrert |
| E0224 | Blanding, 2 LightGBM | E0219 + E0220 | 198 + 198 | `lpl`, `milpl`: falltap per startet enhet, og MILP-planen som features | Første MILP. Tidsgrense på 60 s per case, så resultatet avhenger av maskinen. | 0,512 / 0,483 |
| E0221 | Blanding, 2 LightGBM | E0213 + E0214 | 193 + 193 | `lpv`: LP der vann forbi en stasjon koster vannverdien det hopper over | LP-en alene gikk fra 0,900 til 0,958. Den beste modellen uten MILP, og derfor mye raskere enn modellene med MILP. | Ikke registrert |
| E0210b | Blanding, 2 LightGBM + nevralt nett | 0,8 E0147 + 0,2 E0203 | 193 + 193 + 193 | `lpm`, nett på sekvens per enhet | Som E0210 med dobbel vekt på nettet. Trenger GPU. | Nettet: se E0212 |
| E0212 | Blanding, 2 LightGBM + nevralt nett | 0,9 E0147 + 0,1 E0204 | 193 + 193 + 193 | `lpm`, større nett med 1 seed | Dagens `Short_notebook_2.ipynb`. Rask, og nettet tar omtrent 10 minutter på GPU. | Nett E0202, over år: 0,532 / 0,511 / 0,608 |
| E0210 | Blanding, 2 LightGBM + nevralt nett | 0,9 E0147 + 0,1 E0203 | 193 + 193 + 193 | `lpm`, nett på sekvens per enhet | Første blanding med nett, 3 seeds. Trenger GPU. | Nettet: se E0212 |
| E0147 | Blanding, 2 LightGBM | E0140 + E0141 | 193 + 193 | `lpm`: marginen fra LP av hele vassdraget | Første LP, med et stort hopp på dev (+0,0037). Rask notebook med god tidsmargin. | 0,544 / 0,477 |
| E0151 | Blanding, 2 XGBoost | E0149 + E0150 | 193 + 193 | `lpm` | XGBoost-utgaven av E0147. | 0,529 / 0,487 |
| E0133 | Blanding, 2 LightGBM | E0103 + E0132 | 177 + 177 | Totrinns der hver enhet ser ukenivået til alle 14 enheter | Det totrinnsoppsettet alle senere modeller bruker. | 0,536 / 0,494 |
| E0088 | Blanding, 2 LightGBM | E0070 + E0087 | 177 + 177 | Totrinns: ukenivå per enhet (`level_z`, `level_u0..13`) | Første totrinnsmodell: spår først hvor mye hver enhet kjører i uken. | E0087: 0,479 |
| E0108 | Blanding, 2 LightGBM | E0103 + E0106 | 177 + 177 | Totrinns | Begge medlemmene med sterkere regularisering. | 0,536 / 0,466 |
| E0070 | LightGBM |  | 177 | `sys_econ_hv`, `vol_all`, `inflow_all`, `price_shape` | Alle gruppene med små gevinster samlet, 900 runder. | 0,541 |
| E0085 | LightGBM |  | 177 | Samme som E0070 | E0070 med læringsrate 0,025 og 1800 runder. | 0,538 |
| E0103 | LightGBM |  | 177 | Samme som E0070 | E0070 med sterkere regularisering: `min_data_in_leaf` 2000 og `lambda_l2` 10. Dette er grunnoppsettet alle senere LightGBM-er bruker. | 0,536 |
| E0072 | XGBoost |  | 177 | Samme som E0070 | XGBoost på E0070-featurene, eta 0,1 og 400 runder. Veldig rask. | 0,532 |
| E0081 | XGBoost |  | 177 | Samme som E0070 | E0072 med eta 0,05 og 800 runder. | 0,521 |
| E0046 | LightGBM |  | 122 | `mix`, `mix_econ`, `sys`, `sys_econ` | Første modell over VT1. Marginer mot terskler som blander to vannverdier, for eksempel Totak og Vinjevatn. Ingen LP. | 0,491 |

Shuffle-testen trener på permuterte etiketter og skal gi rundt 0,5. En verdi nær 0,5 tyder på at modellen ikke lekker informasjon. Der flere tall står, er rekkefølgen den samme som medlemmene. Tallene fra E0242 og nyere er permutert over alle år. De eldre er permutert innen hvert år, og da kan verdien ligge noe over 0,5 fordi modellen fortsatt ser hvor mye enhetene kjører hvert år.

### Feature-gruppene

| Gruppe | Antall | Innhold |
|---|---|---|
| `base`, `wv_all`, `econ`, `constraints` | I de 177 | Enhet, time, dag, pris, pris minus vannverdi, løpende marginer mot startkost, minste vannføring og volum |
| `mix`, `mix_econ`, `sys`, `sys_econ`, `sys_econ_hv` | I de 177 | Marginer mot terskler som blander to vannverdier |
| `vol_all`, `inflow_all`, `price_shape` | I de 177 | Startvolum, ukens tilsig, formen på priskurven |
| `lpm` | 16 | LP av hele vassdraget: effektiv margin, effekt, skyggepris-delen av marginen og `econ` over marginen |
| `lpv` | 16 | Som `lpm`, men vann forbi en stasjon koster vannverdien det hopper over |
| `lpl`, `milpl` | 21 | LP og MILP med falltap per startet enhet. MILP-planen blir features |
| `lpt`, `milpq`, `milpqn` | 21 | Også tunneltap og konvekse PQ-kurver. `milpqn` er uten tidsgrense på MILP |
| `xplant` | 45 | Hva LP og MILP gjør i hver av de 9 stasjonene, på alle rader |
| `extra` | 17 | Prisstatistikk for uken og 14 dager før, fall og elvekraftandel per enhet |
| `lpz`, `constr2`, `pk` | 28 | Timevis vannverdi fra LP-marginen og rangen i uken, egen luke og avstand til minstevolum, andel av uken over vannverdien |

## 5. Hva Spearman betyr

Spearman måler om to filer rangerer alle cellene i samme rekkefølge. 1,0 betyr nøyaktig samme rekkefølge. Kaggle bruker AUC, og AUC avhenger bare av rekkefølgen, så høy Spearman betyr nesten samme score.

Her sammenligner vi filen fra notebooken med filen vi sendte inn fra pipelinen. Tallet er nyttig som kontroll på om notebooken gir samme prediksjon, men det er ikke kravet i oppgaven. Kravet handler om scoren. Så langt har selv de laveste verdiene gitt nesten samme public:

| Modell | Spearman | Endring i public |
|---|---|---|
| E0270 | 0,99857 | +0,00002 |
| E0266 | 0,99902 | −0,00002 |
| E0272 | 0,99937 | 0,00000 |
| E0226 | 0,99939 | −0,00003 |
| E0274 | 0,99941 | +0,00003 |
| E0276 | 0,99944 | 0,00000 |
| E0273 | 0,99945 | 0,00000 |
| E0224 | 0,99947 | −0,00002 |
| E0221 | 0,99949 | +0,00003 |
| E0277 | 0,99950 | 0,00000 |
| E0275 | 0,99956 | 0,00000 |

Alle andre notebook-filer har Spearman over 0,9999 og har gitt samme public der de er sendt inn.

«Største forskjell» viser hvor mye én enkelt celle flyttet seg. Den sier lite om scoren.

## 6. Viktig for valget

### Reglene

- Vi velger 2 prediksjoner, og den beste av dem på private gir poengene.
- «At least one of the two short notebooks should repeat your best Kaggle score.» Foreleseren har bekreftet på e-post at «best» er den beste av de to vi velger, målt på private. Det er altså den sterkeste av de to som må kunne reproduseres, og ligger de nær hverandre, må begge kunne det.
- «A small difference (not affecting your ranking against VTs) is acceptable. Otherwise, we will run your notebook again and pick the best score among our multiple runs for grading.»
- Maks 12 timer på en vanlig PC med 4 kjerner og 32 GB. Én GPU er lov, men «don't expect a high-end GPU».
- Hyperparametere og vekter må forklares i rapporten. Blanding er lov. Fristen er 8. november kl. 22:00.

### Dette skiller modellene

- **Poengene kommer fra hvor mange VT-er vi slår.** Slår vi alle 10 på private, får vi 100 basispoeng. På public ligger toppmodellene 0,0058 over VT1, mens forskjellen mellom E0276 og E0246 er 0,0002. Så lenge marginen holder på private, gir den forskjellen ingen ekstra poeng. Robusthet er derfor viktigere enn de siste desimalene.
- **Velg notebookens egen fil på Kaggle.** Da sammenlignes foreleserens kjøring med en fil notebooken faktisk laget.
- **GPU.** E0276, E0277, E0212, E0210 og E0210b trenger GPU. Vi har kjørt på A100 og H100, og foreleseren kan ha en annen. De to fulle kjøringene av E0276 gikk på to ulike H100-noder og ga nøyaktig samme fil. Prøvekjøringen av E0277 på H100 avvek mer (0,044) enn E0276 på A100 (0,003), men årsaken er ikke sjekket. Den andre notebooken bør derfor gå uten GPU.
- **Tid.** De nye modellene bruker 8,0–10,0 timer på en nyere node, og mest av det er MILP. E0276 og E0277 brukte 9,3–9,5 timer med GPU. **På den gamle noden gikk E0272 over 12 timer (835 min, 13,9 t)**, slik E0235 og E0246 gjorde før (13,1 og 13,7 t). Alle modellene med MILP er derfor over 12 timer på en treg maskin. E0221 og eldre modeller har god margin.
- **Minne.** E0272, E0275 og E0270 har XGBoost og topper på 31,8–32,6 GB, som er 29,6–30,3 GiB. E0276 lå på 30,9 GB i begge kjøringene. Det er under 32 GiB, men nær grensen, og en PC bruker også minne til annet. E0273 (22,2 GB), E0274 (21,6 GB), E0277 (22,5 GB) og E0266 (16,2 GB) ligger lavt. Toppen kommer når XGBoost bygger dataene sine.
- **Tidsgrense på MILP.** E0224 og E0226 har 60 s per case, så resultatet endrer seg med maskinens fart. Alle modeller fra E0234 og utover er uten tidsgrense.
- **Uforklart avvik.** Alle modellene med `lpz`, `constr2` og `pk` (E0266, E0270, E0272, E0273, E0274, E0275, E0276, E0277) gir ikke samme fil som pipelinen. Det gjelder også E0266 alene, som bare er én LightGBM. E0221 avviker også (0,99949). E0246, E0250, E0264 og E0265 gir samme fil. Prøvekjøringer med lagret LP og MILP treffer 1,0 for alle, også E0266. LP og MILP fra notebooken er like lagret LP og MILP med 5 desimaler for alle 3647 caser. Årsaken er derfor trolig svært små tallforskjeller som `lpz`-featurene forsterker, men det er ikke bekreftet. Alle disse notebook-filene er sendt inn, og public er lik innenfor 0,00003. Effekten på private kan vi ikke måle.
- **Nettet er under kravet.** Det gir +0,00013 på dev mot kravet på +0,0002, men er positivt i alle år og på holdout. Dette er godkjent av oss.

### Robusthetstest

Fremover betyr at modellen bare trener på tidligere år. Det ligner mest på situasjonen på private. Snittet går over 2019–2022. Vektet 2024 er valideringscaser vektet slik at pris, tilsig, volum og vannverdier ligner 2024.

| Modell | Fremover 2019 | Fremover 2020 | Snitt 4 år, vanlig | Snitt 4 år, fremover | Vektet 2024 |
|---|---|---|---|---|---|
| E0276 | 0,99452 | 0,99204 | 0,99402 | **0,99396** | 0,99447 |
| E0277 | 0,99452 | 0,99194 | 0,99400 | 0,99393 | 0,99446 |
| E0272 | 0,99447 | 0,99186 | 0,99390 | 0,99383 | 0,99430 |
| E0275 | 0,99449 | 0,99185 | 0,99389 | 0,99382 | 0,99431 |
| E0273 | 0,99448 | 0,99176 | 0,99388 | 0,99380 | 0,99428 |
| E0274 | 0,99447 | 0,99166 | 0,99388 | 0,99377 | 0,99429 |
| E0266 | 0,99442 | 0,99162 | 0,99385 | 0,99376 | 0,99420 |
| E0270 | 0,99438 | 0,99170 | 0,99371 | 0,99366 | 0,99421 |
| E0265 | 0,99443 | 0,99123 | 0,99371 | 0,99361 | 0,99420 |
| E0246 | 0,99440 | 0,99116 | 0,99372 | 0,99359 | 0,99418 |
| E0250 | 0,99428 | 0,99149 | 0,99358 | 0,99356 | 0,99414 |

### Par

Siden den beste av to teller, bør de to være ulike. Parene under er målt med fremover-testen.

| Par | Forventet maks, fremover | Nummer to vinner i |
|---|---|---|
| E0276 + E0266 | 0,99385 | 10 % |
| E0276 + E0277 | 0,99385 | 30 % |
| E0276 + E0272 | 0,99384 | 10 % |
| E0276 + E0246 | 0,99384 | 4 % |
| E0276 + E0265 | 0,99384 | 4 % |
| E0272 + E0246 | 0,99371 | 8 % |

Parene skiller seg med høyst 0,00001, så tallene avgjør ikke valget av nummer to. E0246 er valgt fordi den er uten `lpz`, `constr2` og `pk`, og fordi notebooken er kjørt to ganger med samme resultat. E0265 er like god, men er bare kjørt én gang.

Uenighet på testdata (Spearman 2023 / 2024): E0266 mot E0270 0,9914 / 0,9945. E0246 mot E0270 0,9937 / 0,9948. E0246 mot E0266 0,9974 / 0,9974.

### Prøvekjøringer med lagret LP og MILP

| Notebook | Node | Tid | Toppminne | Spearman mot Kaggle-fil | Største forskjell |
|---|---|---|---|---|---|
| E0276 | A100 | 159 min | 30,3 GiB | 0,9999998 | 0,0030 |
| E0277 | H100 | 146 min | 20,9 GiB | 0,999989 | 0,0442 |
| E0275 | pec6520 | 158 min | 28,7 GiB | 1,0 | 0,0022 |
| E0272 | pec6520 | 109 min | 29,9 GiB | 1,0 | 0,0032 |
| E0270, i verifiseringsmiljøet | pec6520 | 56 min | 29,2 GB | 0,9999996 | 0,0000 |
| E0266 | pec6520 | 64 min | 15,0 GB | 0,9999998 | 0,0063 |
| E0274 | pec6520 | 120 min | 20,9 GB | 1,0 | 0,0034 |
| E0264 | pec6520 | 108 min | 17,5 GB | 1,0 | 0,0020 |
| E0250 | pec6520 | 51 min | 26,5 GB | 0,9999997 | 0,0000 |

Tiden for LP og MILP kommer i tillegg, omtrent 6–7 timer på 4 kjerner.

## 7. Ikke med her

Under VT1 på public, og derfor ikke tatt med: E0001 (0,95059), E0012 (0,98767) og E0018 (0,98822). E0135, E0037 og E0211 har notebook eller blanding, men er aldri sendt inn.
