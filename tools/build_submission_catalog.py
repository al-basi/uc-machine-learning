"""Write kaggle-submissions-notebook/: one notebook for every model submitted to Kaggle above VT1 on the public leaderboard, and
OVERSIKT.md with the scores, the runs and what matters for the selection. Reads metrics.json, verify*.json,
SUBMISSIONS.md and experiments/idun_nodes.csv. Only the markdown placeholders of a notebook are filled in, the code is copied as it is.

    python tools/build_submission_catalog.py
"""
import csv
import glob
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
OUT = ROOT / "kaggle-submissions-notebook"
VT1 = 0.99040
UPDATED = "2026-11-06 14:30"

# Blends with a network are not in metrics.json with the same keys, so their scores are written here
FIXED_SCORES = {"E0210": dict(y=(0.99039, 0.98584, 0.99027), dev=0.98883, holdout=0.99025),
                "E0210b": dict(y=(0.99041, 0.98622, 0.98999), dev=0.98887, holdout=0.99028),
                "E0212": dict(y=(0.99035, 0.98594, 0.99036), dev=0.98889, holdout=0.99030)}
MEMBERS = {"E0210": ["E0140", "E0141", "E0203"], "E0210b": ["E0140", "E0141", "E0203"], "E0212": ["E0140", "E0141", "E0204"]}
# verify_a.json of these two was compared with E0226 by mistake; the numbers against the own Kaggle file are in SUBMISSIONS.md
OWN_REFERENCE = {"E0234": (0.9999999, 0.000001), "E0235": (0.99999994, 0.005)}
# Notebook runs without a verify file
MANUAL_RUNS = {"E0212": [dict(run="", wall_min=114, peak_ram_gb=15.8, spearman=0.99998, max_abs_diff=None, machine="IDUN A100 + 4 CPU / 32 GB")]}
NOT_DONE = {}
STILL_RUNNING = {}
DIFFERS = {"E0221", "E0266", "E0270", "E0272", "E0273", "E0274", "E0275", "E0276", "E0277"}
# The network on the GPU is not bit-exact, the rest of the blend is
GPU_NOISE = {"E0210", "E0210b"}
TIME_LIMIT = {"E0224", "E0226"}
NEEDS_GPU = {"E0210", "E0210b", "E0212", "E0276", "E0277"}
LIMIT_MIN = 720
LIMIT_GB = 32 * 2**30 / 1e9

MODELS = {
    "E0046": dict(kind="LightGBM", members="", features="122", special="`mix`, `mix_econ`, `sys`, `sys_econ`",
                  unique="Første modell over VT1. Marginer mot terskler som blander to vannverdier, for eksempel Totak og Vinjevatn. Ingen LP.", shuffle="0,491"),
    "E0070": dict(kind="LightGBM", members="", features="177", special="`sys_econ_hv`, `vol_all`, `inflow_all`, `price_shape`",
                  unique="Alle gruppene med små gevinster samlet, 900 runder.", shuffle="0,541"),
    "E0072": dict(kind="XGBoost", members="", features="177", special="Samme som E0070",
                  unique="XGBoost på E0070-featurene, eta 0,1 og 400 runder. Veldig rask.", shuffle="0,532"),
    "E0081": dict(kind="XGBoost", members="", features="177", special="Samme som E0070",
                  unique="E0072 med eta 0,05 og 800 runder.", shuffle="0,521"),
    "E0085": dict(kind="LightGBM", members="", features="177", special="Samme som E0070",
                  unique="E0070 med læringsrate 0,025 og 1800 runder.", shuffle="0,538"),
    "E0088": dict(kind="Blanding, 2 LightGBM", members="E0070 + E0087", features="177 + 177", special="Totrinns: ukenivå per enhet (`level_z`, `level_u0..13`)",
                  unique="Første totrinnsmodell: spår først hvor mye hver enhet kjører i uken.", shuffle="E0087: 0,479"),
    "E0103": dict(kind="LightGBM", members="", features="177", special="Samme som E0070",
                  unique="E0070 med sterkere regularisering: `min_data_in_leaf` 2000 og `lambda_l2` 10. Dette er grunnoppsettet alle senere LightGBM-er bruker.", shuffle="0,536"),
    "E0108": dict(kind="Blanding, 2 LightGBM", members="E0103 + E0106", features="177 + 177", special="Totrinns",
                  unique="Begge medlemmene med sterkere regularisering.", shuffle="0,536 / 0,466"),
    "E0133": dict(kind="Blanding, 2 LightGBM", members="E0103 + E0132", features="177 + 177", special="Totrinns der hver enhet ser ukenivået til alle 14 enheter",
                  unique="Det totrinnsoppsettet alle senere modeller bruker.", shuffle="0,536 / 0,494"),
    "E0147": dict(kind="Blanding, 2 LightGBM", members="E0140 + E0141", features="193 + 193", special="`lpm`: marginen fra LP av hele vassdraget",
                  unique="Første LP, med et stort hopp på dev (+0,0037). Rask notebook med god tidsmargin.", shuffle="0,544 / 0,477"),
    "E0151": dict(kind="Blanding, 2 XGBoost", members="E0149 + E0150", features="193 + 193", special="`lpm`",
                  unique="XGBoost-utgaven av E0147.", shuffle="0,529 / 0,487"),
    "E0210": dict(kind="Blanding, 2 LightGBM + nevralt nett", members="0,9 E0147 + 0,1 E0203", features="193 + 193 + 193", special="`lpm`, nett på sekvens per enhet",
                  unique="Første blanding med nett, 3 seeds. Trenger GPU.", shuffle="Nettet: se E0212"),
    "E0210b": dict(kind="Blanding, 2 LightGBM + nevralt nett", members="0,8 E0147 + 0,2 E0203", features="193 + 193 + 193", special="`lpm`, nett på sekvens per enhet",
                   unique="Som E0210 med dobbel vekt på nettet. Trenger GPU.", shuffle="Nettet: se E0212"),
    "E0212": dict(kind="Blanding, 2 LightGBM + nevralt nett", members="0,9 E0147 + 0,1 E0204", features="193 + 193 + 193", special="`lpm`, større nett med 1 seed",
                  unique="Dagens `Short_notebook_2.ipynb`. Rask, og nettet tar omtrent 10 minutter på GPU.", shuffle="Nett E0202, over år: 0,532 / 0,511 / 0,608"),
    "E0221": dict(kind="Blanding, 2 LightGBM", members="E0213 + E0214", features="193 + 193", special="`lpv`: LP der vann forbi en stasjon koster vannverdien det hopper over",
                  unique="LP-en alene gikk fra 0,900 til 0,958. Den beste modellen uten MILP, og derfor mye raskere enn modellene med MILP.", shuffle="Ikke registrert"),
    "E0224": dict(kind="Blanding, 2 LightGBM", members="E0219 + E0220", features="198 + 198", special="`lpl`, `milpl`: falltap per startet enhet, og MILP-planen som features",
                  unique="Første MILP. Tidsgrense på 60 s per case, så resultatet avhenger av maskinen.", shuffle="0,512 / 0,483"),
    "E0226": dict(kind="Blanding, 2 LightGBM", members="E0222 + E0223", features="198 + 198", special="`lpt`, `milpq`: tunneltap og konvekse PQ-kurver",
                  unique="E0224 med bedre fysikk. Tidsgrense på 60 s per case, så resultatet avhenger av maskinen.", shuffle="0,521 / 0,476"),
    "E0234": dict(kind="Totrinns XGBoost", members="", features="198", special="`lpt`, `milpqn`: MILP uten tidsgrense",
                  unique="Første XGBoost på MILP. Stage 1 er LightGBM, stage 2 er XGBoost. Bare én modell, altså ingen blanding.", shuffle="Ikke registrert"),
    "E0235": dict(kind="Blanding, 2 LightGBM", members="E0232 + E0233", features="198 + 198", special="`lpt`, `milpqn`",
                  unique="E0226 uten tidsgrense, så resultatet ikke avhenger av maskinens fart.", shuffle="Ikke registrert"),
    "E0246": dict(kind="Blanding, 2 LightGBM", members="E0242 + E0241", features="260 + 243", special="`xplant`, `extra`",
                  unique="Uten `lpz`, `constr2` og `pk`, og notebooken er kjørt to ganger med samme resultat. Den tryggeste av de nye.", shuffle="0,496 (3 perm.) / 0,518"),
    "E0250": dict(kind="Totrinns XGBoost", members="", features="260", special="`xplant`, `extra`",
                  unique="E0234 med de nye gruppene.", shuffle="Ikke registrert"),
    "E0264": dict(kind="Blanding, 2 LightGBM", members="E0242 + E0233", features="260 + 198", special="`xplant`, `extra` bare i det ene medlemmet",
                  unique="Medlemmene ser ulike features, noe som gir høy holdout.", shuffle="0,496 / ikke registrert"),
    "E0265": dict(kind="Blanding, 2 LightGBM", members="E0242 + E0244", features="260 + 260", special="`xplant`, `extra`",
                  unique="Som E0246, men begge medlemmene har `extra`.", shuffle="0,496 / ikke registrert"),
    "E0266": dict(kind="LightGBM", members="", features="288", special="`lpz`, `constr2`, `pk`",
                  unique="Beste enkeltmodell med LightGBM. Bare én modell, så notebooken er den enkleste av de nye.", shuffle="0,508 (5 perm.)"),
    "E0270": dict(kind="Totrinns XGBoost", members="", features="288", special="`lpz`, `constr2`, `pk`",
                  unique="Høyest public av enkeltmodellene. Gir mangfold mot LightGBM.", shuffle="0,488 (3 perm.)"),
    "E0272": dict(kind="Blanding, LightGBM + totrinns XGBoost", members="E0266 + E0270", features="288 + 288", special="`lpz`, `constr2`, `pk`",
                  unique="Best i fremover-testen uten nett. Mangfold fra to biblioteker. Høyt minne.", shuffle="0,508 / 0,488"),
    "E0273": dict(kind="Blanding, LightGBM + totrinns LightGBM", members="E0266 + E0268", features="288 + 288", special="`lpz`, `constr2`, `pk`",
                  unique="Samme nivå som E0272 uten XGBoost, og derfor mye lavere minne.", shuffle="0,508 / 0,501 (1 perm.)"),
    "E0274": dict(kind="Blanding, LightGBM + totrinns LightGBM", members="E0266 + E0267", features="288 + 271", special="`lpz`, `constr2`, `pk`, totrinnsmodellen uten `extra`",
                  unique="Som E0273, men medlemmene ser litt ulike features.", shuffle="0,508 / ikke registrert"),
    "E0275": dict(kind="Blanding, LightGBM + totrinns LightGBM + totrinns XGBoost", members="E0266 + E0268 + E0270", features="288 + 288 + 288", special="`lpz`, `constr2`, `pk`",
                  unique="Tre medlemmer. Høyest public av notebookene som er ferdige. Tredje medlem gir ingenting på dev. Høyt minne.", shuffle="0,508 / 0,501 / 0,488"),
    "E0276": dict(kind="Blanding, LightGBM + totrinns XGBoost + nevralt nett", members="0,45 E0266 + 0,45 E0270 + 0,1 E0247", features="288 + 288 + 198", special="`lpz`, `constr2`, `pk`, nett på sekvens per enhet",
                  unique="Høyest på dev og public, og nesten høyest på holdout. Nettet er under kravet vårt (dev +0,00013), men godkjent av oss. Trenger GPU og har høyt minne.", shuffle="0,508 / 0,488 / E0247 ikke testet"),
    "E0277": dict(kind="Blanding, LightGBM + totrinns LightGBM + nevralt nett", members="0,45 E0266 + 0,45 E0268 + 0,1 E0247", features="288 + 288 + 198", special="`lpz`, `constr2`, `pk`, nett på sekvens per enhet",
                  unique="Nesten lik E0276, best holdout, uten XGBoost og derfor lavt minne (22,5 GB i full kjøring). Trenger GPU.", shuffle="0,508 / 0,501 / E0247 ikke testet"),
}


def comma(x, n=5):
    return "" if x is None else f"{x:.{n}f}".replace(".", ",")


def exp_dir(exp):
    return Path(glob.glob(str(EXP / (exp.rstrip("b") + "_*")))[0])


def metrics(exp):
    p = exp_dir(exp) / "metrics.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def scores(exp):
    if exp in FIXED_SCORES:
        return FIXED_SCORES[exp]
    m = metrics(exp)
    y = [m["folds"][k].get("fixed", m["folds"][k].get("plain_avg", m["folds"][k].get("auc_seed_avg_pred"))) for k in ("2019", "2020", "2021")]
    return dict(y=tuple(y), dev=sum(y) / 3, holdout=m.get("holdout_2022"))


def public_scores():
    pub = {}
    for line in (EXP / "SUBMISSIONS.md").read_text(encoding="utf8").splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) < 8 or not c[2].startswith("E0"):
            continue
        exp, note = c[2].split()[0], c[7].lower()
        from_nb = "notebook" in c[2] or note.startswith("output of")
        d = pub.setdefault(exp, {})
        d.setdefault("nb" if from_nb else "file", float(c[6]))
    return pub


def runs(exp):
    if exp in MANUAL_RUNS:
        return MANUAL_RUNS[exp]
    out = []
    want = {"E0210": "verify_w10.json", "E0210b": "verify_w20.json"}.get(exp)
    for f in sorted(glob.glob(str(exp_dir(exp) / "verify*.json"))):
        if want and Path(f).name != want:
            continue
        v = json.loads(Path(f).read_text(encoding="utf8"))
        if v.get("wall_min") is None:
            continue
        v["run"] = Path(f).stem.replace("verify", "").strip("_")
        if exp in OWN_REFERENCE:
            v["spearman"], v["max_abs_diff"] = OWN_REFERENCE[exp]
        out.append(v)
    return out


NODES = {r["node"]: r["features"] for r in csv.DictReader(open(EXP / "idun_nodes.csv", encoding="utf8"))}


def node_type(name):
    tags = NODES.get(name, "").split(",")
    for t in ("a100", "h100", "pec6520", "pec6420", "per670", "pe630", "p100", "v100"):
        if t in tags:
            return {"a100": "A100", "h100": "H100", "pe630": "pe630, gammel"}.get(t, t)
    return "ukjent"


def machine(v):
    if "machine" not in v:
        return ""
    m = re.search(r"(idun-\d+-\d+)", v["machine"])
    if not m:
        return v["machine"]
    t = node_type(m.group(1))
    return f"{m.group(1)} ({t}), 4 CPU / 32 GB" + (" + GPU" if t in ("A100", "H100") else "")


def trained_on(exp):
    todo = list(MEMBERS.get(exp, metrics(exp).get("members", [])) or [exp])
    found = set()
    while todo:
        e = todo.pop()
        m = metrics(e)
        if m.get("members"):
            todo += m["members"]
            continue
        hw = str(m.get("hardware", ""))
        cpu = re.search(r"(\d+) cpus", hw)
        node = re.search(r"(idun-\d+-\d+)", hw)
        text = f"{cpu.group(1)} CPU" if cpu else "?"
        if "device" in hw and node:
            text = f"GPU ({node_type(node.group(1))})"
        found.add(text)
    return ", ".join(sorted(found))


# The notebooks up to E0151 still have the empty header from before the team was filled in
TODO_HEADER = (r"\*\*TODO \(Alper\): fill in before hand-in\*\*\n- Full names: `TODO <full names>`\n"
               r"- Student IDs \(from student card\): `TODO <student IDs>`\n- Kaggle team name: `TODO \[<group nr>\] <team name>`\n")
TEAM_HEADER = ("Kaggle team name: [52] The Kirks\n\n| Name | Student ID |\n|---|---|\n| Alper Yarenbasi | 132483 |\n"
               "| Larry Cheng | 139284 |\n| Magnus Weedon-fekjaer | 159534 |\n")


def fill_placeholders(exp, nb, rs):
    values = {"PUBLIC_E0234": "0.99598", "PUBLIC_E0235": "0.99599", "CV_E0234": "0.99367"}

    def fill(m):
        kind, e = m.group(1), m.group(2)
        k = m.group(0)
        if k in values:
            return values[k]
        rr = runs(e)
        if not rr:
            return "(not measured yet)"
        return f"{rr[0]['wall_min'] / 60:.1f} hours" if kind == "RUNTIME" else f"{rr[0]['peak_ram_gb']:.1f} GB"

    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            text = re.sub(r"(RUNTIME|MEMORY|PUBLIC|CV)_(E\d+b?)", fill, "".join(c["source"])).replace("REPEATED", "")
            c["source"] = re.sub(TODO_HEADER, TEAM_HEADER, text).splitlines(keepends=True)
    return nb


def copy_notebooks():
    names = {}
    for exp in MODELS:
        d = exp_dir(exp)
        src = {"E0210": d / "Short_notebook_w10.ipynb", "E0210b": d / "Short_notebook_w20.ipynb", "E0212": ROOT / "Short_notebook_2.ipynb"}.get(exp, d / "Short_notebook.ipynb")
        tail = d.name.split("_", 1)[1] + {"E0210": "_w10", "E0210b": "_w20"}.get(exp, "")
        name = f"{exp}_{tail}.ipynb"
        nb = json.loads(src.read_text(encoding="utf8"))
        code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
        nb = fill_placeholders(exp, nb, runs(exp))
        assert code == [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
        (OUT / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        names[exp] = name
    shutil.copy(ROOT / "requirements.txt", OUT / "requirements.txt")
    return names


def run_cell(rs, f):
    return "<br>".join(f(r) for r in rs)


def wall_text(r):
    w = r["wall_min"]
    return f"{w:.0f} min ({w / 60:.1f} t)".replace(".", ",") + (", **over 12 t**" if w > 720 else "")


def status(exp, rs, pub):
    if exp in NOT_DONE and not rs:
        return "Ikke ferdig. " + NOT_DONE[exp]
    parts = []
    if exp in TIME_LIMIT:
        parts.append("Avhenger av maskinens fart: MILP har tidsgrense")
    elif exp in DIFFERS:
        if pub.get(exp, {}).get("nb") is not None:
            parts.append("Filen avviker fra Kaggle-filen, men public er lik innenfor 0,00003. Årsak ikke funnet")
        else:
            parts.append("Filen avviker fra Kaggle-filen. Public for notebook-filen er ikke målt. Årsak ikke funnet")
    elif exp in GPU_NOISE:
        parts.append("Nesten lik Kaggle-filen. Nettet på GPU gir små forskjeller")
    else:
        parts.append("Gir samme resultat som Kaggle-filen")
    if len(rs) > 1:
        parts.append("Kjøring a og b er like" if len({r.get("sha256") for r in rs}) == 1 else "Kjøring a og b er ulike")
    if exp in STILL_RUNNING:
        parts.append(STILL_RUNNING[exp])
    return ". ".join(parts)


def deliverable(exp, pub):
    """Can the notebook be handed in: it ran on 4 CPU / 32 GB within 12 h and 32 GiB, and its file keeps the ranking against the VTs."""
    rs = runs(exp)
    if not rs:
        return "Nei, ikke kjørt"
    nb = pub.get(exp, {}).get("nb")
    sp = min(r.get("spearman") or 0 for r in rs)
    if nb is None and sp < 0.9999:
        return "Ukjent, notebook-filen er ikke sendt inn"
    if (nb if nb is not None else max(pub.get(exp, {}).values(), default=0)) <= VT1:
        return "Nei, under VT1"
    fast = [r for r in rs if "pe630" not in machine(r)]
    if not fast or min(r["wall_min"] for r in fast) > LIMIT_MIN:
        return "Nei, over 12 t"
    if max(r["peak_ram_gb"] for r in rs) > LIMIT_GB:
        return "Nei, over 32 GiB minne"
    notes = []
    if nb is None:
        notes.append("public ikke målt, men Spearman ≥ 0,9999")
    if exp in NEEDS_GPU:
        notes.append("trenger GPU")
    if any(r["wall_min"] > LIMIT_MIN for r in rs):
        notes.append("over 12 t på gammel node")
    if max(r["peak_ram_gb"] for r in rs) > 32:
        notes.append("over 32 GB, men under 32 GiB")
    if exp in TIME_LIMIT:
        notes.append("MILP-tidsgrense")
    return "**Ja**" + (", " + ", ".join(notes) if notes else "")


def write_md(names):
    pub = public_scores()
    best = lambda e: max(pub.get(e, {}).values(), default=0)
    order = sorted(MODELS, key=lambda e: (-best(e), e))
    L = []
    add = L.append
    add(f"""# Kaggle-innsendinger over VT1

Sist oppdatert {UPDATED}. VT1 har 0,99040 på public. Dette gjelder {len(MODELS)} modeller, og hver har en notebook i denne mappen. Notebookene er laget av `tools/build_short_notebooks.py`, og denne filen av `tools/build_submission_catalog.py`.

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
|---|---|---|---|---|---|---|---|---|---|""")
    for e in order:
        s = scores(e)
        p = pub.get(e, {})
        add(f"| {e} | {comma(s['y'][0])} | {comma(s['y'][1])} | {comma(s['y'][2])} | **{comma(s['dev'])}** | {comma(s['holdout'])} | {comma(p.get('file')) or 'Ikke sendt inn'} | {comma(p.get('nb')) or 'Ikke sendt inn'} | +{comma(best(e) - VT1, 4)} | {deliverable(e, pub)} |")
    add("""
## 3. Notebook, maskinvare og tid

Tid og minne er målt på hele notebooken med nettverket blokkert. Minnet er i GB (10^9), så 32,6 GB er 30,3 GiB. Kaggle-filen er laget i pipelinen, som regel med flere CPU-er enn notebooken. Node-typene: pec6520 er nyere, pe630 er den gamle og tregeste.

| Modell | Notebook | Kaggle-fil trent på | Notebook kjørt på | Tid | Minne | Spearman mot Kaggle-fil | Største forskjell | Status |
|---|---|---|---|---|---|---|---|---|""")
    for e in order:
        rs = runs(e)
        cell = lambda f: run_cell(rs, f) if rs else ""
        spearman = lambda r: comma(r["spearman"], 7) if r.get("spearman") is not None else ""
        diff = lambda r: comma(r["max_abs_diff"], 4) if r.get("max_abs_diff") is not None else ""
        add(f"| {e} | `{names[e]}` | {trained_on(e)} | {cell(machine)} | {cell(wall_text)} | {cell(lambda r: comma(r['peak_ram_gb'], 1) + ' GB')} | {cell(spearman)} | {cell(diff)} | {status(e, rs, pub)} |")
    add("""
## 4. Modeller og features

Alle bruker 3 seeds per medlem, bortsett fra nettet i E0212. Antall features er per medlem. Et totrinnsmedlem får i tillegg 15 features fra stage 1 i stage 2.

| Modell | Type | Medlemmer | Antall features | Spesielle features | Hva gjør den unik | Shuffle-test |
|---|---|---|---|---|---|---|""")
    for e in order:
        m = MODELS[e]
        add(f"| {e} | {m['kind']} | {m['members']} | {m['features']} | {m['special']} | {m['unique']} | {m['shuffle']} |")
    add("""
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
""")
    (OUT / "OVERSIKT.md").write_text("\n".join(L), encoding="utf8")


def main():
    OUT.mkdir(exist_ok=True)
    names = copy_notebooks()
    write_md(names)
    pub = public_scores()
    below = [e for e in MODELS if max(pub.get(e, {}).values(), default=0) <= VT1]
    missing = [e for e, d in pub.items() if max(d.values()) > VT1 and e not in MODELS]
    print("notebooks", len(names), "below VT1", below, "submitted but missing here", missing)


if __name__ == "__main__":
    main()
