"""Build report/Report.pdf with the NTNU LaTeX template (report/latex) from report/Report.md.

    python tools/build_report_latex.py

The Markdown is the single source of the text: this script fills the same placeholders as build_report_pdf.py
({{runs}}, {{n_experiments}}), converts the Markdown to LaTeX (report/latex/Sections/body.tex), runs pdflatex twice in
report/latex and moves main.pdf to report/Report.pdf. Figures are read from report/figures (redraw them with
build_report_pdf.py --only-figures).
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mistune

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_report_pdf import runs_table, FIG, OUT  # noqa: E402

TEX = OUT / "latex"
UNICODE = {"\u00b3": r"\textsuperscript{3}", "\u00d7": r"$\times$", "\u2212": r"$-$", "\u2192": r"$\rightarrow$",
           "\u00b1": r"$\pm$", "\u2248": r"$\approx$", "\u2265": r"$\geq$", "\u2264": r"$\leq$"}
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def esc(s):
    out = "".join(SPECIAL.get(c, c) for c in s)
    for k, v in UNICODE.items():
        out = out.replace(k, v)
    return out


def text(s):
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    s = esc(s).replace(r"\`\`", "``")
    # figure references, written as FIGREF<name>FIGEND before the Markdown is parsed
    return re.sub(r"FIGREF([\w\\-]+?)FIGEND", lambda m: r"\autoref{fig:" + m.group(1).replace("\\_", "_") + "}", s)


def inline(tokens):
    out = []
    for t in tokens:
        k = t["type"]
        if k == "text":
            out.append(text(t["raw"]))
        elif k == "codespan":
            out.append(r"\texttt{" + esc(t["raw"]).replace(r"\_", r"\_\allowbreak{}") + "}")
        elif k == "strong":
            out.append(r"\textbf{" + inline(t["children"]) + "}")
        elif k == "emphasis":
            out.append(r"\emph{" + inline(t["children"]) + "}")
        elif k == "link":
            out.append(r"\href{" + t["attrs"]["url"].replace("%", r"\%").replace("#", r"\#") + "}{" + inline(t["children"]) + "}")
        elif k in ("softbreak",):
            out.append(" ")
        elif k == "linebreak":
            out.append(r"\\ ")
        elif k == "strikethrough":
            out.append(inline(t["children"]))
        elif k == "inline_html":
            continue
        else:
            raise ValueError(f"inline token {k}")
    return "".join(out)


def plain(tokens):
    return "".join(t.get("raw", "") if "children" not in t else plain(t["children"]) for t in tokens)


def figure(img):
    name = Path(img["attrs"]["url"]).stem
    alt = inline(img["children"])
    first = re.split(r"(?<=\.)\s", plain(img["children"]), maxsplit=1)[0].rstrip(".")
    return ("\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=\\textwidth]{{../figures/{name}.png}}\n"
            f"\\caption[{text(first)}]{{{alt}}}\n\\label{{fig:{name}}}\n\\end{{figure}}\n")


def table(t):
    head = [inline(c["children"]) for c in t["children"][0]["children"]]
    rows = [[inline(c["children"]) for c in r["children"]] for r in t["children"][1]["children"]]
    width = [max(len(plain(c["children"])) for c in col) for col in zip(t["children"][0]["children"],
                                                                         *[r["children"] for r in t["children"][1]["children"]])]
    wide = sum(width) > 80
    spec = "".join("Y" if wide and w > 22 else "l" for w in width)
    if wide and "Y" not in spec:
        spec = spec[:-1] + "Y"
    env = "xltabular" if wide else "tabular"
    lines = [r"\begin{center}\small", rf"\begin{{{env}}}{{\textwidth}}{{{spec}}}" if wide else rf"\begin{{{env}}}{{{spec}}}",
             r"\toprule", " & ".join(r"\textbf{" + h + "}" if h else "" for h in head) + r" \\", r"\midrule"]
    if wide:
        lines += [r"\endhead"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", rf"\end{{{env}}}", r"\end{center}"]
    return "\n".join(lines) + "\n"


def block(tokens, front=False):
    out = []
    for t in tokens:
        k = t["type"]
        if k in ("blank_line", "block_html", "thematic_break"):
            continue
        if k == "heading":
            title = plain(t["children"]).lstrip("!").strip()
            lvl = t["attrs"]["level"]
            if lvl == 1:
                continue
            title = re.sub(r"^\d+(\.\d+)*\.?\s+", "", title)
            cmd = {2: "section", 3: "subsection", 4: "subsubsection"}[lvl]
            star = "*" if front or lvl == 4 else ""
            out.append(f"\\{cmd}{star}{{{text(title)}}}\n")
            if front and lvl <= 3:
                out.append(f"\\addcontentsline{{toc}}{{{cmd}}}{{{text(title)}}}\n")
        elif k == "paragraph":
            ch = [c for c in t["children"] if c["type"] != "softbreak"]
            if len(ch) == 1 and ch[0]["type"] == "image":
                out.append(figure(ch[0]))
            else:
                out.append(inline(t["children"]) + "\n")
        elif k == "table":
            out.append(table(t))
        elif k == "list":
            env = "enumerate" if t["attrs"]["ordered"] else "itemize"
            items = []
            for it in t["children"]:
                body = []
                for c in it["children"]:
                    body.append(inline(c["children"]) if c["type"] in ("block_text", "paragraph") else block([c]))
                items.append(r"\item " + "\n".join(body))
            out.append(f"\\begin{{{env}}}\n" + "\n".join(items) + f"\n\\end{{{env}}}\n")
        elif k == "block_quote":
            out.append("\\begin{quote}\n" + block(t["children"]) + "\\end{quote}\n")
        else:
            raise ValueError(f"block token {k}")
    return "\n".join(out)


def main():
    md_text = (OUT / "Report.md").read_text(encoding="utf8")
    md_text = md_text.replace("{{runs}}", runs_table())
    stats = json.loads((FIG / "stats.json").read_text(encoding="utf8"))
    md_text = md_text.replace("{{n_experiments}}", str(stats["n_experiments"]))
    md_text = re.sub(r"\[\[fig:([\w-]+)\]\]", r"FIGREF\1FIGEND", md_text)
    assert "{{" not in md_text, "unfilled placeholder in Report.md"
    # the part before section 1 (summary, terms) is unnumbered front matter; the title block goes to title.tex
    head, body = md_text.split("\n## 1.", 1)
    head = head.split('<div class="box">', 1)[1]
    head = re.sub(r'<div class="toc">.*?</div>', "", head, flags=re.S)
    parse = mistune.create_markdown(renderer=None, plugins=["table", "strikethrough"])
    front = "\\section*{Summary of the project}\n\\addcontentsline{toc}{section}{Summary of the project}\n" + block(parse(head), front=True)
    (TEX / "Sections").mkdir(exist_ok=True)
    (TEX / "Sections" / "front.tex").write_text(front, encoding="utf8")
    (TEX / "Sections" / "body.tex").write_text(block(parse("## 1." + body)), encoding="utf8")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=TEX,
                           capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit("pdflatex failed")
    warn = [ln for ln in r.stdout.splitlines() if "undefined" in ln.lower() or "Overfull" in ln]
    print("\n".join(warn[:20]))
    shutil.move(TEX / "main.pdf", OUT / "Report.pdf")  # one PDF only
    print("wrote", OUT / "Report.pdf")


if __name__ == "__main__":
    main()
