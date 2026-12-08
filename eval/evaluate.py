#!/usr/bin/env python3
"""Evaluate OCR output against pdftotext and the papers' own LaTeX source.

Usage: python3 eval/evaluate.py <sample_dir> <ocr_out_dir>
<sample_dir> (made by select_sample.py / fetch_sources.py and pdftotext) holds:
  sample.jsonl, pages.txt, out_pdftotext/<vid>.txt, src/<vid>/*.tex (LaTeX ground truth, subset)
<ocr_out_dir> (made by ocr/run.sh) holds <vid>.md, <vid>.pages.json, run_stats.shard*.json.
Only papers the OCR run attempted are scored. Writes metrics.json into <ocr_out_dir>.
"""
import difflib
import glob
import json
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

P = sys.argv[1]
OCR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(P, "out_paddle")
WORD = re.compile(r"[A-Za-z]{3,}")


# ---------------------------------------------------------------- LaTeX source helpers

def read_tex(vid):
    files = sorted(glob.glob(os.path.join(P, "src", vid, "**", "*.tex"), recursive=True))
    texts = []
    for fn in files:
        try:
            texts.append(open(fn, encoding="utf-8", errors="ignore").read())
        except OSError:
            pass
    tex = "\n".join(texts)
    tex = re.sub(r"(?<!\\)%.*", "", tex)  # comments
    return tex


def simple_macros(tex):
    """Zero-argument \\newcommand / \\def macros -> {name: body}."""
    macros = {}
    for m in re.finditer(r"\\(?:re)?newcommand\*?\{?\\([A-Za-z]+)\}?\s*\{((?:[^{}]|\{[^{}]*\})*)\}", tex):
        macros[m.group(1)] = m.group(2)
    for m in re.finditer(r"\\def\\([A-Za-z]+)\s*\{((?:[^{}]|\{[^{}]*\})*)\}", tex):
        macros.setdefault(m.group(1), m.group(2))
    return macros


def expand(s, macros, rounds=3):
    for _ in range(rounds):
        new = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda m: macros.get(m.group(1), m.group(0)), s)
        if new == s:
            break
        s = new
    return s


DISPLAY_ENVS = r"equation|align|gather|multline|eqnarray|displaymath|flalign"


def tex_display_math(tex):
    body = tex.split("\\begin{document}", 1)[-1]
    out = []
    for m in re.finditer(r"\\begin\{(" + DISPLAY_ENVS + r")\*?\}(.*?)\\end\{\1\*?\}", body, re.S):
        out.append(m.group(2))
    out += re.findall(r"\\\[(.*?)\\\]", body, re.S)
    out += re.findall(r"(?<!\$)\$\$(?!\$)(.*?)(?<!\$)\$\$(?!\$)", body, re.S)
    # adjacent inline maths ($a$$b$) in tables can masquerade as $$...$$
    return [e for e in out if "$" not in e and "\\multicolumn" not in e and "\\hline" not in e]


def tex_plain_words(tex):
    body = tex.split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    body = re.split(r"\\begin\{thebibliography\}|\\bibliography\{", body)[0]
    body = re.sub(r"\\begin\{(" + DISPLAY_ENVS + r")\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)
    body = re.sub(r"\\\[.*?\\\]|\$\$.*?\$\$|\$[^$]*\$", " ", body, flags=re.S)
    body = re.sub(r"\\(cite[a-z]*|ref|eqref|label|cref|Cref|autoref|url|href|includegraphics|input|include|bibliographystyle|usepackage|documentclass)\*?(\[[^\]]*\])*\{[^}]*\}", " ", body)
    body = re.sub(r"\\[A-Za-z]+\*?", " ", body)  # drop command names, keep their text args
    return Counter(w.lower() for w in WORD.findall(body))


# ---------------------------------------------------------------- normalisation for formula matching

def norm_formula(s):
    s = re.sub(r"\\(label|tag)\{[^}]*\}", "", s)
    s = re.sub(r"\\(nonumber|notag|displaystyle|textstyle|left|right|big|Big|bigg|Bigg)[lr]?(?![A-Za-z])", "", s)
    s = re.sub(r"\\(begin|end)\{(aligned|split|array|cases|gathered)\}(\{[^}]*\})?", "", s)
    s = re.sub(r"\\[,;:! ]|\\q?quad|~|&|\\\\", "", s)
    s = s.replace("\\mathrm", "").replace("\\operatorname", "").replace("\\text", "")
    s = re.sub(r"\s+", "", s)
    s = s.replace("{", "").replace("}", "")
    return s


def md_display_math(md):
    return re.findall(r"\$\$(.*?)\$\$", md, re.S) + re.findall(r"\\\[(.*?)\\\]", md, re.S)


# ---------------------------------------------------------------- page-level health checks

def repetition_loop(text, n=8, thresh=0.3):
    toks = text.split()
    if len(toks) < 60:
        return False
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n))
    return grams.most_common(1)[0][1] * n / len(toks) > thresh


def words(text):
    return Counter(w.lower() for w in WORD.findall(text))


def recall(ref, hyp):
    tot = sum(ref.values())
    return sum((ref & hyp).values()) / tot if tot else None


# ---------------------------------------------------------------- main

def main():
    sample = {json.loads(l)["pdf"][:-4]: json.loads(l) for l in open(os.path.join(P, "sample.jsonl"))}
    pages = {l.split()[0][:-4]: int(l.split()[1]) for l in open(os.path.join(P, "pages.txt"))}
    shard_stats = [json.load(open(f)) for f in glob.glob(os.path.join(OCR, "run_stats*.json"))]
    attempted = {d["vid"] for st_ in shard_stats for d in st_["docs"]}
    attempted |= {f[:-3] for f in os.listdir(OCR) if f.endswith(".md")}
    wall = max((st_["wall_seconds"] for st_ in shard_stats), default=None)  # shards run in parallel
    rows = []
    for vid, meta in sample.items():
        if vid not in attempted:
            continue
        md_path = os.path.join(OCR, f"{vid}.md")
        pt_path = os.path.join(P, "out_pdftotext", f"{vid}.txt")
        r = {"vid": vid, "group": meta["group"], "pages": pages.get(vid, 0)}
        if not os.path.exists(md_path):
            r["failed"] = True
            rows.append(r)
            continue
        md = open(md_path, encoding="utf-8").read()
        pt = open(pt_path, encoding="utf-8", errors="ignore").read()
        pj = os.path.join(OCR, f"{vid}.pages.json")
        page_mds = json.load(open(pj)) if os.path.exists(pj) else []
        r.update(
            md_chars=len(md), pt_chars=len(pt),
            empty_pages=sum(1 for p in page_mds if len(p.strip()) < 20),
            loop_pages=sum(1 for p in page_mds if repetition_loop(p)),
            n_display_md=len(md_display_math(md)),
            recall_pdftotext_words_in_md=recall(words(pt), words(md)),
        )
        tex = read_tex(vid) if os.path.isdir(os.path.join(P, "src", vid)) else ""
        if tex:
            src_words = tex_plain_words(tex)
            r["src_word_recall_md"] = recall(src_words, words(md))
            r["src_word_recall_pt"] = recall(src_words, words(pt))
            macros = simple_macros(tex)
            src_eqs = [norm_formula(expand(e, macros)) for e in tex_display_math(tex)]
            src_eqs = [e for e in src_eqs if len(e) >= 8]
            md_eqs = [norm_formula(e) for e in md_display_math(md)]
            if src_eqs and md_eqs:
                best = []
                for e in src_eqs:
                    sm = difflib.SequenceMatcher(None, e, autojunk=False)
                    b = 0.0
                    for o in md_eqs:
                        sm.set_seq2(o)
                        if sm.real_quick_ratio() > b and sm.quick_ratio() > b:
                            b = max(b, sm.ratio())
                    best.append(b)
                r["n_src_eqs"] = len(src_eqs)
                r["eq_sim_mean"] = st.mean(best)
                r["eq_match_ge_0.8"] = sum(b >= 0.8 for b in best) / len(best)
                r["eq_match_ge_0.6"] = sum(b >= 0.6 for b in best) / len(best)
            elif src_eqs:
                r["n_src_eqs"] = len(src_eqs)
                r["eq_sim_mean"] = 0.0
                r["eq_match_ge_0.8"] = r["eq_match_ge_0.6"] = 0.0
        rows.append(r)

    ok = [r for r in rows if not r.get("failed")]
    total_pages = sum(r["pages"] for r in rows)
    ok_pages = sum(r["pages"] for r in ok)

    def mean(key, rs=ok):
        v = [r[key] for r in rs if r.get(key) is not None]
        return st.mean(v) if v else float("nan")

    by_group = defaultdict(list)
    for r in ok:
        by_group[r["group"]].append(r)

    m = {
        "papers": len(rows), "failed_papers": len(rows) - len(ok),
        "pages": total_pages, "pages_ok": ok_pages,
        "wall_seconds": wall, "pages_per_second": (ok_pages / wall) if wall else None,
        "empty_page_rate": sum(r["empty_pages"] for r in ok) / max(ok_pages, 1),
        "loop_page_rate": sum(r["loop_pages"] for r in ok) / max(ok_pages, 1),
        "chars_per_page_md": sum(r["md_chars"] for r in ok) / max(ok_pages, 1),
        "chars_per_page_pt": sum(r["pt_chars"] for r in ok) / max(ok_pages, 1),
        "recall_pdftotext_words_in_md": mean("recall_pdftotext_words_in_md"),
        "src_papers": sum(1 for r in ok if "src_word_recall_md" in r),
        "src_word_recall_md": mean("src_word_recall_md"),
        "src_word_recall_pt": mean("src_word_recall_pt"),
        "eq_papers": sum(1 for r in ok if "eq_sim_mean" in r),
        "eq_total": sum(r.get("n_src_eqs", 0) for r in ok if "eq_sim_mean" in r),
        "eq_sim_mean": mean("eq_sim_mean"),
        "eq_match_ge_0.8": mean("eq_match_ge_0.8"),
        "eq_match_ge_0.6": mean("eq_match_ge_0.6"),
        "by_group": {
            g: {"papers": len(rs),
                "recall_pdftotext_words_in_md": mean("recall_pdftotext_words_in_md", rs),
                "src_word_recall_md": mean("src_word_recall_md", rs),
                "src_word_recall_pt": mean("src_word_recall_pt", rs),
                "eq_match_ge_0.8": mean("eq_match_ge_0.8", rs),
                "display_eqs_per_paper": mean("n_display_md", rs)}
            for g, rs in sorted(by_group.items())
        },
        "worst_text_recall": sorted(
            [(r["vid"], round(r["recall_pdftotext_words_in_md"], 3)) for r in ok
             if r.get("recall_pdftotext_words_in_md") is not None], key=lambda x: x[1])[:8],
        "worst_eq": sorted(
            [(r["vid"], round(r["eq_sim_mean"], 3), r["n_src_eqs"]) for r in ok if "eq_sim_mean" in r],
            key=lambda x: x[1])[:8],
    }
    json.dump({"summary": m, "papers": rows}, open(os.path.join(OCR, "metrics.json"), "w"), indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
