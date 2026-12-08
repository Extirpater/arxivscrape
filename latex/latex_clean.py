#!/usr/bin/env python3
"""RedPajama/LLaMA-style arXiv LaTeX cleaner, CPU only.

For each paper directory: find the main .tex file, inline \\input/\\include, drop comments,
drop the preamble (keep from the abstract or first section), drop the bibliography and
anything after \\end{document}, and expand zero-argument user macros.

Usage: python3 latex/latex_clean.py <src_root> <out_dir> [--repeat N]
"""
import os
import re
import sys
import time

COMMENT = re.compile(r"(?<!\\)%.*")
INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
START = re.compile(r"\\begin\{abstract\}|\\section\*?\{|\\chapter\*?\{")
BIB = re.compile(r"\\begin\{thebibliography\}|\\bibliography\{|\\printbibliography|\\end\{document\}")
NEWCMD = re.compile(r"\\(?:re)?newcommand\*?\{?\\([A-Za-z]+)\}?\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
DEF = re.compile(r"\\def\\([A-Za-z]+)\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
MACRO_USE = re.compile(r"\\([A-Za-z]+)(?![A-Za-z])")


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def find_main(d):
    texs = [os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs if f.endswith(".tex")]
    mains = [t for t in texs if "\\documentclass" in read(t)]
    pool = mains or texs
    return max(pool, key=os.path.getsize) if pool else None


def inline_inputs(text, base, depth=0):
    if depth > 5:
        return text

    def repl(m):
        name = m.group(1).strip()
        for cand in (name, name + ".tex"):
            p = os.path.normpath(os.path.join(base, cand))
            if p.startswith(os.path.normpath(base)) and os.path.isfile(p):
                return inline_inputs(COMMENT.sub("", read(p)), base, depth + 1)
        return ""

    return INPUT.sub(repl, text)


def clean_paper(d):
    main = find_main(d)
    if not main:
        return None
    text = COMMENT.sub("", read(main))
    text = inline_inputs(text, os.path.dirname(main))
    macros = {m.group(1): m.group(2) for m in NEWCMD.finditer(text)}
    for m in DEF.finditer(text):
        macros.setdefault(m.group(1), m.group(2))
    s = START.search(text)
    if not s:
        return None
    body = text[s.start():]
    b = BIB.search(body)
    if b:
        body = body[:b.start()]
    if macros:
        for _ in range(2):
            body = MACRO_USE.sub(lambda m: macros.get(m.group(1), m.group(0)), body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body


def main():
    src, out = sys.argv[1], sys.argv[2]
    repeat = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 1
    os.makedirs(out, exist_ok=True)
    papers = sorted(os.listdir(src))
    t0 = time.time()
    ok = chars = 0
    for _ in range(repeat):
        for p in papers:
            body = clean_paper(os.path.join(src, p))
            if body:
                ok += 1
                chars += len(body)
                with open(os.path.join(out, p + ".tex.txt"), "w", encoding="utf-8") as f:
                    f.write(body)
    dt = time.time() - t0
    n = len(papers) * repeat
    print(f"{ok}/{n} papers cleaned in {dt:.2f}s on 1 core = {n/dt:.0f} papers/s/core; "
          f"avg {chars/max(ok,1)/1000:.0f}k chars/paper")


if __name__ == "__main__":
    main()
