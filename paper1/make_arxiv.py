#!/usr/bin/env python3
"""Build the local manuscript and package its arXiv files in publish/."""
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLISH = ROOT / "publish"
PAPERS = ['paper1_dynamics']
TYPEOUT = r"\typeout{get arXiv to do 4 passes: Label(s) may have changed. Rerun}"
JOURNAL_WORDS = re.compile(r"submitted to|under review|under peer review|preprint submitted|accepted (at|in|to)",
                           re.IGNORECASE)


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def strip_comments(text):
    """Remove LaTeX comments.

    A line that is only a comment is dropped. On a line with content before the comment, the comment
    text is removed but the '%' is kept, since a trailing '%' suppresses the end-of-line space and
    removing it could change the output. An escaped \\% is not a comment. Runs of blank lines are
    collapsed to one, so dropped comment blocks leave no gaps (a blank line is still a paragraph break).
    """
    out = []
    in_verbatim = False
    for line in text.split("\n"):
        if re.search(r"\\begin\{(verbatim|lstlisting|comment)\}", line):
            in_verbatim = True
        if in_verbatim:
            out.append(line)
            if re.search(r"\\end\{(verbatim|lstlisting|comment)\}", line):
                in_verbatim = False
            continue
        m = re.search(r"(?<!\\)(?:\\\\)*%", line)
        if m is None:
            out.append(line.rstrip())
            continue
        pos = m.end() - 1                      # index of the '%' itself
        prefix = line[:pos]
        if prefix.strip() == "":
            continue                           # whole-line comment: drop it
        out.append(prefix + "%")
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def run(cmd, cwd, env=None):
    return subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)


def build(paper):
    print(f"=== {paper}")
    src = ROOT / f"{paper}.tex"
    stage = PUBLISH / paper
    tarball = PUBLISH / f"{paper}.tar"

    if not src.is_file():
        fail(f"Missing local manuscript {src}. The public repository excludes TeX sources.")
    # Step 1: fresh staging folder.
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    tex = strip_comments(src.read_text())

    if r"\bibliography{" not in tex or r"\end{document}" not in tex:
        fail(f"{paper}: incomplete manuscript")

    # Step 3: plain article class, no journal or review text.
    if not re.search(r"\\documentclass(\[[^]]*\])?\{article\}", tex):
        print("  warning: not the article class; check the style files for journal text by hand")
    if JOURNAL_WORDS.search(strip_comments(tex)):
        fail(f"{paper}: journal/review text found: {JOURNAL_WORDS.search(tex).group(0)!r}")

    # Step 4: flatten the data files and rewrite their paths.
    # Expand the table directory macros before flattening the paths.
    for macro, folder in re.findall(r"\\def\\(\w+)\{(paper\d_data)/\}", tex):
        tex = tex.replace("\\def\\" + macro + "{" + folder + "/}", "")
        tex = re.sub(r"\\" + macro + r"\b *", folder + "/", tex)
    data_refs = sorted(set(re.findall(r"(paper\d_data)/([\w.-]+\.(?:dat|tex))\b", tex)))
    for folder, name in data_refs:
        src_data = ROOT / folder / name
        dest = stage / name
        if not src_data.is_file() or dest.exists():
            fail(f"{paper}: missing or duplicate file {folder}/{name}")
        if name.endswith(".tex"):
            dest.write_text(strip_comments(src_data.read_text()))
        else:
            shutil.copy2(src_data, dest)
        tex = tex.replace(f"{folder}/{name}", name)
    if re.search(r"\{paper\d_data/", tex):
        fail(f"{paper}: a data path was not rewritten")
    if re.search(r"\\includegraphics", tex):
        fail(f"{paper}: \\includegraphics found; add the image files to this script")

    # Step 5 (copy only what is needed): the bibliography files, for the bibtex run only.
    bibs = re.search(r"\\bibliography\{([^}]*)\}", tex).group(1).split(",")
    for b in bibs:
        b = b.strip()
        shutil.copy2(ROOT / f"{b}.bib", stage / f"{b}.bib")


    # Step 7: make arXiv run pdflatex enough times.
    if TYPEOUT not in tex[tex.find(r"\end{document}"):]:
        tex = tex.rstrip("\n") + "\n" + TYPEOUT + "\n"
    (stage / f"{paper}.tex").write_text(tex)

    leftover = [w for w in ("TODO", "FIXME", "XXX") if w in tex]
    if leftover:
        print(f"  warning: {', '.join(leftover)} still in the text after removing comments")

    # Step 8: compile and check the log.
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{paper}.tex"]
    r = run(latex, stage)
    if r.returncode != 0:
        fail(f"{paper}: first pdflatex run failed; see {stage / (paper + '.log')}")
    r = run(["bibtex", paper], stage)
    if r.returncode != 0 or re.search(r"^(Warning|I couldn't|I found no)", r.stdout, re.M):
        fail(f"{paper}: bibtex problem:\n{r.stdout}")
    for _ in range(3):
        r = run(latex, stage)
        if r.returncode != 0:
            fail(f"{paper}: pdflatex failed; see {stage / (paper + '.log')}")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    for suffix in (".log", ".blg"):
        shutil.copy2(stage / (paper + suffix), logs)
    log = (stage / f"{paper}.log").read_text(errors="replace")
    problems = [l for l in log.splitlines()
                if l.startswith("!") or "undefined" in l.lower() or "Overfull" in l]
    if problems:
        fail(f"{paper}: problems in the log:\n  " + "\n  ".join(problems[:20]))
    pages = re.search(r"Output written on .*\((\d+) pages", log)
    print(f"  compiled cleanly ({pages.group(1) if pages else '?'} pages)")

    # Step 9: keep the .bbl (and the PDF, outside the staging folder, for checking).
    shutil.copy2(stage / f"{paper}.pdf", PUBLISH / f"{paper}_check.pdf")
    keep = {f"{paper}.tex", f"{paper}.bbl"} | {name for _, name in data_refs}
    # Step 10: delete the .bib files (they are not in `keep`), and everything else generated.
    for f in stage.iterdir():
        if f.name not in keep:
            if f.is_dir():
                shutil.rmtree(f)
            else:
                f.unlink()
    hidden = [f.name for f in stage.iterdir() if f.name.startswith(".")]
    if hidden:
        fail(f"{paper}: hidden files in the staging folder: {hidden}")

    # Step 11: the tarball (files at its top level, as with `tar -cvvf ax.tar *`).
    if tarball.exists():
        tarball.unlink()
    with tarfile.open(tarball, "w", format=tarfile.USTAR_FORMAT) as t:
        for f in sorted(stage.iterdir()):
            t.add(f, arcname=f.name)
    print(f"  {tarball.relative_to(ROOT)}: {len(keep)} files")
    for f in sorted(stage.iterdir()):
        print(f"    {f.name}")


def main():
    for tool in ("pdflatex", "bibtex"):
        if shutil.which(tool) is None:
            fail(f"{tool} not found")
    papers = sys.argv[1:] or PAPERS
    for p in papers:
        if p not in PAPERS:
            fail(f"unknown paper {p}; choose from {PAPERS}")
        build(p)


if __name__ == "__main__":
    main()
