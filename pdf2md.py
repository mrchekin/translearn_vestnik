#!/usr/bin/env python3
"""Convert every PDF in SRC to Markdown in DST using PyMuPDF (pymupdf4llm).

Usage: python3 pdf2md.py [SRC] [DST] [--force]
Defaults: SRC=rus, DST=rus_comp (relative to this script's folder).
Output file: DST/<pdf stem>.md
"""
import re
import sys
import time
from pathlib import Path

import pymupdf
import pymupdf4llm

# U+FFFD appears where a PDF font maps a glyph to an undefined code point.
# In running Russian text those are almost always combining stress marks
# (e.g. "временны\u0301ми"); drop them only when they sit between letters.
STRESS_MARK = re.compile(r"([А-Яа-яЁёA-Za-z])\ufffd(?=[А-Яа-яЁёA-Za-z])")


def main() -> int:
    argv = sys.argv[1:]
    force = "--force" in argv
    args = [a for a in argv if not a.startswith("--")]
    base = Path(__file__).resolve().parent
    src = Path(args[0]).expanduser().resolve() if args else base / "rus"
    dst = Path(args[1]).expanduser().resolve() if len(args) > 1 else base / "rus_comp"
    dst.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(src.glob("*.pdf"))
    if not pdfs:
        print(f"no *.pdf in {src}")
        return 1

    ok, skipped, failed, empty = [], [], [], []
    t0 = time.time()

    for i, pdf in enumerate(pdfs, 1):
        md_path = dst / (pdf.stem + ".md")
        tag = f"[{i}/{len(pdfs)}] {pdf.name}"

        if md_path.exists() and not force:
            print(f"{tag} -> {md_path.name} exists, skip")
            skipped.append(pdf.name)
            continue

        try:
            doc = pymupdf.open(pdf)
        except Exception as e:
            print(f"{tag} -> NOT A PDF ({type(e).__name__}: {e}), skip")
            skipped.append(pdf.name)
            continue

        if doc.page_count == 0:
            print(f"{tag} -> 0 pages, skip")
            skipped.append(pdf.name)
            doc.close()
            continue

        try:
            md = pymupdf4llm.to_markdown(doc, show_progress=False)
            md, n_fixed = STRESS_MARK.subn(r"\1", md)
        except Exception as e:
            print(f"{tag} -> FAILED: {type(e).__name__}: {e}")
            failed.append(pdf.name)
            doc.close()
            continue

        md_path.write_text(md, encoding="utf-8")
        pages = doc.page_count
        doc.close()
        print(f"{tag} -> {md_path.name} ({pages} p, {len(md)} chars"
              + (f", {n_fixed} stress marks cleaned" if n_fixed else "") + ")")
        ok.append(pdf.name)
        if len(md) < 500:
            empty.append(pdf.name)

    dt = time.time() - t0
    print("\n=== summary ===")
    print(f"converted: {len(ok)} | skipped: {len(skipped)} | failed: {len(failed)} | {dt:.1f}s")
    if skipped:
        print("skipped:", ", ".join(skipped))
    if failed:
        print("failed:", ", ".join(failed))
    if empty:
        print("suspiciously short (<500 chars, possible scan without text layer):")
        print("  " + "\n  ".join(empty))
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
