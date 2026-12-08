"""Compare numbers between a Russian source and its English translation.

Numbers are translation-invariant: every value in the body of the original must
appear in the translation and vice versa.  Differences in the reference list
(years, DOIs, page numbers) are expected and reported separately.

Usage:
    python3 src/check_numbers.py статья_ru.md перевод_en.md
Exit code 0 — body numbers match, 1 — they differ.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from corpus import load_markdown

NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text: str) -> Counter:
    return Counter(n.replace(",", ".") for n in NUM.findall(text))


def cyr_share(text: str) -> float:
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return cyr / (cyr + lat) if (cyr + lat) else 0.0


def split_references(text: str) -> tuple[str, str]:
    m = re.search(r"\n#{0,3}\s*(REFERENCES|СПИСОК ЛИТЕРАТУРЫ)\b", text, re.I)
    if not m:
        return text, ""
    return text[:m.start()], text[m.start():]


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ru_path, en_path = Path(sys.argv[1]), Path(sys.argv[2])

    art = load_markdown(ru_path, "ru")
    # The Russian PDFs often carry an English abstract at the end and a © line
    # in the footer: neither is translated, so neither is compared.
    body_sections = {"abstract", "keywords", "intro", "methods", "results",
                     "discussion", "conclusion", "funding", "ethics",
                     "conflict"}
    ru_blocks = [b.text for b in art.blocks
                 if b.kind in ("para", "table", "caption")
                 and b.section in body_sections
                 and cyr_share(b.text) >= 0.3
                 and "©" not in b.text]
    ru = " ".join(ru_blocks)
    en_full = en_path.read_text(encoding="utf-8")
    en, en_refs = split_references(en_full)
    m = re.search(r"\*{0,2}Abstract\*{0,2}", en)
    if m:
        en = en[m.start():]

    ru_n, en_n = numbers(ru), numbers(en)
    # Compare the *set* of values: a translation may repeat or omit a mention,
    # but every value of the original must occur somewhere.  Multiplicity is
    # reported for information only.
    ru_set, en_set = set(ru_n), set(en_n)
    only_ru = ru_set - en_set
    only_en = en_set - ru_set

    print(f"source: {ru_path.name}  translation: {en_path.name}")
    print(f"  numbers in body: source {sum(ru_n.values())}, "
          f"translation {sum(en_n.values())}")
    if not only_ru and not only_en:
        print("  body numbers: MATCH")
    else:
        if only_ru:
            print("  values missing in translation:", sorted(only_ru))
        if only_en:
            print("  values only in translation:", sorted(only_en))
    if en_refs:
        ref_n = numbers(en_refs)
        print(f"  reference-list numbers: {sum(ref_n.values())} "
              "(not compared)")
    for label, diff, blocks in (("missing", only_ru, ru_blocks),
                                ("extra", only_en, [en])):
        for num in sorted(diff)[:3]:
            for b in blocks:
                if num in numbers(b):
                    print(f"  context [{label} {num}]: {b[:110]}")
                    break
    ok = not only_ru and not only_en
    print("RESULT:", "OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
