"""Bilingual glossary mined from the parallel corpus.

Input model comes from wordalign.build(): phrase counts over stemmed tokens.
Output: data/glossary.tsv, data/glossary_reverse.tsv, data/glossary_examples.jsonl
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpus import DATA
from wordalign import build

RU_STOP = {
    "в", "на", "с", "по", "для", "при", "к", "от", "до", "из", "о", "об",
    "и", "или", "а", "но", "что", "как", "это", "этот", "эта", "эти", "тот",
    "также", "так", "же", "ли", "не", "ни", "бы", "был", "была", "были",
    "быть", "является", "являются", "может", "могут", "должен", "который",
    "которая", "которые", "которых", "котором", "которой", "где", "когда",
    "если", "чтобы", "чем", "тем", "его", "ее", "их", "свой", "своих",
    "своей", "этом", "этого", "этой", "все", "всех", "всем", "уже", "еще",
    "только", "между", "через", "после", "перед", "под", "над", "за", "без",
    "около", "более", "менее", "очень", "весьма", "данных", "данные",
    "данный", "данного", "таким", "образом", "например", "однако",
    "поэтому", "причем", "т.е", "т.д", "т.п", "др", "т.к", "было", "были",
    "будет", "которые", "которая", "который", "также", "того", "чтобы",
}
EN_STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by",
    "from", "and", "or", "but", "as", "is", "are", "was", "were", "be",
    "been", "being", "this", "these", "those", "that", "which", "who",
    "whom", "whose", "it", "its", "their", "they", "we", "our", "us",
    "has", "have", "had", "can", "may", "could", "should", "would",
    "will", "shall", "not", "no", "than", "then", "thus", "also", "both",
    "such", "all", "any", "some", "more", "most", "less", "least", "very",
    "into", "within", "without", "between", "under", "over", "per", "via",
}
BAD_START_RU = RU_STOP
BAD_END_RU = {"в", "на", "с", "по", "для", "при", "к", "от", "до", "из",
              "и", "или", "а", "но", "что", "как", "это", "же", "ли", "не"}
BAD_START_EN = EN_STOP
BAD_END_EN = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "with",
              "by", "from", "and", "or", "as", "that", "this", "than", "per",
              "was", "were", "is", "are", "be"}

NUM_RE = re.compile(r"^[\d.,\-–—]+$")
URLISH = re.compile(r"https?|www\.|doi\.org|\bdoi\b|@|issn", re.I)


CITATION_JUNK = re.compile(r"\bet\b.*\bal\b|\bal\b.*\bet\b", re.I)


def is_content_phrase(ru: str, en: str) -> bool:
    if URLISH.search(ru) or URLISH.search(en):
        return False
    if CITATION_JUNK.search(ru) or CITATION_JUNK.search(en):
        return False
    if re.search(r"\d", ru) or re.search(r"\d", en):
        return False
    if len(ru.split()) == 1 and len(ru) <= 3:
        return False
    rw, ew = ru.split(), en.split()
    if not rw or not ew or len(rw) > 4 or len(ew) > 4:
        return False
    if all(NUM_RE.fullmatch(w) for w in rw) or all(NUM_RE.fullmatch(w) for w in ew):
        return False
    if rw[0] in BAD_START_RU or rw[-1] in BAD_END_RU:
        return False
    if ew[0] in BAD_START_EN or ew[-1] in BAD_END_EN:
        return False
    if not any(len(w) >= 4 and w not in RU_STOP for w in rw):
        return False
    if not any(len(w) >= 4 and w not in EN_STOP for w in ew):
        return False
    if "".join(rw).isdigit() or "".join(ew).isdigit():
        return False
    return True


def confidence_grade(count: int, p: float, df: int) -> str:
    if count >= 5 and p >= 0.70 and df >= 2:
        return "A"
    if count >= 3 and p >= 0.50:
        return "B"
    return "C"


def doc_frequencies(pairs: list[dict]) -> dict[str, str]:
    by_pid: dict[str, str] = defaultdict(str)
    for p in pairs:
        by_pid[p["pid"]] += " " + p["ru"].lower()
    return by_pid


def mine(model: dict, pairs: list[dict]) -> list[dict]:
    top = model["top"]
    pid_texts = list(doc_frequencies(pairs).items())

    def docfreq(phrase: str) -> int:
        return sum(1 for _, txt in pid_texts if phrase in txt)

    rows: list[dict] = []
    for (fp, ep), c in model["counts"].items():
        if c < 2:
            continue
        ru = " ".join(top["ru"][w] for w in fp)
        en = " ".join(top["en"][x] for x in ep)
        p = c / model["fcounts"][fp]
        if p < 0.35 or not is_content_phrase(ru, en):
            continue
        df = docfreq(ru)
        grade = confidence_grade(c, p, df)
        if grade == "C" and c < 3:
            continue
        rows.append({"ru": ru, "en": en, "count": c, "score": round(p, 3),
                     "df": df, "grade": grade})

    # single words from the association lexicon
    for (w, x), c in model["assoc"].cfe.items():
        if c < 4:
            continue
        d = model["assoc"].dice(w, x)
        if d < 0.30:
            continue
        ru, en = top["ru"].get(w, w), top["en"].get(x, x)
        if " " in ru or " " in en or ru in RU_STOP or en in EN_STOP:
            continue
        if re.search(r"\d", ru) or re.search(r"\d", en):
            continue
        if len(ru) < 4 or len(en) < 4:
            continue
        if not re.search(r"[а-яё]", ru) or not re.search(r"[a-z]", en):
            continue
        if URLISH.search(ru) or URLISH.search(en):
            continue
        df = docfreq(ru)
        grade = confidence_grade(c, d, df)
        if grade == "C" and c < 5:
            continue
        rows.append({"ru": ru, "en": en, "count": c, "score": round(d, 3),
                     "df": df, "grade": grade})

    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["ru"], r["en"])
        cur = best.get(key)
        if cur is None or (r["count"], r["score"]) > (cur["count"], cur["score"]):
            best[key] = r
    rows = list(best.values())
    # merge morphological duplicates: same English, one Russian being a prefix
    # of the other (Snowball stems "почв" and "почвен" both mean "soil")
    rows.sort(key=lambda r: (-r["count"], -r["score"]))
    kept: list[dict] = []
    by_en: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        dup = False
        for prev in by_en[r["en"]]:
            a, b = prev, r["ru"]
            if len(a) >= 4 and len(b) >= 4 and (b.startswith(a) or a.startswith(b)):
                dup = True
                break
        if not dup:
            by_en[r["en"]].append(r["ru"])
            kept.append(r)
    kept.sort(key=lambda r: (-r["count"], -r["score"]))
    return kept


def write(rows: list[dict], pairs: list[dict], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    examples = {}
    for r in rows:
        for p in pairs:
            if r["ru"] in p["ru"].lower():
                examples[r["ru"]] = (p["ru"][:400], p["en"][:400], p["section"])
                r["section"] = p["section"]
                break

    with (data_dir / "glossary.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["ru", "en", "count", "score", "df", "grade", "section"])
        for r in rows:
            w.writerow([r["ru"], r["en"], r["count"], r["score"], r["df"],
                        r["grade"], r.get("section", "")])

    rev: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        rev[r["en"]].append(r)
    with (data_dir / "glossary_reverse.tsv").open("w", encoding="utf-8",
                                                 newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["en", "ru", "count", "score", "grade"])
        for en in sorted(rev):
            for r in sorted(rev[en], key=lambda x: -x["count"]):
                w.writerow([en, r["ru"], r["count"], r["score"], r["grade"]])

    with (data_dir / "glossary_examples.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            ex = examples.get(r["ru"])
            fh.write(json.dumps({
                "ru": r["ru"], "en": r["en"], "grade": r["grade"],
                "ru_example": ex[0] if ex else "",
                "en_example": ex[1] if ex else "",
                "section": ex[2] if ex else "",
            }, ensure_ascii=False) + "\n")


def main() -> int:
    pairs = [json.loads(l) for l in (DATA / "pairs.jsonl").open(encoding="utf-8")]
    model = build(pairs)
    rows = mine(model, pairs)
    write(rows, pairs, DATA)
    print(f"glossary: {len(rows)} entries "
          f"(A={sum(r['grade'] == 'A' for r in rows)}, "
          f"B={sum(r['grade'] == 'B' for r in rows)}, "
          f"C={sum(r['grade'] == 'C' for r in rows)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
