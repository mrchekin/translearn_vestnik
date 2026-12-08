"""QA linter for English scientific translations produced for the journal.

Checks are derived from the corpus statistics (style_stats.json) and the mined
glossary. Each finding carries a severity, a location and a concrete fix.

Usage:
    python3 src/lint.py manuscript_en.md [--ru manuscript_ru.md] [--json] [--strict]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpus import DATA, glossary_file, load_markdown
from terms import RU_STOP
from wordalign import stem, tokenize

CANON_EN = {
    "INTRODUCTION", "MATERIALS AND METHODS", "RESULTS", "DISCUSSION",
    "CONCLUSIONS", "ACKNOWLEDGMENTS", "FUNDING",
    "ETHICS APPROVAL AND CONSENT TO PARTICIPATE", "CONFLICT OF INTEREST",
    "REFERENCES", "ABSTRACT", "KEYWORDS",
}
CANON_RU_TO_EN = {
    "введение": "INTRODUCTION",
    "материалы и методы": "MATERIALS AND METHODS",
    "объекты и методы": "MATERIALS AND METHODS",
    "результаты": "RESULTS",
    "обсуждение": "DISCUSSION",
    "заключение": "CONCLUSIONS",
    "выводы": "CONCLUSIONS",
    "список литературы": "REFERENCES",
}


class Findings:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, sev: str, check: str, msg: str, line: int | None = None,
            fix: str = "", sample: str = ""):
        self.items.append({"severity": sev, "check": check, "message": msg,
                           "line": line, "fix": fix, "sample": sample[:160]})

    def by_severity(self) -> dict:
        out = defaultdict(list)
        for it in self.items:
            out[it["severity"]].append(it)
        return out


def load_glossary() -> dict[tuple[str, ...], list[dict]]:
    idx: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    path = glossary_file()
    if not path.exists():
        return idx
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["count"] = int(r["count"])
            r["score"] = float(r["score"])
            r["df"] = int(r["df"])
            key = tuple(stem(t, "ru") for t in tokenize(r["ru"]))
            if key:
                idx[key].append(r)
    return idx


def en_contains(en_phrase: str, en_stems: list[str], sent_sets=None) -> bool:
    """Order-tolerant stem match: inflected forms and 'properties of soil'
    still count as a rendering of 'soil properties'."""
    needle = [stem(t, "en") for t in tokenize(en_phrase)]
    if not needle:
        return False
    if len(needle) == 1:
        return needle[0] in en_stems
    if sent_sets is None:
        n = len(needle)
        return any(en_stems[i:i + n] == needle
                   for i in range(len(en_stems) - n + 1))
    return any(set(needle) <= s for s in sent_sets)


def find_glossary_hits(text: str, idx) -> Counter:
    hits = Counter()
    toks = [stem(t, "ru") for t in tokenize(text)]
    for i in range(len(toks)):
        for ln in range(1, 5):
            if i + ln > len(toks):
                break
            key = tuple(toks[i:i + ln])
            if key in idx:
                hits[key] = max(hits[key], 1)
    return hits


LINE_CHECKS = [
    ("decimal_comma", "error",
     r"\b\d+,\d+\b",
     "Запятая в десятичной дроби: используйте точку (1,5 → 1.5).",
     "1.5 / 0.05"),
    ("hyphen_range", "warning",
     r"(?<![\d-])\d{1,4}\s*-\s*\d{1,4}(?![\d-])",
     "Диапазон через дефис: в корпусе только короткое тире (15-20 → 15–20).",
     "15–20"),
    ("figure_ref", "warning",
     r"\bFigure\s+\d",
     "Ссылка на рисунок: в корпусе Fig. (153 против 3).",
     "Fig. 3"),
    ("et_al_no_period", "warning",
     r"\bet al\b(?!\.)",
     "et al. пишется с точкой (586 против 1).",
     "et al."),
    ("data_singular", "error",
     r"\bdata (?:is|was)\b",
     "data — множественное число: data are / data were.",
     "data are"),
    ("in_the_work", "warning",
     r"\bin (?:the )?work\b",
     "Калька «в работе»: используйте in this study.",
     "in this study"),
    ("researches", "error",
     r"\bresearches\b",
     "research — неисчисляемое; используйте studies.",
     "studies"),
    ("according_with", "error",
     r"\baccording with\b",
     "Правильно: in accordance with.",
     "in accordance with"),
    ("unit_slash", "warning",
     r"\b(?:mg|g|kg|dS|cm|mol|mgC|C)/kg\b",
     "Единицы: в корпусе пробел и надстрочная степень: mg kg–1.",
     "mg kg–1"),
    ("space_before_punct", "info",
     r"\S [,.;:!?]",
     "Пробел перед знаком препинания (артефакт конвертации или калька).",
     ""),
    ("double_space", "info",
     r"\S  +\S",
     "Двойной пробел.",
     ""),
    ("ref_double_slash", "warning",
     r"^.*//.*$",
     "Разделитель «//» — русская библиографическая традиция; "
     "в английском списке он не нужен.",
     "Journal Name, 2020, Vol. 1, pp. 1–10."),
]


def check_heading(lines, f: Findings):
    for i, line in enumerate(lines, 1):
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if not m:
            continue
        level, text = len(m.group(1)), m.group(2).strip()
        plain = re.sub(r"[*_]", "", text).strip()
        if not plain or plain.lower() in ("abstract", "keywords"):
            continue
        # converter artefacts: a body sentence promoted to a heading
        if len(plain) > 90 or plain.endswith("."):
            continue
        if level == 1:
            if plain.isupper() and len(plain) > 20:
                f.add("warning", "title_case",
                      "Заголовок статьи — Title Case, не ЗАГЛАВНЫМИ.", i,
                      plain.title(), plain)
            elif plain[:1].isupper() and plain[1:2].islower() and \
                    sum(1 for w in plain.split() if w[:1].isupper()) < 3:
                f.add("warning", "title_case",
                      "Заголовок статьи — Title Case (21/21 в корпусе).", i, "", plain)
            continue
        if plain in CANON_EN:
            continue
        upper_known = plain.upper()
        if upper_known in CANON_EN:
            f.add("error", "heading_case",
                  f"Заголовок «{plain}» принят в написании {upper_known}.",
                  i, upper_known, plain)
            continue
        if level <= 2 and not plain.isupper() and plain[0].isupper() \
                and plain[1:3].islower():
            f.add("warning", "heading_case",
                  f"Основной раздел должен быть ЗАГЛАВНЫМИ: «{plain}».",
                  i, plain.upper(), plain)
        elif level >= 3 and plain.upper() not in CANON_EN and plain.isupper() \
                and len(plain) > 25:
            f.add("info", "heading_case",
                  f"Подраздел обычно Title Case, не ЗАГЛАВНЫМИ: «{plain}».", i, "", plain)


def check_abstract_keywords(lines, f: Findings):
    text = "\n".join(lines)
    if not re.search(r"Abstract", text, re.I):
        f.add("warning", "abstract", "Аннотация не найдена (ожидается **Abstract** —…).")
        return
    m = re.search(r"^\*{0,2}Abstract\*{0,2}[^\n]*", text, re.M)
    head = m.group(0) if m else ""
    if re.match(r"^\*{0,2}Abstract\*{0,2}\s*[—–-]", head.strip()):
        pass
    elif re.match(r"^\*{0,2}Abstract\*{0,2}\s*[:.]", head.strip()):
        f.add("warning", "abstract", "Формат: **Abstract** —текст (тире, не двоеточие).",
              fix="**Abstract** —")
    if re.search(r"\bAbstract\b[^\n]{0,80}\(\s*[A-Z][a-z]+,\s*(19|20)\d\d", text):
        f.add("error", "abstract_citation", "В аннотации нет ссылок на литературу.")
    if not re.search(r"\*{0,2}Keywords\*{0,2}\s*:", text):
        f.add("warning", "keywords", "Ключевые слова: формат **Keywords:** …")


def check_figures(lines, f: Findings):
    """Numbered figure references must have matching captions (and vice versa)."""
    caps, refs = set(), set()
    for line in lines:
        t = line.strip()
        m = re.match(r'^\*{0,2}(?:Fig\.|Figure)\s*(\d+)', t)
        if m:
            caps.add(int(m.group(1)))
        m = re.match(r'^\*{0,2}(?:Table|Tab\.)\s*(\d+)', t)
        for n in re.findall(r'\bFig\.\s*(\d+)', t):
            refs.add(int(n))
    missing = sorted(refs - caps)
    unused = sorted(caps - refs)
    if missing:
        f.add("error", "figure_ref",
              f"Ссылки на рисунки без подписи: Fig. {', '.join(map(str, missing))}.",
              fix="добавить подпись или исправить номер")
    if unused:
        f.add("warning", "figure_ref",
              f"Подписи без ссылок в тексте: Fig. {', '.join(map(str, unused))}.",
              fix="сослаться на рисунок в тексте")


def check_citations(lines, f: Findings):
    text = "\n".join(lines)
    narrative = re.findall(r"\b[A-Z][a-z]+\s+\(\d{4}\)", text)
    parenthetical = re.findall(r"\([^()]{0,120}?(?:19|20)\d\d[a-z]?\)", text)
    if len(narrative) > max(2, len(parenthetical) * 0.3):
        f.add("info", "citation_style",
              f"Нарративных ссылок {len(narrative)} при скобочных {len(parenthetical)}; "
              "в корпусе преобладают скобочные (705 против 18).",
              fix="(Author, 2020)")


def c_strict(row: dict) -> bool:
    """A single-word term worth flagging: long, frequent, unambiguous."""
    return (row["count"] >= 20 and row["df"] >= 5 and row["grade"] == "A"
            and len(row["ru"]) >= 7 and row["score"] >= 0.70)


def check_terms(lines, f: Findings, ru_text: str | None, idx):
    if not ru_text or not idx:
        return
    hits = find_glossary_hits(ru_text, idx)
    en_stems = [stem(t, "en") for t in tokenize("\n".join(lines))]
    en_sets = [set(stem(t, "en") for t in tokenize(sentence))
               for sentence in re.split(r"(?<=[.!?])\s+", "\n".join(lines))]
    for key in hits:
        cands = [c for c in idx[key]
                 if ((c["grade"] == "A" and c["count"] >= 10 and c["df"] >= 5)
                     or c.get("status") in ("manual", "verified"))
                 and c.get("section") not in
                 ("front", "ethics", "conflict", "funding", "acknowledgements",
                  "references")]
        if not cands:
            continue
        best = max(cands, key=lambda r: (r["score"], r["count"]))
        present = [c for c in cands if en_contains(c["en"], en_stems, en_sets)]
        multiword = len(best["ru"].split()) >= 2
        if not present and not multiword and c_strict(best):
            f.add("warning", "term_missing",
                  f"Ключевой термин «{best['ru']}» не найден в переводе "
                  f"(в корпусе: «{best['en']}»).", fix=best["en"])
        elif not present and multiword:
            sev = "error" if hits[key] >= 3 else "warning"
            f.add(sev, "term_missing",
                  f"Термин «{best['ru']}» не найден в переводе "
                  f"(в корпусе: «{best['en']}»).",
                  fix=best["en"])
        elif multiword and len({c["en"] for c in present}) > 1:
            f.add("warning", "term_consistency",
                  f"Термин «{best['ru']}» передан разными вариантами: "
                  f"{', '.join(sorted({c['en'] for c in present}))}.",
                  fix=best["en"])


def check_style_sections(lines, f: Findings):
    prose = []
    for line in lines:
        t = line.strip()
        if len(t) < 150 or t.startswith(("#", "|", "- ", ">", "_")):
            continue
        prose.append(re.sub(r"[*_]", "", t))
    text = " ".join(prose)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(0-9])", text)
             if s.strip() and len(s.split()) >= 5]
    if sents:
        avg = sum(len(s.split()) for s in sents) / len(sents)
        if avg < 18:
            f.add("info", "sentence_length",
                  f"Средняя длина предложения {avg:.1f} слова; в корпусе 29.6 — "
                  "текст выбивается из жанра.")
    long_s = [s for s in sents if len(s.split()) > 70]
    if long_s:
        f.add("info", "sentence_length",
              f"Предложений длиннее 70 слов: {len(long_s)} (p90 корпуса — 51).",
              sample=long_s[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("en")
    ap.add_argument("--ru", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    en_path = Path(args.en)
    if en_path.is_dir():
        lines = []
        for f in sorted(en_path.glob("*.md")):
            lines.extend(f.read_text(encoding="utf-8").splitlines())
            lines.append("")
    else:
        lines = en_path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    f = Findings()

    check_heading(lines, f)
    check_abstract_keywords(lines, f)
    check_citations(lines, f)
    check_figures(lines, f)
    check_style_sections(lines, f)

    # line-oriented pattern checks
    in_refs = False
    ref_slashes = 0
    for i, line in enumerate(lines, 1):
        if re.match(r"^#{1,3}\s+REFERENCES", line.strip(), re.I):
            in_refs = True
        if in_refs and re.match(r"^#{1,3}\s+[A-Z_ ]+$", line.strip()) and "REFERENCE" not in line:
            in_refs = False
        for check, sev, pat, msg, fix in LINE_CHECKS:
            if check == "ref_double_slash":
                if not in_refs:
                    continue
                if "//" in line:
                    ref_slashes += 1
                break
            if check == "decimal_comma" and re.search(r"\b\d,\d-[a-zA-Zа-яА-Я]", line):
                continue
            if check == "decimal_comma" and re.search(
                    r"\d+(?:,\d+){2,}|<sup>[^<]*\d,\d", line):
                continue
            if check == "hyphen_range" and (in_refs or re.search(
                    r"ISSN|ORCID|doi|DOI|pp\.\s*\d+-\d+", line)):
                continue
            if check == "decimal_comma" and re.search(r"\b\d{1,3},\d{3}\b", line):
                continue
            m = re.search(pat, line, re.M)
            if m:
                if check in ("space_before_punct",) and m.group(0).strip() in ("",):
                    continue
                f.add(sev, check, msg, i, fix, m.group(0))
                break

    if ref_slashes:
        f.add("warning", "ref_double_slash",
              f"В списке литературы {ref_slashes} записей с разделителем «//» "
              "(русская традиция; в английском тексте не нужен).",
              fix="Journal Name, 2020, Vol. 1, pp. 1–10.")

    ru_text = None
    if args.ru:
        ru_path = Path(args.ru)
        if ru_path.exists():
            art = load_markdown(ru_path, "ru")
            ru_text = " ".join(b.text for b in art.blocks
                               if b.kind in ("para", "caption"))
    check_terms(lines, f, ru_text, load_glossary())

    grouped = f.by_severity()
    counts = {k: len(v) for k, v in grouped.items()}

    if args.json:
        print(json.dumps({"file": args.en, "counts": counts,
                          "findings": f.items}, ensure_ascii=False, indent=2))
        return 0 if not grouped.get("error") else 1

    print(f"QA report: {args.en}")
    print(f"  errors={counts.get('error', 0)}  warnings={counts.get('warning', 0)}"
          f"  info={counts.get('info', 0)}\n")
    for sev in ("error", "warning", "info"):
        if not grouped.get(sev):
            continue
        print(f"## {sev.upper()} ({len(grouped[sev])})")
        for it in grouped[sev][:40]:
            loc = f"L{it['line']}: " if it["line"] else ""
            print(f"  - [{it['check']}] {loc}{it['message']}")
            if it["fix"]:
                print(f"      fix: {it['fix']}")
            if it["sample"]:
                print(f"      … {it['sample'][:100]}")
        if len(grouped[sev]) > 40:
            print(f"  … и ещё {len(grouped[sev]) - 40}")
        print()
    score = max(0, int(100 - 10 * counts.get("error", 0)
                       - 3 * counts.get("warning", 0)
                       - 0.5 * counts.get("info", 0)))
    print(f"style score: {score}/100")
    if args.strict and (grouped.get("error") or grouped.get("warning")):
        return 1
    return 0 if not grouped.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
