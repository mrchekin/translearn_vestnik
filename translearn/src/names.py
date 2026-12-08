"""Author surnames: Russian -> English, learned from the corpus where possible."""
from __future__ import annotations

import re

from corpus import corpus_names, load_article

RU_AUTH = re.compile(r"([А-ЯЁ][а-яё]?\.\s*[А-ЯЁ][а-яё]?\.\s*)([А-ЯЁ][а-яё\-]+)")
EN_AUTH = re.compile(r"([A-Z][a-z]?\.\s*[A-Z][a-z]?\.\s*)([A-Z][a-z\-]+)")

TRANS = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def translit(word: str) -> str:
    out = []
    for i, ch in enumerate(word):
        low = ch.lower()
        if low not in TRANS:
            out.append(ch)
            continue
        tr = TRANS[low]
        if ch.isupper() and tr:
            tr = tr[0].upper() + tr[1:]
        out.append(tr)
    s = "".join(out)
    if s.endswith("iy"):
        s = s[:-2] + "y"
    return s


def _first_ru_author(article) -> str | None:
    for b in article.blocks:
        if b.kind in ("heading", "para") and b.section == "front":
            m = RU_AUTH.search(b.text)
            if m:
                return m.group(2)
    return None


def _first_en_author(article) -> str | None:
    for b in article.blocks:
        if b.kind in ("heading", "para") and b.section == "front":
            m = EN_AUTH.search(b.text)
            if m:
                return m.group(2)
    return None


def corpus_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for pid in corpus_names():
        try:
            ru, en = load_article(pid)
        except Exception:
            continue
        r, e = _first_ru_author(ru), _first_en_author(en)
        if r and e:
            mapping[r.lower()] = e
    return mapping


def detect(article, filename: str, mapping: dict[str, str]) -> tuple[str, str]:
    """Return (surname_en, source-of-truth) for the output folder."""
    stem = filename.rsplit(".", 1)[0]
    tail = stem.split("_")[-1]
    if re.fullmatch(r"[A-Za-z][A-Za-z\-]+", tail):
        return tail.capitalize(), "filename"
    ru = _first_ru_author(article)
    if ru:
        if ru.lower() in mapping:
            return mapping[ru.lower()], "corpus"
        return translit(ru), "translit"
    return "Unknown", "fallback"
