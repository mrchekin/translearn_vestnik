"""Corpus ingestion: strip journal wrappers, parse blocks, classify sections,
split paragraphs into sentences.

The Russian PDFs of Vestnik Moskovskogo Universiteta may contain a second,
English version of the same article after the Russian one; ``load_ru`` cuts
that tail so that rus_comp stays a pure Russian source.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# Corpus location: the original PDFs and their markdown conversions live in
# <workspace>/work (rus/, eng/, rus_comp/, eng_comp/).  The old checkout path
# is kept as a fallback so earlier runs stay reproducible.
ROOT = Path(__file__).resolve().parent.parent      # translearn/
_REPO = ROOT.parent                                 # корень проекта
_LEGACY = Path("/home/chekinmr/vestnik/work")       # старое расположение

# Корпус: переменная окружения > work/ рядом с translearn/ > старое место.
# Так клон репозитория работает как рабочая папка без правок кода.
CORPUS = (Path(os.environ["TL_CORPUS"]) if os.environ.get("TL_CORPUS")
          else _REPO / "work")
if not CORPUS.exists():
    CORPUS = _LEGACY
RU_DIR = CORPUS / "rus_comp"
EN_DIR = CORPUS / "eng_comp"
DATA = ROOT / "data"
DOCS = ROOT / "docs"
OUT = ROOT / "out"

# Master glossary: human-maintained file that absorbs the corpus-mined
# glossary and keeps manual edits (see src/glossary_merge.py).
MASTER_GLOSSARY = DATA / "master_glossary.tsv"


def glossary_file() -> Path:
    """The glossary the tools should read: master if built, mined otherwise."""
    return MASTER_GLOSSARY if MASTER_GLOSSARY.exists() else DATA / "glossary.tsv"

CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")

# Canonical section order; used for penalties and reporting.
SECTION_ORDER = [
    "front", "abstract", "keywords", "intro", "methods", "results",
    "discussion", "conclusion", "acknowledgements", "funding", "ethics",
    "conflict", "references", "appendix",
]
SEC_INDEX = {s: i for i, s in enumerate(SECTION_ORDER)}

# Headings -> canonical section.  Checked in order, case-insensitive.
HEADING_RULES = [
    (("введени", "introduction"), "intro"),
    (("объекты и методы", "методы и объекты", "материалы и методы",
      "методы исследования", "методика", "materials and methods",
      "objects and methods", "methods and objects", "object and methods",
      "study objects and methods", "materials and research methods",
      "research methods", "methods"), "methods"),
    (("результат", "results"), "results"),
    (("обсуждени", "discussion"), "discussion"),
    (("заключени", "выводы", "conclusions", "conclusion"), "conclusion"),
    (("литератур", "references", "reference"), "references"),
    (("финансирован", "funding"), "funding"),
    (("благодарн", "acknowledg", "acknowledgment"), "acknowledgements"),
    (("этическ", "этически", "ethic"), "ethics"),
    (("конфликт", "conflict of interest", "conflict"), "conflict"),
    (("сведения об авторах", "information about the authors",
      "about the authors"), "authorinfo"),
    (("поступила", "received"), "received"),
]

# Lines that are journal chrome and carry no translatable content.
RU_CHROME = [
    re.compile(r"^ВЕСТНИК МОСКОВСКОГО", re.I),
    re.compile(r"^LOMONOSOV SOIL SCIENCE", re.I),
    re.compile(r"^УДК\b", re.I),
    re.compile(r"^DOI\b", re.I),
    re.compile(r"^[©(]?\s*Allerton", re.I),
    re.compile(r"^Поступила в редакцию", re.I),
    re.compile(r"^После доработки", re.I),
    re.compile(r"^Принята к публикации", re.I),
    re.compile(r"^Периодическая часть номера", re.I),
    re.compile(r"^\s*©\s*", re.I),
]
EN_CHROME = [
    re.compile(r"^_?ISSN\b", re.I),
    re.compile(r"^_?Moscow University Soil Science Bulletin", re.I),
    re.compile(r"^Russian Text ©", re.I),
    re.compile(r"^Received .*20\d\d", re.I),
    re.compile(r"^Translated by\b", re.I),
    re.compile(r"^\*{0,2}DOI\b", re.I),
    re.compile(r"^©\s*Allerton", re.I),
]

# Abbreviations after which a period does NOT end a sentence.
ABBREV_RU = {
    "т", "е", "д", "п", "др", "пр", "см", "ср", "напр", "им", "проф",
    "акад", "доц", "г", "гг", "в", "вв", "с", "стр", "рис", "табл", "табл",
    "млн", "млрд", "тыс", "руб", "кг", "мг", "гр", "м", "см", "мм", "км",
    "га", "мг", "мкг", "г/кг", "мг/кг", "т.е", "т.д", "т.п", "т.к", "т.н",
    "и", "о", "об", "пп", "лл", "изд", "ред", "пер", "т", "н", "э", "ул",
    "д", "кв", "корп", "п", "пл", "ч", "чч", "ст", "стл",
}
ABBREV_EN = {
    "al", "e.g", "i.e", "vs", "fig", "figs", "tab", "no", "nos", "pp", "p",
    "cf", "approx", "ca", "resp", "et", "etc", "vol", "vols", "ed", "eds",
    "dr", "prof", "st", "inc", "ltd", "e", "g", "i",
}

_WS = re.compile(r"[ \t\u00a0]+")
TAG = re.compile(r"</?(?:sup|sub|b|i|u|mark|em|strong|span|small|br)\s*/?>", re.I)
MARK_ONLY = re.compile(r"^(?:\s*<mark>[^<]*</mark>\s*)+$")
COMMENT = re.compile(r"<!--.*?-->", re.S)
RUNNING_HEAD = re.compile(
    r"^(?:[A-ZА-ЯЁ][A-ZА-ЯЁ\-.,]*\s+){1,7}(?:et\s+al\.?)?$")


def _clean_line(line: str) -> str:
    line = line.replace("\u00ad", "").replace("\ufeff", "")
    line = COMMENT.sub("", line)
    line = TAG.sub("", line)
    line = _WS.sub(" ", line.strip())
    return line


def _is_running_head(line: str) -> bool:
    """Page-number and running-head artefacts produced by pdf->md conversion."""
    if MARK_ONLY.match(line):
        return True
    plain = TAG.sub("", line).strip()
    return bool(re.fullmatch(r"[A-ZА-ЯЁ][A-ZА-ЯЁ\s,.\-]{3,60}", plain))


def _is_chrome(line: str, patterns) -> bool:
    return any(p.search(line) for p in patterns)


def _latin_share(text: str) -> float:
    lat = len(LAT.findall(text))
    cyr = len(CYR.findall(text))
    return lat / (lat + cyr) if (lat + cyr) else 0.0


def cut_english_tail(lines: list[str]) -> list[str]:
    """Drop the second (English) version appended to some Russian PDFs."""
    seen_header = 0
    for i, line in enumerate(lines):
        if re.match(r"^ВЕСТНИК МОСКОВСКОГО", line, re.I):
            seen_header += 1
            if seen_header == 2:
                return lines[:i]
    # Fallback: an all-caps Latin heading after the body.
    for i, line in enumerate(lines):
        if i < 10:
            continue
        plain = re.sub(r"[*#_]", "", line).strip()
        if len(plain) > 40 and _latin_share(plain) > 0.9 and plain.upper() == plain:
            return lines[:i]
    return lines


def cut_russian_author_info(lines: list[str]) -> list[str]:
    for i, line in enumerate(lines):
        plain = re.sub(r"[*#_]", "", line).strip().lower()
        if plain.startswith("сведения об авторах"):
            return lines[:i]
    return lines


def load_ru(path: Path) -> list[str]:
    lines = [_clean_line(l) for l in path.read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l]
    lines = cut_english_tail(lines)
    lines = cut_russian_author_info(lines)
    return [l for l in lines
            if not _is_chrome(l, RU_CHROME)
            and not re.fullmatch(r"\d{1,3}", l)
            and not _is_running_head(l)]


def load_en(path: Path) -> list[str]:
    lines = [_clean_line(l) for l in path.read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l]
    out = []
    for l in lines:
        if _is_chrome(l, EN_CHROME):
            continue
        if re.fullmatch(r"\d{1,3}", l) or _is_running_head(l):
            continue
        out.append(l)
    return out


def heading_text(line: str) -> tuple[str, int] | None:
    m = re.match(r"^(#{1,6})\s+(.*)$", line)
    if not m:
        return None
    level = len(m.group(1))
    text = re.sub(r"[*_]", "", m.group(2)).strip()
    return text, level


SUBSTR_RULES = [
    (("этическ", "ethic approval", "ethics approval"), "ethics"),
    (("конфликт интересов", "conflict of interest"), "conflict"),
    (("финансирован", "funding"), "funding"),
    (("благодарн", "acknowledg"), "acknowledgements"),
    (("сведения об авторах", "information about the authors"), "authorinfo"),
    (("литератур", "references"), "references"),
]


def classify_heading(text: str) -> str | None:
    low = re.sub(r"[*_]", "", text.lower()).strip()
    for keys, sec in SUBSTR_RULES:
        if any(k in low for k in keys):
            return sec
    for keys, sec in HEADING_RULES:
        for k in keys:
            if low.startswith(k):
                return sec
    return None


CAPTION_RE = re.compile(r"^(?:\*\*)?(?:Рис\.|Fig\.|Figure|Таблица|Table|Схема|Scheme)\s*\d", re.I)
TABLE_RE = re.compile(r"^\|")


@dataclass
class Block:
    section: str
    kind: str          # para | heading | caption | table
    text: str


@dataclass
class Article:
    name: str
    lang: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def title(self) -> str:
        for b in self.blocks:
            if b.kind == "heading" and b.section == "front":
                return b.text
        return ""

    def body_sentences(self, skip=("references", "authorinfo", "front")) -> list[tuple[str, str]]:
        """(section, sentence) pairs for the translatable body."""
        out = []
        for b in self.blocks:
            if b.section in skip or b.kind != "para" or b.kind == "table":
                continue
            for s in split_sentences(b.text):
                out.append((b.section, s))
        return out


def parse(lines: list[str], lang: str) -> Article:
    art = Article(name="", lang=lang)
    section = "front"
    stack: list[tuple[int, str]] = []   # (heading level, section)
    seen_intro = False
    pending_abstract = True

    for line in lines:
        h = heading_text(line)
        if h:
            text, level = h
            sec = classify_heading(text)
            if sec:
                section = sec
                stack = [(level, sec)]
                if sec == "intro":
                    seen_intro = True
            else:
                # Unknown heading: a subsection of the current section.
                if target := _sub_section_hint(text, lang):
                    section = target
                stack.append((level, section))
            art.blocks.append(Block(section, "heading", text))
            continue

        if (TABLE_RE.match(line) or "<br>" in line or line.startswith("<!--")
                or line.startswith("<!")):
            art.blocks.append(Block(section, "table", line))
            continue
        if CAPTION_RE.match(line):
            art.blocks.append(Block(section, "caption", line))
            continue

        low = line.lower()
        if lang == "ru" and re.match(r"^_?ключевые слова", low):
            art.blocks.append(Block("keywords", "para", line))
            pending_abstract = False
            continue
        if lang == "en" and re.match(r"^\*{0,2}keywords", low):
            art.blocks.append(Block("keywords", "para", line))
            pending_abstract = False
            continue
        if lang == "en" and re.match(r"^\*{0,2}abstract", low):
            art.blocks.append(Block("abstract", "para", line))
            pending_abstract = False
            continue

        plain = TAG.sub("", line).strip()
        if len(plain) < 70 and RUNNING_HEAD.match(plain):
            continue

        if section == "front" and pending_abstract and len(line) > 300:
            art.blocks.append(Block("abstract", "para", line))
            pending_abstract = False
            continue

        art.blocks.append(Block(section, "para", line))

    return art


def _sub_section_hint(text: str, lang: str) -> str | None:
    """Some articles have thematic headings instead of a canonical section."""
    low = text.lower()
    if lang == "ru":
        return None
    return None


# ---------------------------------------------------------------- sentences

SENT_PUNCT = ".!?…"


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, guarding abbreviations and initials."""
    text = text.strip()
    if not text:
        return []
    if len(text) < 400 and CAPTION_RE.match(text):
        return [text]
    sents: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in SENT_PUNCT and _is_boundary(text, i):
            end = i + 1
            while end < n and text[end] in SENT_PUNCT:
                end += 1
            sents.append(text[start:end].strip())
            start = end
            i = end
            continue
        i += 1
    if start < n:
        tail = text[start:].strip()
        if tail:
            sents.append(tail)
    return _merge_fragments(sents)


def _next_word(text: str, i: int) -> str:
    j = i
    n = len(text)
    while j < n and text[j].isspace():
        j += 1
    while j < n and (text[j].isspace() or text[j] in ",;:)]}\u00bb\"\'"):
        j += 1
    k = j
    while k < n and not text[k].isspace() and text[k] not in ",;:)]}":
        k += 1
    return text[j:k]


def _prev_word(text: str, i: int) -> str:
    j = i - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    if j < 0:
        return ""
    k = j
    while k >= 0 and not text[k].isspace() and text[k] not in "([{":
        k -= 1
    return text[k + 1:j + 1]


def _is_boundary(text: str, i: int) -> bool:
    """Is punctuation at position i a sentence end?"""
    prev = _prev_word(text, i)
    nxt = _next_word(text, i + 1)
    if not nxt:                       # end of paragraph
        return True
    prev_clean = re.sub(r"[*_\"«»(),;:\[\]<>/]", "", prev).strip()
    if not prev_clean:
        return True
    low = prev_clean.lower().lstrip("(")
    if low in ABBREV_RU or low in ABBREV_EN:
        # "рис." before a digit continues; "г." before uppercase may close.
        if nxt[:1].isdigit() or nxt[:1].islower():
            return False
        if low in {"al", "e.g", "i.e", "fig", "figs", "tab", "no", "pp", "p"}:
            return False
    # Initials: "А." / "K." / "V."
    if re.fullmatch(r"[А-ЯЁA-Z]", prev_clean) and len(prev_clean) == 1:
        return False
    # Decimal numbers "1.5" never split because no space follows, but guard
    # "No. 5" and similar ordinals.
    if text[i] == "." and nxt[:1].islower():
        return False
    # Decimal number "10.3103", "1.5": no space after the dot.
    if text[i] == "." and i + 1 < len(text) and text[i + 1].isdigit():
        return False
    if text[i] == "…":
        return True
    # A sentence normally starts with a capital, digit, quote or markup.
    first = nxt[0]
    if first.islower():
        return False
    return True


def _merge_fragments(sents: list[str]) -> list[str]:
    """Merge fragments that clearly belong together (very short tails)."""
    out: list[str] = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if out and (len(s) < 12 and not s.endswith("!")) or (out and out[-1].endswith((":", ";"))):
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return out


def pair_index() -> dict[str, tuple[Path, Path]]:
    """Pair RU/EN files by the leading DOI identifier.

    File stems differ in the surname spelling for one article
    (Прокопьева / Прокофьева), so the surname cannot be used as a key.
    """
    rus: dict[str, Path] = {}
    for p in sorted(RU_DIR.glob("*.md")):
        rus[p.name.split("_")[0]] = p
    eng: dict[str, Path] = {}
    for p in sorted(EN_DIR.glob("*.md")):
        eng[p.name.split("_")[0]] = p
    return {k: (rus[k], eng[k]) for k in sorted(rus.keys() & eng.keys())}


def corpus_names() -> list[str]:
    return list(pair_index())


def load_article(pid: str) -> tuple[Article, Article] | None:
    pair = pair_index().get(pid)
    if pair is None:
        return None
    ru_path, en_path = pair
    ru = parse(load_ru(ru_path), "ru")
    en = parse(load_en(en_path), "en")
    ru.name = en.name = pid
    return ru, en


def load_markdown(path: Path, lang: str = "ru") -> Article:
    """Load an arbitrary article file (not necessarily part of the corpus)."""
    path = Path(path)
    lines = load_ru(path) if lang == "ru" else load_en(path)
    art = parse(lines, lang)
    art.name = path.stem
    return art
