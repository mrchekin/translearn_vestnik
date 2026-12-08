"""Empirical style profiling of the English side of the corpus.

Every rule in docs/style_guide.md must be traceable to a count here: the
script emits numbers, examples and the RU->EN heading map.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

from corpus import DATA, DOCS, corpus_names, load_article

BODY_SECTIONS = ("abstract", "intro", "methods", "results", "discussion",
                 "conclusion")
CONNECTORS = [
    "however", "thus", "therefore", "moreover", "furthermore", "in addition",
    "in contrast", "in particular", "for example", "for instance", "as a rule",
    "as a result", "on the other hand", "meanwhile", "consequently",
    "nevertheless", "according to", "in general", "at the same time",
    "it should be noted", "it was found", "it was shown",
]
PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?"
    r"(\w+(?:ed|en))\b", re.I)
MARKUP = re.compile(r"</?(?:sup|sub|b|i|u|mark|em|strong|span|small)\s*/?>|[*_]")


def plain(text: str) -> str:
    return MARKUP.sub("", text)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(0-9])", text)
            if s.strip()]


class Acc:
    """Counter with up to three examples per key."""

    def __init__(self):
        self.n: Counter = Counter()
        self.ex: dict[str, list[str]] = defaultdict(list)

    def add(self, key: str, text: str = "", k: int = 1):
        self.n[key] += k
        if text and len(self.ex[key]) < 3:
            self.ex[key].append(text.strip()[:240])

    def as_dict(self) -> dict:
        return {"counts": dict(self.n), "examples": dict(self.ex)}


def is_title_case(s: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", s)
    if not words:
        return False
    minor = {"a", "an", "the", "of", "in", "on", "and", "or", "for", "to",
             "with", "by", "at", "as", "from", "vs", "versus", "under"}
    cap = sum(1 for w in words if w[0].isupper() or w in minor)
    return cap / len(words) >= 0.85


def main() -> int:
    DOCS.mkdir(exist_ok=True)
    acc = Acc()
    heading_map: dict[str, Counter] = defaultdict(Counter)
    titles, heading_shapes = Counter(), Counter()
    abstract_info = {"em_dash": 0, "colon": 0, "n": 0, "sentences": 0, "words": 0}
    kw_info = {"n": 0, "items": 0, "bold_colon": 0}

    for pid in corpus_names():
        ru, en = load_article(pid)
        sections: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        title = plain(en.title)
        if title:
            if title.upper() == title and len(title) > 10:
                titles["all_caps"] += 1
            elif is_title_case(title):
                titles["title_case"] += 1
            else:
                titles["sentence_case"] += 1

        # --- heading map and shapes
        for b in en.blocks:
            if b.kind != "heading":
                continue
            t = plain(b.text).strip()
            if not t:
                continue
            if t.isupper():
                heading_shapes["all_caps"] += 1
            elif is_title_case(t):
                heading_shapes["title_case"] += 1
            else:
                heading_shapes["sentence_case"] += 1
        for sec in set(b.section for b in en.blocks if b.kind == "heading"):
            ru_h = [plain(b.text).strip() for b in ru.blocks
                    if b.kind == "heading" and b.section == sec]
            en_h = [plain(b.text).strip() for b in en.blocks
                    if b.kind == "heading" and b.section == sec]
            if ru_h and en_h:
                heading_map[sec][(ru_h[0], en_h[0])] += 1

        # --- section texts
        for b in en.blocks:
            if b.kind in ("para", "caption"):
                sections[b.section][b.kind].append(plain(b.text))

        # --- abstract and keywords
        abs_t = [plain(b.text) for b in en.blocks if b.section == "abstract"]
        if abs_t:
            abstract_info["n"] += 1
            first = abs_t[0]
            if re.match(r"^Abstract\s*[—–]", first):
                abstract_info["em_dash"] += 1
            elif re.match(r"^Abstract\s*[:.]", first):
                abstract_info["colon"] += 1
            abstract_info["sentences"] += len(sentences(" ".join(abs_t)))
            abstract_info["words"] += sum(len(s.split()) for s in abs_t)
        for b in en.blocks:
            if b.section == "keywords":
                kw_info["n"] += 1
                t = b.text
                if re.match(r"^\*{0,2}Keywords\*{0,2}\s*:", plain(t)) or t.startswith("**Keywords:**"):
                    kw_info["bold_colon"] += 1
                kw_info["items"] += plain(t).count(",") + 1

        # --- per-section statistics
        for sec in BODY_SECTIONS:
            txt = " ".join(sections[sec]["para"])
            if not txt:
                continue
            sents = sentences(txt)
            acc.add(f"{sec}_sentences", k=len(sents))
            acc.add(f"{sec}_words", k=sum(len(s.split()) for s in sents))
            for i, s in enumerate(sents):
                if i == 0 and sec == "abstract":
                    continue
                s_low = s.lower()
                past = len(re.findall(r"\b(?:was|were|had)\b|\b\w+ed\b", s_low))
                present = len(re.findall(r"\b(?:is|are|has|have)\b", s_low))
                if past and not present:
                    acc.add(f"{sec}_tense_past")
                elif present and not past:
                    acc.add(f"{sec}_tense_present")
                elif past and present:
                    acc.add(f"{sec}_tense_mixed")
            passives = len(PASSIVE.findall(txt))
            acc.add(f"{sec}_passive", k=passives)

        # --- patterns on body text
        for b in en.blocks:
            if b.kind != "para" or b.section == "references":
                continue
            t = plain(b.text)
            for m in re.finditer(r"\([^()]{0,120}?(?:19|20)\d\d[a-z]?\)", t):
                if re.search(r"[A-Z][a-z]+", m.group(0)):
                    acc.add("citation_parenthetical", m.group(0))
            for m in re.finditer(r"[A-Z][a-z]+\s+\(\d{4}\)", t):
                acc.add("citation_narrative", m.group(0))
            acc.add("et_al_period", k=len(re.findall(r"\bet al\.", t)))
            acc.add("et_al_no_period", k=len(re.findall(r"\bet al\b(?!\.)", t)))
            acc.add("ie_period", k=len(re.findall(r"\bi\.e\.", t)))
            acc.add("eg_period", k=len(re.findall(r"\be\.g\.", t)))
            if re.search(r"\bdata (?:are|were)\b", t):
                acc.add("data_plural", t)
            if re.search(r"\bdata (?:is|was)\b", t):
                acc.add("data_singular", t)
            for c in CONNECTORS:
                if f" {c} " in f" {t.lower()} ":
                    acc.add(f"connector:{c}", t)
            for pat, key in [
                (r"\b\d+\s?–\s?\d+\b", "range_en_dash"),
                (r"\b\d+\s-\s\d+\b", "range_hyphen"),
                (r"\b\d+\.\d+\b", "decimal_point"),
                (r"\b\d+,\d+\b", "decimal_comma"),
                (r"\bmg\s?kg[\s–—−-]?1\b", "unit_mg_kg"),
                (r"\bmg/kg\b", "unit_mg_slash_kg"),
                (r"\bg\s?kg[\s–—−-]?1\b", "unit_g_kg"),
                (r"\bg/kg\b", "unit_g_slash_kg"),
                (r"\b\d+\s?%", "percent"),
                (r"°C", "celsius"),
                (r"[Pp]\s*[<=≤>]\s*0?\.\d+", "p_value"),
                (r"±\s?\d", "plus_minus"),
                (r"\b\d+\s?[×x]\s?10", "times_ten"),
            ]:
                n = len(re.findall(pat, t))
                if n:
                    acc.add(key, t, n)
        for b in en.blocks:
            if b.kind != "caption":
                continue
            t = plain(b.text)
            m = re.match(r"^(Fig\.|Figure|Table|Tab\.)\s*\d+", t)
            if m:
                acc.add(f"caption:{m.group(1)}", t)
        # --- reference block style
        refs = [plain(b.text) for b in en.blocks if b.section == "references"]
        for r in refs:
            if r.startswith("http") or r.startswith("doi"):
                continue
            acc.add("ref_n", k=1)
            if "//" in r:
                acc.add("ref_slavic_double_slash", r)
            if re.search(r"\bpp?\.\s*\d", r):
                acc.add("ref_pages", r)
            if re.search(r"\bVol\.\s*\d", r):
                acc.add("ref_vol", r)
            if "doi.org" in r or re.search(r"\bdoi:", r, re.I):
                acc.add("ref_doi", r)

    total_body_sent = sum(v for k, v in acc.n.items() if k.endswith("_sentences"))
    stats = {
        "articles": len(corpus_names()),
        "titles": dict(titles),
        "heading_shapes": dict(heading_shapes),
        "abstract": {
            "articles": abstract_info["n"],
            "em_dash": abstract_info["em_dash"],
            "colon": abstract_info["colon"],
            "avg_sentences": round(abstract_info["sentences"] / max(abstract_info["n"], 1), 1),
            "avg_words": round(abstract_info["words"] / max(abstract_info["n"], 1), 1),
        },
        "keywords": {
            "articles": kw_info["n"],
            "avg_items": round(kw_info["items"] / max(kw_info["n"], 1), 1),
            "bold_colon": kw_info["bold_colon"],
        },
        "body_sentences": total_body_sent,
        "metrics": acc.as_dict(),
        "heading_map": {sec: c.most_common(3) for sec, c in heading_map.items()},
    }
    (DATA / "style_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # human-readable summary table for the session log
    print(f"articles={stats['articles']} body_sentences={total_body_sent}")
    print("titles:", titles, "| headings:", heading_shapes)
    print("abstract:", stats["abstract"], "| keywords:", stats["keywords"])
    for k in ["citation_parenthetical", "citation_narrative", "et_al_period",
              "et_al_no_period", "decimal_point", "decimal_comma",
              "range_en_dash", "range_hyphen", "percent", "p_value",
              "unit_mg_kg", "unit_g_kg", "caption:Fig.", "caption:Table",
              "ref_n", "ref_doi", "data_plural", "data_singular"]:
        print(f"  {k:24} {acc.n.get(k, 0)}")
    print("\nper-section (sentences/past/present/passive):")
    for sec in BODY_SECTIONS:
        print(f"  {sec:10} {acc.n.get(sec+'_sentences',0):5} "
              f"{acc.n.get(sec+'_tense_past',0):5} "
              f"{acc.n.get(sec+'_tense_present',0):5} "
              f"{acc.n.get(sec+'_passive',0):5}")
    print("\nheadings:")
    for sec, pairs in stats["heading_map"].items():
        print(f"  {sec:10} {pairs[0] if pairs else ''}")
    print(f"-> {DATA / 'style_stats.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
