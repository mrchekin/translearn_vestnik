"""Word alignment and phrase-table induction from the aligned sentence pairs.

Approach: sentence-level co-occurrence association (Dice + PMI) is computed
for stemmed tokens, then each sentence pair is aligned greedily under a word
order prior (scientific RU->EN translations keep the order closely), and
consistent phrase pairs are extracted Moses-style.

Rationale: IBM Model 1 trained on ~3.6k long sentence pairs collapses to
degenerate 1-to-1 maps (everything -> "the"), while Dice association on the
same data recovers the domain lexicon almost perfectly.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from corpus import DATA
from nltk.stem.snowball import SnowballStemmer

TOKEN_RE = re.compile(
    r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*"
    r"|\d+(?:[.,]\d+)?"
    r"|[A-Za-z][A-Za-z0-9\-]*"
)

MAX_PHRASE = 5
POS_WINDOW = 0.45      # |i/n - j/m| tolerance for a link
MIN_DICE = 0.06

_RU = SnowballStemmer("russian")
_EN = SnowballStemmer("english")
_CACHE: dict[tuple[str, str], str] = {}

# Snowball strips "-ate", merging chemical terms with their base element
# (carbonate -> carbon, nitrate -> nitr...).  These must stay distinct:
# the glossary would otherwise translate "углерод" as "carbonate".
_EN_NO_STEM = {
    "carbon", "carbonate", "bicarbonate", "carbonic",
    "nitrate", "nitrite", "nitrogen",
    "sulfate", "sulfide", "sulfur", "sulphate",
    "phosphate", "phosphorus", "silicate", "silicon",
    "chloride", "chlorine", "fluoride", "oxide", "oxygen",
    "hydroxide", "hydrogen", "hydrate", "ammonium", "ammonia",
}


def normalize(token: str) -> str:
    return token.lower().replace("ё", "е").replace(",", ".")


def stem(token: str, lang: str) -> str:
    key = (lang, token)
    if key in _CACHE:
        return _CACHE[key]
    t = normalize(token)
    if re.fullmatch(r"[\d.\-]+", t):
        out = t
    elif "-" in t:
        # Snowball stems only the tail of a hyphenated compound
        # ("короедом-типографом" -> "короедом-типограф"): stem each part.
        parts = [p for p in t.split("-")]
        if lang == "ru":
            out = "-".join(_RU.stem(p) if p else "" for p in parts)
        else:
            out = "-".join(p if p in _EN_NO_STEM else _EN.stem(p) if p else ""
                           for p in parts)
    elif lang == "ru":
        out = _RU.stem(t)
    elif t in _EN_NO_STEM:
        out = t
    else:
        out = _EN.stem(t)
    _CACHE[key] = out
    return out


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


@dataclass
class Pair:
    pair_id: str
    pid: str
    section: str
    ru: list[str]
    en: list[str]
    ru_surf: list[str]
    en_surf: list[str]


def load_corpus() -> list[Pair]:
    out = []
    with (DATA / "pairs.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            rs = tokenize(d["ru"])
            es = tokenize(d["en"])
            out.append(Pair(
                pair_id=d["pair_id"], pid=d["pid"], section=d["section"],
                ru=[stem(t, "ru") for t in rs],
                en=[stem(t, "en") for t in es],
                ru_surf=[normalize(t) for t in rs],
                en_surf=[normalize(t) for t in es],
            ))
    return out


class Assoc:
    def __init__(self):
        self.cf: Counter = Counter()
        self.ce: Counter = Counter()
        self.cfe: Counter = Counter()
        self.n = 0

    def add(self, f: list[str], e: list[str]):
        self.n += 1
        fs, es = set(f), set(e)
        self.cf.update(fs)
        self.ce.update(es)
        for w in fs:
            for x in es:
                self.cfe[(w, x)] += 1

    def dice(self, w: str, e: str) -> float:
        c = self.cfe.get((w, e), 0)
        if not c:
            return 0.0
        return 2 * c / (self.cf[w] + self.ce[e])

    def pmi(self, w: str, e: str) -> float:
        c = self.cfe.get((w, e), 0)
        if not c:
            return 0.0
        return math.log((c * self.n) / (self.cf[w] * self.ce[e]))

    def top_for_f(self, w: str, k: int = 8) -> list[tuple[float, str]]:
        cands = [(self.dice(w, e), e) for (fw, e) in self.cfe
                 if fw == w and self.cfe[(w, e)] >= 2]
        cands.sort(reverse=True)
        return cands[:k]


def align_pair(f: list[str], e: list[str], assoc: Assoc) -> list[tuple[int, int, float]]:
    """Greedy one-to-one alignment under a monotone position prior."""
    n, m = len(f), len(e)
    if not n or not m:
        return []
    scored = []
    for i, w in enumerate(f):
        pi = i / max(n - 1, 1)
        for j, x in enumerate(e):
            d = assoc.dice(w, x)
            if d < MIN_DICE:
                continue
            pj = j / max(m - 1, 1)
            if abs(pi - pj) > POS_WINDOW:
                continue
            scored.append((d * (1.0 - abs(pi - pj)), d, i, j))
    scored.sort(reverse=True)
    used_f, used_e, links = set(), set(), []
    for score, d, i, j in scored:
        if i in used_f or j in used_e:
            continue
        used_f.add(i)
        used_e.add(j)
        links.append((i, j, round(d, 3)))
    links.sort()
    return links


def extract_phrases(f, e, links):
    if not links:
        return []
    n = len(f)
    out = []
    by_f = {i: j for i, j, _ in links}
    for i1 in range(n):
        if i1 not in by_f:
            continue
        js = []
        for i2 in range(i1, min(n, i1 + MAX_PHRASE)):
            if i2 in by_f:
                js.append(by_f[i2])
            elif i2 - i1 >= 2:
                break
            if not js:
                continue
            j1, j2 = min(js), max(js)
            if j2 - j1 + 1 > MAX_PHRASE:
                continue
            ok = True
            for i, j, _ in links:
                if (i1 <= i <= i2) != (j1 <= j <= j2):
                    ok = False
                    break
            if ok:
                out.append((i1, i2, j1, j2))
    return out


def build(pairs: list[dict]) -> dict:
    """Train the association model and align every pair; returns a model dict."""
    corpus = []
    for d in pairs:
        rs = tokenize(d["ru"])
        es = tokenize(d["en"])
        corpus.append(Pair(
            pair_id=d["pair_id"], pid=d["pid"], section=d["section"],
            ru=[stem(t, "ru") for t in rs],
            en=[stem(t, "en") for t in es],
            ru_surf=[normalize(t) for t in rs],
            en_surf=[normalize(t) for t in es],
        ))
    assoc = Assoc()
    for p in corpus:
        assoc.add(p.ru, p.en)

    surfaces = {"ru": defaultdict(Counter), "en": defaultdict(Counter)}
    for p in corpus:
        for st, sf in zip(p.ru, p.ru_surf):
            surfaces["ru"][st][sf] += 1
        for st, sf in zip(p.en, p.en_surf):
            surfaces["en"][st][sf] += 1
    top = {lang: {st: c.most_common(1)[0][0] for st, c in d.items()}
           for lang, d in surfaces.items()}

    links = [align_pair(p.ru, p.en, assoc) for p in corpus]
    counts, fcounts, ecounts = defaultdict(int), defaultdict(int), defaultdict(int)
    for p, lk in zip(corpus, links):
        for i1, i2, j1, j2 in extract_phrases(p.ru, p.en, lk):
            fp = tuple(p.ru[i1:i2 + 1])
            ep = tuple(p.en[j1:j2 + 1])
            counts[(fp, ep)] += 1
            fcounts[fp] += 1
            ecounts[ep] += 1
    return {"corpus": corpus, "assoc": assoc, "links": links, "top": top,
            "counts": counts, "fcounts": fcounts, "ecounts": ecounts}


def write_tables(model: dict, data_dir: Path) -> tuple[int, int]:
    corpus = model["corpus"]
    top = model["top"]
    assoc = model["assoc"]
    data_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(data_dir / "word_align.jsonl.gz", "wt", encoding="utf-8") as fh:
        for p, lk in zip(corpus, model["links"]):
            fh.write(json.dumps({"pair_id": p.pair_id, "ru": p.ru_surf,
                                 "en": p.en_surf,
                                 "align": [list(x) for x in lk]},
                                ensure_ascii=False) + "\n")

    n_pt = 0
    with (data_dir / "phrase_table.tsv").open("w", encoding="utf-8") as fh:
        fh.write("ru\ten\tcount\tp_en_given_ru\tp_ru_given_en\n")
        for (fp, ep), c in sorted(model["counts"].items(), key=lambda kv: -kv[1]):
            if c < 2:
                continue
            fh.write(f"{' '.join(top['ru'][w] for w in fp)}\t"
                     f"{' '.join(top['en'][x] for x in ep)}\t{c}\t"
                     f"{c / model['fcounts'][fp]:.4f}\t"
                     f"{c / model['ecounts'][ep]:.4f}\n")
            n_pt += 1

    rows = []
    for (w, x), c in assoc.cfe.items():
        if c < 3 or len(w) < 3 or len(x) < 2:
            continue
        d = assoc.dice(w, x)
        if d < 0.10:
            continue
        rows.append((d, c, w, x))
    rows.sort(reverse=True)
    with (data_dir / "lexicon.tsv").open("w", encoding="utf-8") as fh:
        fh.write("ru\ten\tcount\tdice\tpmi\n")
        for d, c, w, x in rows:
            fh.write(f"{top['ru'].get(w, w)}\t{top['en'].get(x, x)}\t{c}\t"
                     f"{d:.4f}\t{assoc.pmi(w, x):.3f}\n")
    return n_pt, len(rows)


def main() -> int:
    t0 = time.time()
    pairs = [json.loads(l) for l in (DATA / "pairs.jsonl").open(encoding="utf-8")]
    model = build(pairs)
    print(f"{len(model['corpus'])} pairs, {len(model['assoc'].cf)} ru stems, "
          f"{len(model['assoc'].ce)} en stems")
    n_pt, n_lex = write_tables(model, DATA)
    print(f"phrase table: {n_pt} entries")
    print(f"lexicon: {n_lex} entries")
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
