"""Translation memory: BM25 retrieval over the aligned RU->EN sentence pairs."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

from corpus import DATA
from wordalign import stem, tokenize

K1 = 1.2
B = 0.75


class TM:
    def __init__(self, path=None, docs: list[dict] | None = None):
        path = path or (DATA / "pairs.jsonl")
        self.docs: list[dict] = []
        self.tf: list[Counter] = []
        self.df: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        source = docs if docs is not None else (json.loads(l) for l in path.open(encoding="utf-8"))
        for d in source:
            toks = [stem(t, "ru") for t in tokenize(d["ru"])]
            idx = len(self.docs)
            self.docs.append(d)
            c = Counter(toks)
            self.tf.append(c)
            self.lengths.append(len(toks))
            for w, n in c.items():
                self.df[w] += 1
                self.postings[w].append((idx, n))
        self.N = len(self.docs)
        self.avg_len = sum(self.lengths) / max(self.N, 1)

    def search(self, query: str, k: int = 3) -> list[tuple[float, dict]]:
        qtoks = [w for w in (stem(t, "ru") for t in tokenize(query))]
        qtoks = [w for w in qtoks if w in self.postings]
        if not qtoks:
            return []
        scores: dict[int, float] = defaultdict(float)
        for w in qtoks:
            idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
            for idx, n in self.postings[w]:
                dl = self.lengths[idx]
                denom = n + K1 * (1 - B + B * dl / self.avg_len)
                scores[idx] += idf * n * (K1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(round(sc, 3), self.docs[idx]) for idx, sc in ranked]


if __name__ == "__main__":
    import sys
    tm = TM()
    print(f"{tm.N} sentences indexed, {len(tm.postings)} stems")
    q = " ".join(sys.argv[1:]) or (
        "Гигроскопическая влажность является показателем дисперсности почв "
        "и связана с удельной поверхностью твердой фазы")
    for s, d in tm.search(q, 3):
        print(f"\n{s}  [{d['pid']}:{d['section']}]")
        print("RU:", d["ru"][:300])
        print("EN:", d["en"][:300])
