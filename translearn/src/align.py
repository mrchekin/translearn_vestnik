"""Sentence alignment between the Russian original and the published English
translation of the same article.

Monotone dynamic-programming alignment (Gale-Church style) with three signals:
  * length ratio (English runs ~8-10% longer than Russian),
  * numeric anchors (numbers are translation-invariant),
  * Latin-script tokens shared by both sides (acronyms, units, names),
  * a soft section prior derived from the journal headings.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from corpus import DATA, corpus_names, load_article

NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
LAT_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,}")

COMMON_EN = {
    "the", "and", "of", "in", "for", "with", "on", "to", "by", "as", "at",
    "from", "is", "are", "was", "were", "this", "that", "et", "al", "eg",
    "ie", "vs", "no", "an", "or", "be", "it",
}


@dataclass(frozen=True)
class Sent:
    text: str
    sec: str
    n: int
    nums: Counter
    lat: frozenset


def prep(sents: list[tuple[str, str]]) -> list[Sent]:
    out = []
    for sec, text in sents:
        out.append(Sent(
            text=text,
            sec=sec,
            n=max(len(text), 1),
            nums=Counter(n.replace(",", ".") for n in NUM_RE.findall(text)),
            lat=frozenset(t.lower() for t in LAT_TOKEN.findall(text)
                          if t.lower() not in COMMON_EN),
        ))
    return out


def _group_cost(ru: list[Sent], en: list[Sent]) -> float:
    lr = sum(s.n for s in ru)
    le = sum(s.n for s in en)
    c = 0.9 * abs(math.log(le / lr) - 0.08)

    if len(ru) == 1 and len(en) == 1:
        rn, en_n = ru[0].nums, en[0].nums
    else:
        rn = Counter()
        for s in ru:
            rn.update(s.nums)
        en_n = Counter()
        for s in en:
            en_n.update(s.nums)
    if rn and en_n:
        inter = sum((rn & en_n).values())
        union = sum((rn | en_n).values())
        j = inter / union
        c += 0.7 * (1.0 - j) - 0.5 * j

    rl = frozenset().union(*(s.lat for s in ru)) if ru else frozenset()
    el = frozenset().union(*(s.lat for s in en)) if en else frozenset()
    if rl and el:
        j = len(rl & el) / len(rl | el)
        if j >= 0.2:
            c -= 0.6 * j

    if ru[0].sec != en[0].sec and "front" not in (ru[0].sec, en[0].sec):
        c += 0.30
    return max(c, 0.02)


def align(rs: list[Sent], es: list[Sent], gap: float = 1.0,
          split_penalty: float = 0.35) -> list[tuple[list[Sent], list[Sent]]]:
    n, m = len(rs), len(es)
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, act = INF, 0
            if i and j:
                v = dp[i - 1][j - 1] + _group_cost(rs[i - 1:i], es[j - 1:j])
                if v < best:
                    best, act = v, 1
            if j:
                v = dp[i][j - 1] + gap
                if v < best:
                    best, act = v, 3
            if i:
                v = dp[i - 1][j] + gap
                if v < best:
                    best, act = v, 2
            if i and j >= 2:
                v = dp[i - 1][j - 2] + _group_cost(rs[i - 1:i], es[j - 2:j]) + split_penalty
                if v < best:
                    best, act = v, 4
            if i >= 2 and j:
                v = dp[i - 2][j - 1] + _group_cost(rs[i - 2:i], es[j - 1:j]) + split_penalty
                if v < best:
                    best, act = v, 5
            dp[i][j] = best
            back[i][j] = act

    pairs: list[tuple[list[Sent], list[Sent]]] = []
    i, j = n, m
    while i or j:
        act = back[i][j]
        if act == 1:
            pairs.append(([rs[i - 1]], [es[j - 1]]))
            i, j = i - 1, j - 1
        elif act == 2:
            pairs.append(([rs[i - 1]], []))
            i -= 1
        elif act == 3:
            pairs.append(([], [es[j - 1]]))
            j -= 1
        elif act == 4:
            pairs.append(([rs[i - 1]], [es[j - 2], es[j - 1]]))
            i, j = i - 1, j - 2
        else:
            pairs.append(([rs[i - 2], rs[i - 1]], [es[j - 1]]))
            i, j = i - 2, j - 1
    pairs.reverse()
    return pairs


def quality(pairs) -> dict:
    one = [p for p in pairs if p[0] and p[1]]
    both_num = [p for p in one if p[0][0].nums and p[1][0].nums]
    agree = 0
    for p in both_num:
        a, b = p[0][0].nums, p[1][0].nums
        union = sum((a | b).values())
        if union and sum((a & b).values()) / union >= 0.5:
            agree += 1
    return {
        "pairs": len(pairs),
        "one_to_one": len(one),
        "ru_only": sum(1 for p in pairs if p[0] and not p[1]),
        "en_only": sum(1 for p in pairs if p[1] and not p[0]),
        "num_pairs": len(both_num),
        "num_agree": agree,
        "num_agree_rate": round(agree / len(both_num), 3) if both_num else None,
    }


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    out_path = DATA / "pairs.jsonl"
    report = []
    with out_path.open("w", encoding="utf-8") as fh:
        for pid in corpus_names():
            ru, en = load_article(pid)
            rs = prep(ru.body_sentences())
            es = prep(en.body_sentences())
            pairs = align(rs, es)
            q = quality(pairs)
            for k, (r, e) in enumerate(pairs):
                if not r or not e:
                    continue
                fh.write(json.dumps({
                    "pair_id": f"{pid}:{k}",
                    "pid": pid,
                    "section": r[0].sec,
                    "ru": " ".join(s.text for s in r),
                    "en": " ".join(s.text for s in e),
                }, ensure_ascii=False) + "\n")
            report.append({"pid": pid, **q})
            print(f"{pid:22} pairs={q['pairs']:4} 1-1={q['one_to_one']:4} "
                  f"num_agree={q['num_agree_rate']}")
    total = {
        "articles": len(report),
        "pairs": sum(r["pairs"] for r in report),
        "one_to_one": sum(r["one_to_one"] for r in report),
        "num_agree_rate": round(
            sum(r["num_agree"] for r in report) /
            max(1, sum(r["num_pairs"] for r in report)), 3),
    }
    (DATA / "align_report.json").write_text(
        json.dumps({"articles": report, "total": total}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\nTOTAL", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
