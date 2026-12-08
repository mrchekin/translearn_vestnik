"""Leave-one-article-out evaluation of the corpus-derived resources.

For every held-out article the glossary and the translation memory are rebuilt
from the remaining articles only, then measured against the published English
translation of the held-out article (which the system never saw):

  * term_coverage      - share of the article's content stems covered by the
                         glossary learned from the other articles
  * glossary_accuracy  - share of glossary hits whose predicted English is
                         actually used in the published translation
  * tm_recall          - share of a sentence's English content stems that the
                         best retrieved translation-memory match also contains
  * tm_top1_terms      - share of predicted terms of a sentence present in the
                         retrieved match (is the retrieved reference useful?)

Usage: python3 src/evaluate.py [--folds N] [--out out/eval_report.md]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from corpus import DATA, OUT
from terms import RU_STOP, mine
from tm import TM
from wordalign import build, stem, tokenize

CONTENT = re.compile(r"[а-яё]{4,}")


def load_pairs() -> list[dict]:
    return [json.loads(l) for l in (DATA / "pairs.jsonl").open(encoding="utf-8")]


def en_contains(needle_stems: list[str], hay: list[str]) -> bool:
    n = len(needle_stems)
    if not n or n > len(hay):
        return n == 0
    return any(hay[i:i + n] == needle_stems for i in range(len(hay) - n + 1))


def glossary_index(rows: list[dict]) -> dict[tuple[str, ...], list[dict]]:
    idx: dict[tuple[str, ...], list[dict]] = {}
    for r in rows:
        if r["grade"] == "C" and r["count"] < 4:
            continue
        key = tuple(stem(t, "ru") for t in tokenize(r["ru"]))
        if key:
            idx.setdefault(key, []).append(r)
    return idx


def find_keys(text: str, idx) -> Counter:
    toks = [stem(t, "ru") for t in tokenize(text)]
    hits = Counter()
    for i in range(len(toks)):
        for ln in range(1, 5):
            if i + ln > len(toks):
                break
            key = tuple(toks[i:i + ln])
            if key in idx:
                hits[key] += 1
    return hits


def content_stems(text: str, lang: str) -> list[str]:
    out = []
    for t in tokenize(text):
        st = stem(t, lang)
        if lang == "ru" and (st in RU_STOP or len(st) < 4):
            continue
        if lang == "en" and (len(st) < 4 or st in RU_STOP):
            continue
        out.append(st)
    return out


def evaluate_fold(pid: str, pairs: list[dict]) -> dict:
    train = [p for p in pairs if p["pid"] != pid]
    held = [p for p in pairs if p["pid"] == pid]
    model = build(train)
    rows = mine(model, train)
    idx = glossary_index(rows)
    tm = TM(docs=train)

    # --- coverage of the held-out article's vocabulary
    body = " ".join(p["ru"] for p in held)
    stems = [s for s in (stem(t, "ru") for t in tokenize(body))
             if len(s) >= 4 and s not in RU_STOP]
    freq = Counter(stems)
    vocab = [s for s, c in freq.items() if c >= 2]
    covered = 0
    for s in vocab:
        if any((s,) == k for k in idx) or any(k[0] == s for k in idx):
            covered += 1
    coverage = covered / max(len(vocab), 1)

    # --- glossary accuracy on the held-out sentences
    hits_total = hits_ok = 0
    for p in held:
        hits = find_keys(p["ru"], idx)
        en_stems = [stem(t, "en") for t in tokenize(p["en"])]
        for key in hits:
            cands = [c for c in idx[key] if c["grade"] in ("A", "B")]
            if not cands:
                continue
            best = max(cands, key=lambda r: (r["score"], r["count"]))
            hits_total += 1
            needle = [stem(t, "en") for t in tokenize(best["en"])]
            if en_contains(needle, en_stems):
                hits_ok += 1
    accuracy = hits_ok / max(hits_total, 1)

    # --- retrieval quality: would the top-1 memory match carry the term right?
    term_num = term_den = 0
    for p in held:
        found = tm.search(p["ru"], 1)
        if not found:
            continue
        _, doc = found[0]
        tm_en = [stem(t, "en") for t in tokenize(doc["en"])]
        hits = find_keys(p["ru"], idx)
        for key in hits:
            if len(key) < 2:          # only multiword domain terms
                continue
            cands = [c for c in idx[key] if c["grade"] == "A"]
            if not cands:
                continue
            best = max(cands, key=lambda r: (r["score"], r["count"]))
            needle = [stem(t, "en") for t in tokenize(best["en"])]
            term_den += 1
            if en_contains(needle, tm_en):
                term_num += 1
    tm_terms = term_num / max(term_den, 1)

    return {
        "pid": pid,
        "sentences": len(held),
        "glossary_entries": len(rows),
        "vocab": len(vocab),
        "term_coverage": round(coverage, 3),
        "glossary_accuracy": round(accuracy, 3),
        "glossary_hits": hits_total,
        "tm_term_hit": round(tm_terms, 3),
        "tm_term_n": term_den,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=7,
                   help="number of held-out articles (7 = every third)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=str(OUT / "eval_report.md"))
    args = ap.parse_args()

    pairs = load_pairs()
    pids = sorted({p["pid"] for p in pairs})
    if args.all:
        chosen = pids
    else:
        random.seed(13)
        chosen = sorted(random.sample(pids, min(args.folds, len(pids))))

    results = []
    for pid in chosen:
        r = evaluate_fold(pid, pairs)
        results.append(r)
        print(f"  {pid:22} cov={r['term_coverage']:.3f} "
              f"acc={r['glossary_accuracy']:.3f} "
              f"tm_terms={r['tm_term_hit']:.3f} (n={r['tm_term_n']})")

    agg = {k: round(sum(r[k] for r in results) / len(results), 3)
           for k in ("term_coverage", "glossary_accuracy", "tm_term_hit")}
    print("\nmean:", agg)

    OUT.mkdir(exist_ok=True)
    (OUT / "eval_report.json").write_text(
        json.dumps({"folds": results, "mean": agg}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = ["# Leave-one-out evaluation\n",
             "Resources are rebuilt from 20 articles and measured on the 21st.\n",
             "| article | sentences | glossary | coverage | accuracy | TM term hit |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['pid']} | {r['sentences']} | {r['glossary_entries']} | "
                     f"{r['term_coverage']:.3f} | {r['glossary_accuracy']:.3f} | "
                     f"{r['tm_term_hit']:.3f} |")
    lines.append(f"| **mean** | | | **{agg['term_coverage']:.3f}** | "
                 f"**{agg['glossary_accuracy']:.3f}** | "
                 f"**{agg['tm_term_hit']:.3f}** |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
