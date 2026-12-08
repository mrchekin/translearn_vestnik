"""Produce a translation brief for a Russian article.

The brief is what the corpus "knows" about how the journal translates this kind
of text: section map, validated terminology, reference translations from the
parallel corpus, style checklist and open questions.

Usage:
    python3 src/brief.py ARTICLE_RU.md [-o out/brief.md] [--top 2] [--json]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpus import DATA, DOCS, OUT, SECTION_ORDER, glossary_file, load_markdown
from tm import TM
from wordalign import stem, tokenize

SECTION_EN_HEADING = {
    "abstract": "Abstract",
    "keywords": "Keywords",
    "intro": "INTRODUCTION",
    "methods": "MATERIALS AND METHODS",
    "results": "RESULTS",
    "discussion": "DISCUSSION",
    "conclusion": "CONCLUSIONS",
    "acknowledgements": "ACKNOWLEDGMENTS",
    "funding": "FUNDING",
    "ethics": "ETHICS APPROVAL AND CONSENT TO PARTICIPATE",
    "conflict": "CONFLICT OF INTEREST",
    "references": "REFERENCES",
}


def load_figures(pid: str) -> list[dict]:
    out = []
    for name in (f"figure_pairs_{pid}.jsonl", "figure_pairs.jsonl"):
        path = DATA / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d["pid"] == pid:
                    out.append(d)
        if out:
            break
    return out


def load_caption_openers() -> list[dict]:
    path = DATA / "caption_openers.tsv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_glossary() -> tuple[dict[tuple[str, ...], list[dict]], dict]:
    index: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    rows = []
    path = glossary_file()
    if not path.exists():
        return index, {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["count"] = int(r["count"])
            r["score"] = float(r["score"])
            r["df"] = int(r["df"])
            rows.append(r)
            key = tuple(stem(t, "ru") for t in tokenize(r["ru"]))
            if key:
                index[key].append(r)
    return index, {"rows": rows}


def find_terms(text: str, index: dict[tuple[str, ...], list[dict]]) -> Counter:
    """Count glossary phrases (by stem key) inside a text."""
    hits: Counter = Counter()
    toks = [stem(t, "ru") for t in tokenize(text)]
    n = len(toks)
    for i in range(n):
        for ln in range(1, 5):
            if i + ln > n:
                break
            key = tuple(toks[i:i + ln])
            if key in index:
                hits[key] += 1
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-o", "--out")
    ap.add_argument("--top", type=int, default=1,
                    help="reference translations per paragraph")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    art = load_markdown(args.source, "ru")
    m = re.match(r"^(S\d{6,})", art.name)
    pid = m.group(1) if m else art.name
    index, meta = load_glossary()
    tm = TM()

    paras = [b for b in art.blocks if b.kind == "para"]
    full_text = " ".join(b.text for b in art.blocks if b.kind in ("para", "caption"))

    term_counts = find_terms(full_text, index)

    # how much of the article's vocabulary the corpus actually covers
    from collections import Counter as _C
    from terms import RU_STOP
    stems = [stem(t, "ru") for t in tokenize(full_text)]
    content = [s for s in stems if len(s) >= 4 and s not in RU_STOP]
    freq = _C(content)
    vocab = [s for s, n in freq.items() if n >= 2]
    covered_keys = {k[0] for k in term_counts}
    coverage = (sum(1 for s in vocab if s in covered_keys) / max(len(vocab), 1))
    matched = []
    for key, freq in term_counts.items():
        cands = index[key]
        best = max(cands, key=lambda r: (r.get("status") in ("manual", "verified"),
                                         r["grade"] == "A", r["score"], r["count"]))
        matched.append({
            "ru": best["ru"], "en": best["en"], "freq": freq,
            "count": best["count"], "score": best["score"], "grade": best["grade"],
            "variants": sorted({c["en"] for c in cands}),
        })
    matched.sort(key=lambda r: (-r["freq"], -r["count"]))

    # reference translations, paragraph by paragraph
    refs = []
    for b in paras:
        if len(b.text) < 80 or b.section in ("references", "front"):
            continue
        for score, d in tm.search(b.text, args.top):
            if d["pid"] == pid:
                continue
            refs.append({
                "section": b.section, "score": score,
                "ru_src": b.text, "ru_tm": d["ru"], "en_tm": d["en"],
                "pid": d["pid"],
            })

    figures = load_figures(pid)
    openers = load_caption_openers()

    # frequent content words without a glossary entry
    stop = set()
    for key in index:
        stop.add(key[0])
    unknown = Counter()
    for b in paras:
        for t in tokenize(b.text):
            st = stem(t, "ru")
            if len(st) >= 6 and st not in stop and re.fullmatch(r"[а-яё\-]+", st):
                unknown[st] += 1

    data = {
        "source": str(args.source),
        "title": art.title,
        "sections": sorted({b.section for b in art.blocks},
                           key=lambda s: SECTION_ORDER.index(s)),
        "paragraphs": len(paras),
        "sentences": sum(len(re.split(r"(?<=[.!?])\s+", b.text)) for b in paras),
        "coverage": round(coverage, 3),
        "vocab": len(vocab),
        "terms": matched,
        "references": refs,
        "unknown": [{"stem": w, "count": c} for w, c in unknown.most_common(30)],
        "figures": figures,
        "caption_openers": openers[:20],
    }

    out_path = Path(args.out) if args.out else OUT / f"brief_{art.name}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.json:
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"brief -> {out_path}")
        return 0

    lines = []
    w = lines.append
    w(f"# Translation brief: {art.name}\n")
    w(f"**Source:** `{args.source}`  ")
    w(f"**Title (RU):** {art.title}  ")
    w(f"**Blocks:** {len(art.blocks)} | **Paragraphs:** {len(paras)} | "
      f"**Sentences:** {data['sentences']}  ")
    w(f"**Corpus coverage:** {data['coverage']:.0%} of content vocabulary "
      f"({data['vocab']} lemmas)\n")
    if data["coverage"] < 0.5:
        w("> Тема покрыта корпусом лишь частично: термины вне глоссария придётся "
          "решать по литературе и держать единообразно.\n")

    w("## 1. Section map\n")
    w("| RU block | Canonical | EN heading (corpus convention) |")
    w("|---|---|---|")
    seen = set()
    for b in art.blocks:
        if b.kind != "heading" or b.section in seen:
            continue
        seen.add(b.section)
        w(f"| {b.text} | `{b.section}` | {SECTION_EN_HEADING.get(b.section, '—')} |")
    w("")

    w(f"## 2. Terminology ({len(matched)} corpus terms found)\n")
    w("| RU | EN | In text | Corpus count | Score | Grade |")
    w("|---|---|---|---|---|---|")
    for r in matched[:120]:
        w(f"| {r['ru']} | {r['en']} | {r['freq']} | {r['count']} | "
          f"{r['score']:.2f} | {r['grade']} |")
    w("")

    if figures:
        n_fig = sum(1 for f in figures if f["kind"] == "figure")
        n_tab = sum(1 for f in figures if f["kind"] == "table")
        w(f"## 2b. Figures and tables ({n_fig} figures, {n_tab} tables)\n")
        w("| No | RU caption | EN caption | Labels in EN |")
        w("|---|---|---|---|")
        status = {
            "ok": "перерисован, подписи английские",
            "ru_labels_in_en": "**русские подписи** — перевести",
            "same_image": "**то же изображение** — подписи не переведены",
            "raster_check": "растр — проверить глазами",
            "check": "посмотреть в отчёте",
            "ru_only": "только русская версия — подписи перевести при перерисовке",
        }
        for f in figures:
            cap_ru = f["ru_caption"].replace("|", "/")[:110]
            cap_en = f["en_caption"].replace("|", "/")[:110]
            w(f"| {f['num']}{f['kind'][0]} | {cap_ru} | {cap_en} | {status.get(f['status'], f['status'])} |")
        w("")
    elif openers:
        w("## 2b. Caption phrasing (corpus openers)\n")
        w("| RU | EN | Count |")
        w("|---|---|---|")
        for o in openers[:15]:
            w(f"| {o['ru_first_word']} | {o['en_first_word']} | {o['count']} |")
        w("")

    amb = [r for r in matched if len(r["variants"]) > 1]
    if amb:
        w("## 3. Ambiguous terms — decide once, keep consistent\n")
        w("| RU | Candidates | Best |")
        w("|---|---|---|")
        for r in amb[:40]:
            w(f"| {r['ru']} | {', '.join(r['variants'])} | {r['en']} |")
        w("")

    if refs:
        w("## 4. Reference translations from the corpus\n")
        cur = None
        for r in refs[:80]:
            if r["section"] != cur:
                cur = r["section"]
                w(f"\n### {cur}\n")
            w(f"**RU:** {r['ru_src']}\n")
            w(f"**EN (corpus):** {r['en_tm']}  ")
            w(f"<sub>TM match {r['score']:.1f}, {r['pid']}</sub>\n")

    if data["unknown"]:
        w("\n## 5. Frequent words without a glossary entry (check manually)\n")
        w(", ".join(f"{u['stem']} ({u['count']})" for u in data["unknown"][:20]))
        w("")

    guide = DOCS / "style_guide.md"
    if guide.exists():
        w("\n## 6. Style checklist\n")
        w(f"See `{guide}`. Machine-readable rules: "
          f"`python3 src/lint.py YOUR_EN.md --ru {args.source}`\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"brief -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
