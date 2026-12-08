"""Paragraph-level translation cards.

The brief says what the corpus knows about the article; the cards turn that
into a working sequence: one card per paragraph with the source text, the
validated terminology for that paragraph, reference translations of similar
sentences and the section-specific style constraint.

Usage:
    python3 src/cards.py статья_ru.md [-o out/cards.md] [--section abstract,intro]
                            [--limit N] [--refs 2] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from brief import find_terms, load_glossary
from corpus import DATA, OUT, SECTION_ORDER, load_markdown
from tm import TM
from wordalign import stem, tokenize

STYLE_HINT = {
    "abstract": "8–10 предложений, без ссылок; прошедшее время для работ, "
                "настоящее для выводов; формат `**Abstract** —`.",
    "keywords": "`**Keywords:**` + 5–6 терминов через запятую, строчными.",
    "intro": "прошедшее/настоящее; пассив умеренный (0.44 на предложение); "
             "ссылки скобочные `(Автор, год)`.",
    "methods": "прошедшее время + пассив (0.64 пассива на предложение); "
               "объекты, приборы, дозы — точно по числам.",
    "results": "прошедшее время, активные глаголы (пассив 0.29); "
               "ссылки на `Fig. N` / `Table N`.",
    "discussion": "настоящее время для интерпретации (0.39 пассива), "
                  "сопоставление с литературой.",
    "conclusion": "настоящее/прошедшее, без новых данных; `CONCLUSIONS`.",
}


def words(text: str) -> int:
    return len([w for w in text.split() if re.search(r"[а-яёa-z]", w, re.I)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-o", "--out")
    ap.add_argument("--section", default="", help="через запятую: abstract,intro,...")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refs", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    art = load_markdown(args.source, "ru")
    index, _ = load_glossary()
    tm = TM()
    pid = re.match(r"^(S\d{6,})", art.name)
    pid = pid.group(1) if pid else art.name
    sections = {s.strip() for s in args.section.split(",") if s.strip()}

    paras = [b for b in art.blocks
             if b.kind == "para" and b.section not in ("front", "references")
             and len(b.text) > 40 and (not sections or b.section in sections)]
    if args.limit:
        paras = paras[: args.limit]

    cards = []
    lock: dict[tuple, dict] = {}
    for i, b in enumerate(paras, 1):
        hits = find_terms(b.text, index)
        terms = []
        for key, freq in hits.items():
            cands = index[key]
            best = max(cands, key=lambda r: (r.get("status") in ("manual", "verified"),
                                             r["grade"] == "A", r["score"], r["count"]))
            if key not in lock:
                lock[key] = best
            terms.append({
                "ru": best["ru"], "en": best["en"], "grade": best["grade"],
                "count": best["count"], "freq": freq,
                "alts": sorted({c["en"] for c in cands} - {best["en"]}),
            })
        terms.sort(key=lambda t: (-t["freq"], t["grade"] not in ("A", "M"),
                                  -t["count"]))

        covered = {k[0] for k in hits}
        unknown = Counter()
        for t in tokenize(b.text):
            st = stem(t, "ru")
            if len(st) >= 6 and re.fullmatch(r"[а-яё\-]+", st) and st not in covered:
                unknown[st] += 1

        refs = []
        for score, d in tm.search(b.text, args.refs):
            if d["pid"] == pid:
                continue
            refs.append({"score": score, "ru": d["ru"], "en": d["en"]})

        cards.append({
            "n": i, "section": b.section, "words": words(b.text),
            "ru": b.text, "terms": terms[:14], "unknown": unknown.most_common(6),
            "refs": refs,
        })

    data = {"source": str(args.source), "pid": pid, "title": art.title,
            "cards": cards, "lock": [
                {"ru": v["ru"], "en": v["en"], "grade": v["grade"],
                 "count": v["count"]} for v in lock.values()]}

    out = Path(args.out) if args.out else OUT / f"cards_{art.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.json:
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"cards -> {out}")
        return 0

    L = []
    w = L.append
    w(f"# Translation cards: {art.name}\n")
    w(f"**Title (RU):** {art.title}  ")
    w(f"**Cards:** {len(cards)} | **Terms locked:** {len(lock)}\n")

    w("## Terminology lock\n")
    w("Зафиксировать до перевода; далее — только так. Термины даны по корпусу "
      "и проверяются по контексту: если вариант не подходит по смыслу, "
      "смотрите альтернативы и опорные переводы.\n")
    w("| RU | EN | Grade | Вхождений |")
    w("|---|---|---|---|")
    for v in sorted(lock.values(), key=lambda x: -x["count"])[:60]:
        w(f"| {v['ru']} | {v['en']} | {v['grade']} | {v['count']} |")
    w("")

    for c in cards:
        sec_order = SECTION_ORDER.index(c["section"]) if c["section"] in SECTION_ORDER else 99
        w(f"\n---\n\n## Card {c['n']} · `{c['section']}` · {c['words']} слов\n")
        w(f"**RU:** {c['ru']}\n")
        if c["terms"]:
            parts = []
            for t in c["terms"]:
                alt = f" (альт.: {', '.join(t['alts'][:3])})" if t["alts"] else ""
                parts.append(f"`{t['ru']}` → **{t['en']}**{alt} [{t['grade']}]")
            w("**Термины:** " + " · ".join(parts) + "\n")
        if c["unknown"]:
            w("**Без глоссария:** " + ", ".join(f"{s} ({n})" for s, n in c["unknown"]) + "\n")
        if c["refs"]:
            w("**Опорные переводы:**\n")
            for r in c["refs"]:
                w(f"- RU: {r['ru'][:300]}")
                w(f"  EN: {r['en'][:300]}  <sub>TM {r['score']:.1f}</sub>")
            w("")
        hint = STYLE_HINT.get(c["section"])
        if hint:
            w(f"**Стиль:** {hint}\n")

    out.write_text("\n".join(L), encoding="utf-8")
    print(f"cards -> {out} ({len(cards)} cards, {len(lock)} terms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
