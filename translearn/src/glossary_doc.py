"""Render docs/glossary.md: a curated, human-readable view of data/glossary.tsv."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

from corpus import DOCS, glossary_file


def load() -> list[dict]:
    rows = []
    with glossary_file().open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["count"] = int(r["count"])
            r["score"] = float(r["score"])
            r["df"] = int(r["df"])
            rows.append(r)
    return rows


def main() -> int:
    rows = load()
    rows = [r for r in rows if r.get("status") != "rejected"]
    grade_a = [r for r in rows if r["grade"] == "A"]
    core = sorted(grade_a, key=lambda r: -r["count"])[:120]
    core_keys = {(r["ru"], r["en"]) for r in core}
    spread = sorted([r for r in grade_a if (r["ru"], r["en"]) not in core_keys],
                    key=lambda r: (-r["df"], -r["count"]))[:120]

    lines = []
    w = lines.append
    w("# Двуязычный глоссарий translearn\n")
    manual = [r for r in rows if r.get("status") in ("manual", "verified")]
    w(f"Всего пар: **{len(rows)}**, из них класса A (подтверждены частотой и "
      f"разбросом по статьям): **{len(grade_a)}**, ручных/подтверждённых: "
      f"**{len(manual)}**.\n")
    w("Класс A: частота ≥ 5, согласованность ≥ 0,70, встречается ≥ чем в 2 статьях. "
      "Класс B: частота ≥ 3, согласованность ≥ 0,50. C — редкие, для справки.\n")
    w("Источник: `data/master_glossary.tsv` — сводный глоссарий "
      "(корпус + ручные правки); пересобирается `python3 src/glossary_merge.py`. "
      "Обратный индекс: `data/glossary_reverse.tsv`.\n")

    if manual:
        w("## Ручные и подтверждённые термины (зафиксированы)\n")
        w("| RU | EN | Альтернативы | Статус |")
        w("|---|---|---|---|")
        for r in sorted(manual, key=lambda x: x["ru"]):
            w(f"| {r['ru']} | {r['en']} | {r.get('alt_en', '')} | {r.get('status', '')} |")
        w("")

    w("## Ядро: самые частые термины\n")
    w("| RU | EN | Вхождений | Статей |")
    w("|---|---|---|---|")
    for r in core:
        w(f"| {r['ru']} | {r['en']} | {r['count']} | {r['df']} |")
    w("")

    w("## Межстатейные термины (встречаются в наибольшем числе статей)\n")
    w("| RU | EN | Вхождений | Статей |")
    w("|---|---|---|---|")
    for r in spread:
        w(f"| {r['ru']} | {r['en']} | {r['count']} | {r['df']} |")
    w("")

    w("## Как пользоваться\n")
    w("1. `python3 src/brief.py статья_ru.md -o out/brief.md` — бриф по конкретной "
      "статье: какие термины из глоссария в ней встречаются и как их переводили.\n")
    w("2. Перевод ведётся с опорой на бриф и опорные переводы из памяти.\n")
    w("3. `python3 src/lint.py перевод_en.md --ru статья_ru.md` — проверка.\n")

    docs = DOCS
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "glossary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {docs / 'glossary.md'} ({len(rows)} rows, {len(core)}+{len(spread)} shown)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
