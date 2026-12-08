"""Batch pass over every article in out_md/.

For each article it produces a folder out/<FirstAuthorSurname>/ with:
  00_source_<pid>.md    copy of the Russian source markdown
  01_summary_<pid>.md   sections, coverage, terminology and figure counts
  02_brief_<pid>.md     translation brief
  03_figures_<pid>.md   figure contact sheet (RU | EN) or single-PDF figures
  04_cards_<pid>.md     paragraph-level translation cards

Usage:
    python3 src/run_batch.py [--md-dir out_md] [--pdf-dir in_pdf] [--out out]
                             [--limit N] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from brief import find_terms, load_glossary
from corpus import CORPUS, DATA, OUT, SECTION_ORDER, load_markdown
from figures import extract_pdf, report as figure_report
from names import corpus_map, detect
from terms import RU_STOP
from wordalign import stem, tokenize

ROOT = Path(__file__).resolve().parent.parent


def pid_of(name: str) -> str:
    m = re.match(r"^(S\d{6,}[A-Z]?)", name)
    return m.group(1) if m else name


def find_pdf(pid: str, md_path: Path, pdf_dir: Path) -> Path | None:
    for folder in (pdf_dir, ROOT / "in_pdf", CORPUS / "rus"):
        cand = folder / f"{md_path.stem}.pdf"
        if cand.exists():
            return cand
        hits = sorted(folder.glob(f"{pid}*.pdf"))
        if hits:
            return hits[0]
    return None


def coverage(text: str, index) -> tuple[float, int, int]:
    stems = [stem(t, "ru") for t in tokenize(text)]
    content = [s for s in stems if len(s) >= 4 and s not in RU_STOP]
    freq = Counter(content)
    vocab = [s for s, n in freq.items() if n >= 2]
    hits = find_terms(text, index)
    cover = {k[0] for k in hits}
    covered = sum(1 for s in vocab if s in cover)
    return (covered / max(len(vocab), 1), len(vocab), len(hits))


def figure_pairs_for(pid: str, md_path: Path, pdf_dir: Path,
                     out_dir: Path) -> list[dict]:
    for name in (f"figure_pairs_{pid}.jsonl", "figure_pairs.jsonl"):
        path = DATA / name
        if not path.exists():
            continue
        pairs = [json.loads(l) for l in path.open(encoding="utf-8")]
        pairs = [p for p in pairs if p["pid"] == pid]
        if pairs:
            return pairs
    pdf = find_pdf(pid, md_path, pdf_dir)
    if not pdf:
        return []
    records = extract_pdf(pdf, "ru", pid)
    if not records:
        return []
    (DATA / f"figures_{pid}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8")
    pairs = [{
        "pid": pid, "num": r["num"], "letter": r["letter"], "kind": r["kind"],
        "status": "ru_only", "ru_caption": r["caption"], "en_caption": "",
        "ru_image": r["image"], "en_image": "", "ru_page": r["page"],
        "en_page": 0, "ru_text": r["text_in_figure"], "en_text": "",
        "en_cyrillic": 0, "ru_crop": r.get("crop_quality", ""),
    } for r in records]
    (DATA / f"figure_pairs_{pid}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in pairs),
        encoding="utf-8")
    return pairs


def run(script: str, *args: str) -> None:
    res = subprocess.run([sys.executable, str(ROOT / "src" / script), *args],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"      !! {script}: {res.stderr.strip()[:300]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(ROOT / "out_md"))
    ap.add_argument("--pdf-dir", default=str(CORPUS / "rus"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    md_dir, pdf_dir, out_root = Path(args.md_dir), Path(args.pdf_dir), Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in md_dir.glob("*.md")
                   if not p.name.endswith("_abstract_ru.md"))
    if args.limit:
        files = files[: args.limit]

    index, _ = load_glossary()
    mapping = corpus_map()
    idx_rows = []
    t0 = time.time()

    for n, md in enumerate(files, 1):
        art = load_markdown(md, "ru")
        pid = pid_of(md.stem)
        surname, src = detect(art, md.name, mapping)
        out_dir = out_root / surname
        out_dir.mkdir(parents=True, exist_ok=True)

        target = out_dir / f"01_summary_{pid}.md"
        if target.exists() and not args.force:
            print(f"[{n}/{len(files)}] {surname:16} {pid:16} skip (done)")
            idx_rows.append({"surname": surname, "pid": pid, "title": art.title,
                             "folder": str(out_dir.relative_to(ROOT)),
                             "skip": True})
            continue

        text = " ".join(b.text for b in art.blocks if b.kind in ("para", "caption"))
        cov, vocab, hits = coverage(text, index)
        sents = len(art.body_sentences())
        sections = [s for s in SECTION_ORDER if any(b.section == s for b in art.blocks)]
        shutil.copyfile(md, out_dir / f"00_source_{pid}.md")

        run("brief.py", str(md), "-o", str(out_dir / f"02_brief_{pid}.md"))
        run("cards.py", str(md), "-o", str(out_dir / f"04_cards_{pid}.md"))

        pairs = figure_pairs_for(pid, md, pdf_dir, out_dir)
        if pairs:
            figure_report(pairs, out_dir / f"03_figures_{pid}.md")
        figs = sum(1 for p in pairs if p["kind"] == "figure")
        tabs = sum(1 for p in pairs if p["kind"] == "table")

        en_hits = sorted((CORPUS / "eng_comp").glob(f"{pid}*.md"))
        en_ref = en_hits[0] if en_hits else None
        en_note = (f"`{en_ref}`" if en_ref
                   else "нет опубликованного перевода")
        lines = [
            f"# {surname} — {pid}\n",
            f"**Заголовок (RU):** {art.title}  ",
            f"**Исходник:** `{md}`  ",
            f"**Автор для папки:** {surname} ({src})\n",
            "## Профиль статьи\n",
            "| параметр | значение |",
            "|---|---|",
            f"| блоков | {len(art.blocks)} |",
            f"| предложений | {sents} |",
            f"| разделов | {len(sections)}: {', '.join(sections)} |",
            f"| покрытие корпуса | {cov:.0%} ({vocab} лемм) |",
            f"| терминов из глоссария | {hits} |",
            f"| рисунков / таблиц | {figs} / {tabs} |",
            f"| английский эталон | {en_note} |",
            "",
            "## Файлы\n",
            f"- `00_source_{pid}.md` — копия русского исходника",
            f"- `02_brief_{pid}.md` — бриф: разделы, термины, опорные переводы",
            f"- `04_cards_{pid}.md` — карточки по абзацам",
        ]
        if pairs:
            lines.append(f"- `03_figures_{pid}.md` — рисунки и подписи RU/EN")
        tr = sorted(out_dir.glob(f"05_translation_{pid}*_en.md"))
        if tr:
            n_words = len(tr[0].read_text(encoding="utf-8").split())
            lines.append(f"- `{tr[0].name}` — перевод ({n_words} слов)")
        lines.append("")
        if cov < 0.5:
            lines.append("> Покрытие корпуса ниже 50%: часть терминов вне глоссария.")
        (out_dir / f"01_summary_{pid}.md").write_text("\n".join(lines), encoding="utf-8")

        idx_rows.append({"surname": surname, "pid": pid, "title": art.title,
                         "folder": str(out_dir.relative_to(ROOT)),
                         "coverage": cov, "figures": figs,
                         "en_ref": bool(en_ref)})
        print(f"[{n}/{len(files)}] {surname:16} {pid:16} "
              f"cov={cov:.0%} figs={figs} sents={sents}")

    # index of the run: merge with whatever earlier runs recorded
    index_path = out_root / "INDEX.md"
    merged: dict[str, dict] = {}
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("| "):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 6 or cells[0] in ("статья",):
                continue
            merged[cells[0]] = {"pid": cells[0], "surname": cells[1],
                                "coverage": cells[2], "figures": cells[3],
                                "en_ref": cells[4] == "да",
                                "folder": cells[5].strip("`")}
    for r in idx_rows:
        cov = f"{r['coverage']:.0%}" if "coverage" in r else r.get("cov", "—")
        merged[r["pid"]] = {"pid": r["pid"], "surname": r["surname"],
                            "coverage": cov, "figures": r.get("figures", "—"),
                            "en_ref": r.get("en_ref", False),
                            "folder": r["folder"]}
    idx_rows = [merged[k] for k in sorted(merged)]

    lines = ["# Прогон статей\n",
             f"Всего статей: {len(idx_rows)}. Папки — по фамилии первого автора.\n",
             "| статья | автор | покрытие | рис. | EN-эталон | папка |",
             "|---|---|---|---|---|---|"]
    for r in idx_rows:
        raw = r.get("coverage", "—")
        cov = f"{raw:.0%}" if isinstance(raw, (int, float)) else (raw or "—")
        en = "да" if r.get("en_ref") else "—"
        lines.append(f"| {r['pid']} | {r['surname']} | {cov} | "
                     f"{r.get('figures', '—')} | {en} | `{r['folder']}` |")
    (out_root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nprocessed {len(files)} articles in {time.time() - t0:.0f}s "
          f"(index: {len(idx_rows)}) -> {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
