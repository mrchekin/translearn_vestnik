"""Extract figures from the journal PDFs and pair them across languages.

Russian figures are mostly vector plots whose axis labels are text objects;
the English edition often keeps the very same figure (rasterised) with Russian
labels untouched.  For a translator both facts matter: the caption must be
translated, and the picture may need re-labelling.

Output:
  data/figures/<pid>/ru/fig03.png, .../en/fig03.png
  data/figures.jsonl          one record per figure side
  data/figure_pairs.jsonl     one record per paired figure
  out/figures_report.md       contact sheet (RU | EN) with captions and status
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import pymupdf

from corpus import CORPUS, DATA, OUT

FIG_DIR = DATA / "figures"
CAPTION_RE = re.compile(
    r"^(?:\*{0,2})?(Рис\.|Fig\.|Таблица|Table)\s*(\d+)"
    r"([a-zA-Zа-яА-Я]?)(?:[.:]|\s|$)")
CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
PAD_L, PAD_R, PAD_T = 48, 48, 8
MAX_GAP = 30          # pt between stacked graphics that still count as one figure
MAX_ABOVE = 560       # pt above the caption where the figure may start


def page_graphics(page) -> list[tuple[str, pymupdf.Rect]]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] == 1:
            out.append(("img", pymupdf.Rect(b["bbox"])))
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        # running-head rules and table borders are wide and flat: not a figure
        if r.width > 330 and r.height < 25:
            continue
        if r.height < 3 or r.width < 6:
            continue
        out.append(("drw", r))
    return out


def cluster_above(page, cap: pymupdf.Rect) -> pymupdf.Rect | None:
    cands = [(k, r) for k, r in page_graphics(page)
             if r.y1 <= cap.y0 + 4 and cap.y0 - r.y1 < MAX_ABOVE
             and r.x1 > cap.x0 - 80 and r.x0 < cap.x1 + 80]
    if not cands:
        return None
    cands.sort(key=lambda kr: -kr[1].y1)
    union = pymupdf.Rect(cands[0][1])
    changed = True
    while changed:
        changed = False
        for k, r in cands:
            if r.y1 > union.y0 + 2:
                continue
            if union.y0 - r.y1 <= MAX_GAP and r.x1 > union.x0 - 20 \
                    and r.x0 < union.x1 + 20:
                union |= r
                changed = True
    return union


def cluster_below(page, cap: pymupdf.Rect) -> pymupdf.Rect | None:
    cands = [(k, r) for k, r in page_graphics(page)
             if r.y0 >= cap.y1 - 4 and r.y0 - cap.y1 < MAX_ABOVE]
    if not cands:
        return None
    cands.sort(key=lambda kr: kr[1].y0)
    union = pymupdf.Rect(cands[0][1])
    changed = True
    while changed:
        changed = False
        for k, r in cands:
            if r.y0 < union.y1 - 2:
                continue
            if r.y0 - union.y1 <= MAX_GAP and r.x1 > union.x0 - 20 \
                    and r.x0 < union.x1 + 20:
                union |= r
                changed = True
    return union


def caption_blocks(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        text = " ".join(s["text"] for l in b["lines"] for s in l["spans"]).strip()
        m = CAPTION_RE.match(text)
        if m:
            out.append({"kind": ("figure" if m.group(1).startswith(("Рис", "Fig"))
                                 else "table"),
                        "num": int(m.group(2)), "letter": m.group(3) or "",
                        "text": text, "rect": pymupdf.Rect(b["bbox"])})
    return out


def region_for(page, cap: dict) -> pymupdf.Rect | None:
    if cap["kind"] == "figure":
        g = cluster_above(page, cap["rect"])
        if g is None:
            return None
        return pymupdf.Rect(g.x0 - PAD_L, g.y0 - PAD_T,
                            g.x1 + PAD_R, cap["rect"].y0 - 2)
    g = cluster_below(page, cap["rect"])
    if g is None:
        return None
    return pymupdf.Rect(g.x0 - 8, cap["rect"].y1 + 2, g.x1 + 8, g.y1 + 8)


def text_in(page, rect: pymupdf.Rect) -> str:
    parts = []
    for b in page.get_text("dict", clip=rect)["blocks"]:
        if b["type"] != 0:
            continue
        parts.append(" ".join(s["text"] for l in b["lines"] for s in l["spans"]))
    return " ".join(parts).strip()


def render(page, rect: pymupdf.Rect, path: Path, zoom: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect)
    pix.save(path)


def image_digest(page, rect: pymupdf.Rect) -> str:
    """Perceptual hash of the rendered region (0.25x, grey)."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(0.25, 0.25), clip=rect,
                          colorspace=pymupdf.csGRAY)
    return hashlib.sha1(pix.samples).hexdigest()[:16]


def extract_pdf(pdf_path: Path, lang: str, pid: str) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    out = []
    for pno in range(doc.page_count):
        page = doc[pno]
        for cap in caption_blocks(page):
            rect = region_for(page, cap)
            if rect is None:
                continue
            rect = pymupdf.Rect(rect) & page.rect
            # stay inside the type area: no running head, no folio
            rect = pymupdf.Rect(max(rect.x0, 20), max(rect.y0, 54),
                                min(rect.x1, page.rect.width - 20),
                                min(rect.y1, page.rect.height - 38))
            if rect.is_empty or rect.height < 20:
                continue
            txt = text_in(page, rect)
            caption_text = re.sub(r"\s+", " ", cap["text"]).strip()
            cyr = len(CYR.findall(txt))
            lat = len(LAT.findall(txt))
            name = f"{cap['kind'][0]}{cap['num']:02d}{cap['letter']}.png"
            path = FIG_DIR / pid / lang / name
            if cap["kind"] == "figure":
                render(page, rect, path)
            page_png = FIG_DIR / pid / lang / f"page{pno + 1:02d}.png"
            if not page_png.exists():
                render(page, page.rect, page_png, zoom=1.4)
            quality = "caption_only" if cap["kind"] == "table" else "ok"
            body_words = (" the " if lang == "en" else " и ")
            if quality == "caption_only":
                pass
            elif len(txt) > 350 and txt.count(body_words) >= 3:
                quality = "contaminated"
            elif rect.height < 110 or rect.width < 160:
                quality = "partial"
            elif rect.height > page.rect.height * 0.85:
                quality = "page_spanning"
            raster = sum(1 for b in page.get_text("dict", clip=rect)["blocks"]
                         if b["type"] == 1)
            drw = sum(1 for d in page.get_drawings()
                      if pymupdf.Rect(d["rect"]).intersects(rect)
                      and pymupdf.Rect(d["rect"]).get_area() > 4)
            imgs = []
            sizes = []
            for b in page.get_text("dict", clip=rect)["blocks"]:
                if b["type"] == 1:
                    if b.get("image"):
                        imgs.append(hashlib.sha1(b["image"]).hexdigest()[:16])
                    sizes.append([b.get("width", 0), b.get("height", 0)])
            out.append({
                "pid": pid, "lang": lang, "kind": cap["kind"],
                "num": cap["num"], "letter": cap["letter"],
                "page": pno + 1,
                "caption": caption_text,
                "image": str(path.relative_to(DATA)) if cap["kind"] == "figure" else "",
                "bbox": [round(v, 1) for v in rect],
                "text_in_figure": txt[:300],
                "cyrillic_chars": cyr,
                "latin_chars": lat,
                "raster_blocks": raster,
                "vector_blocks": drw,
                "image_hashes": imgs,
                "image_sizes": sizes,
                "digest": image_digest(page, rect),
                "crop_quality": quality,
                "page_png": str(page_png.relative_to(DATA)),
            })
    doc.close()
    return out


def pair_records(records: list[dict]) -> list[dict]:
    by = defaultdict(dict)
    for r in records:
        by[(r["pid"], r["num"], r["letter"], r["kind"])][r["lang"]] = r
    pairs = []
    for key, langs in sorted(by.items()):
        ru, en = langs.get("ru"), langs.get("en")
        if not ru or not en:
            continue
        shared = set(ru.get("image_hashes") or []) & set(en.get("image_hashes") or [])
        if not shared:
            shared = ({tuple(x) for x in ru.get("image_sizes") or []}
                      & {tuple(x) for x in en.get("image_sizes") or []}
                      and {tuple(x) for x in ru.get("image_sizes") or []}
                      & {tuple(x) for x in en.get("image_sizes") or []})
        if key[3] == "table":
            status = "caption_only"
        elif en["cyrillic_chars"] > 0 and en.get("crop_quality") != "contaminated":
            status = "ru_labels_in_en"
        elif shared:
            status = "same_image"
        elif en["raster_blocks"] > 0 and en["vector_blocks"] == 0:
            status = ("raster_check" if len(ru["text_in_figure"]) > 8 else "check")
        elif en.get("crop_quality") in ("contaminated", "partial"):
            status = "check"
        else:
            status = "ok"
        pairs.append({
            "pid": key[0], "num": key[1], "letter": key[2], "kind": key[3],
            "status": status,
            "ru_caption": ru["caption"], "en_caption": en["caption"],
            "ru_image": ru["image"], "en_image": en["image"],
            "ru_page": ru["page"], "en_page": en["page"],
            "ru_text": ru["text_in_figure"], "en_text": en["text_in_figure"],
            "ru_crop": ru.get("crop_quality", ""),
            "en_cyrillic": en["cyrillic_chars"],
        })
    return pairs


def report(pairs: list[dict], path: Path, unpaired: list[dict] | None = None) -> None:
    by_pid = defaultdict(list)
    for p in pairs:
        by_pid[p["pid"]].append(p)
    status_ru = {
        "ru_labels_in_en": "русские подписи внутри английского рисунка — перевести",
        "same_image": "то же изображение, что в русской версии — подписи не переведены",
        "raster_check": "английская версия — растр: подписи нужно проверить глазами",
        "check": "обрезка неполная/с шумом — посмотреть в отчёте",
        "caption_only": "только подпись (таблица — текст)",
        "ru_only": "только русская версия — подписи перевести при перерисовке",
        "ok": "перерисован с английскими подписями",
    }
    lines = ["# Рисунки: русская и английская версии\n",
             "Каждая пара — рисунок из русского PDF и тот же рисунок из английского.\n"]
    for pid in sorted(by_pid):
        lines.append(f"\n## {pid}\n")
        for p in by_pid[pid]:
            lines.append(f"### {p['kind']} {p['num']}{p['letter']} — {status_ru.get(p['status'], p['status'])}\n")
            if p["ru_image"] and p["en_image"]:
                ru_rel = os.path.relpath(DATA / p["ru_image"], path.parent)
                en_rel = os.path.relpath(DATA / p["en_image"], path.parent)
                lines.append(f"| RU (стр. {p['ru_page']}) | EN (стр. {p['en_page']}) |")
                lines.append("|---|---|")
                lines.append(f"| ![]({ru_rel}) | ![]({en_rel}) |")
            lines.append(f"\n**RU:** {p['ru_caption']}\n")
            lines.append(f"**EN:** {p['en_caption']}\n")
            if p["ru_text"]:
                lines.append(f"<sub>RU внутри рисунка: {p['ru_text'][:180]}</sub>\n")
            if p["en_text"]:
                lines.append(f"<sub>EN внутри рисунка: {p['en_text'][:180]}</sub>\n")
    if unpaired:
        lines.append("\n## Не спарено (рисунок найден только в одной версии)\n")
        lines.append("| статья | язык | тип | № |")
        lines.append("|---|---|---|---|")
        for r in unpaired:
            lines.append(f"| {r['pid']} | {r['lang']} | {r['kind']} | "
                         f"{r['num']}{r['letter']} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _first_word(text: str) -> str:
    m = re.match(r"^(?:\*{0,2})?(?:Рис\.|Fig\.|Таблица|Table)\s*\d+[a-zA-Zа-яА-Я]?\s*[.:]?\s*(\S+)",
                 text.strip())
    return m.group(1).lower() if m else ""


def write_caption_tables(pairs: list[dict]) -> None:
    rows = [p for p in pairs if p["kind"] == "figure"]
    with (DATA / "figure_captions.tsv").open("w", encoding="utf-8") as fh:
        fh.write("ru_caption\ten_caption\tpid\tnum\tcrop_quality\n")
        for p in rows:
            fh.write(f"{p['ru_caption']}\t{p['en_caption']}\t{p['pid']}\t"
                     f"{p['num']}\t{p.get('ru_crop', '')}\n")
    # opener dictionary: first word of the caption in both languages
    from collections import Counter, defaultdict
    openers: dict[str, Counter] = defaultdict(Counter)
    for p in rows:
        ru = _first_word(p["ru_caption"])
        en = _first_word(p["en_caption"])
        if ru and en and len(ru) > 3:
            openers[ru][en] += 1
    with (DATA / "caption_openers.tsv").open("w", encoding="utf-8") as fh:
        fh.write("ru_first_word\ten_first_word\tcount\n")
        for ru, c in sorted(openers.items(), key=lambda kv: -sum(kv[1].values())):
            for en, n in c.most_common(3):
                fh.write(f"{ru}\t{en}\t{n}\n")


def main_single(pdf: str, lang: str = "ru", out: str | None = None) -> int:
    """Extract figures from one standalone PDF (no English counterpart)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(pdf)
    pid = path.stem
    records = extract_pdf(path, lang, pid)
    (DATA / f"figures_{pid}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8")
    single = []
    for r in records:
        single.append({
            "pid": pid, "num": r["num"], "letter": r["letter"],
            "kind": r["kind"], "status": "ru_only",
            "ru_caption": r["caption"], "en_caption": "",
            "ru_image": r["image"], "en_image": "",
            "ru_page": r["page"], "en_page": 0,
            "ru_text": r["text_in_figure"], "en_text": "",
            "en_cyrillic": 0, "ru_crop": r.get("crop_quality", ""),
        })
    (DATA / f"figure_pairs_{pid}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in single),
        encoding="utf-8")
    out_path = Path(out) if out else OUT / f"figures_{pid}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Рисунки: {path.name}\n"]
    for r in records:
        q = r.get("crop_quality", "")
        lines.append(f"## {r['kind']} {r['num']}{r['letter']} (стр. {r['page']}, {q})\n")
        if r["image"]:
            rel = os.path.relpath(DATA / r["image"], out_path.parent)
            lines.append(f"![]({rel})\n")
        lines.append(f"**Подпись:** {r['caption']}\n")
        if r["text_in_figure"]:
            lines.append(f"<sub>Текст внутри: {r['text_in_figure'][:200]}</sub>\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(records)} items -> {out_path}")
    for r in records:
        print(f"  {r['kind']} {r['num']}{r['letter']} p{r['page']} "
              f"cyr={r['cyrillic_chars']} q={r.get('crop_quality')}")
    return 0


def main() -> int:
    if "--pdf" in sys.argv:
        pdf = sys.argv[sys.argv.index("--pdf") + 1]
        lang = "ru"
        if "--lang" in sys.argv:
            lang = sys.argv[sys.argv.index("--lang") + 1]
        out = None
        if "--out" in sys.argv:
            out = sys.argv[sys.argv.index("--out") + 1]
        return main_single(pdf, lang, out)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdfs_ru = {p.name.split("_")[0]: p for p in (CORPUS / "rus").glob("*.pdf")}
    pdfs_en = {p.name.split("_")[0]: p for p in (CORPUS / "eng").glob("*.pdf")}
    pids = sorted(set(pdfs_ru) & set(pdfs_en))
    if not pdfs_ru and not pdfs_en:
        print(f"PDF не найдены в {CORPUS / 'rus'} и {CORPUS / 'eng'}: "
              "существующие данные о рисунках сохранены.")
        print("Чтобы извлечь рисунки, положите PDF в work/rus и work/eng "
              "и повторите `python3 src/figures.py`.")
        return 0
    if len(sys.argv) > 1:
        pids = [p for p in pids if p in sys.argv[1:]]

    records = []
    for pid in pids:
        for lang, path in (("ru", pdfs_ru[pid]), ("en", pdfs_en[pid])):
            try:
                recs = extract_pdf(path, lang, pid)
            except Exception as e:  # noqa: BLE001 - one bad PDF must not stop the run
                print(f"  !! {pid} {lang}: {type(e).__name__}: {e}")
                continue
            records.extend(recs)
            figs = sum(1 for r in recs if r["kind"] == "figure")
            tabs = sum(1 for r in recs if r["kind"] == "table")
            print(f"  {pid:22} {lang}: figures={figs:2} tables={tabs:2}")

    pairs = pair_records(records)
    (DATA / "figures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
        encoding="utf-8")
    (DATA / "figure_pairs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pairs),
        encoding="utf-8")
    paired_keys = {(p["pid"], p["num"], p["letter"], p["kind"]) for p in pairs}
    unpaired = [r for r in records
                if (r["pid"], r["num"], r["letter"], r["kind"]) not in paired_keys]
    report(pairs, OUT / "figures_report.md", unpaired)
    write_caption_tables(pairs)
    bad = sum(1 for p in pairs if p["status"] == "ru_labels_in_en")
    ras = sum(1 for p in pairs if p["status"] == "rasterized")
    print(f"\nfigures: {len(records)} sides, {len(pairs)} pairs "
          f"(russian labels in EN: {bad}, rasterized EN: {ras})")
    print(f"-> {DATA / 'figures.jsonl'}\n-> {OUT / 'figures_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
