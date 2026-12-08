"""Maintain the master glossary.

The master glossary (data/master_glossary.tsv) is the single file the tools
read.  It is the join of two sources:

  * the corpus-mined glossary (data/glossary.tsv), refreshed on every rebuild;
  * manual edits: verified canonical terms, hand-added terms that the corpus
    does not cover, and rejected terms that must not be used.

Merge rules
-----------
1. Rows with status manual / verified / rejected are never overwritten.
2. If the corpus proposes a different English for a verified term, the manual
   form stays canonical and the corpus variant goes to ``alt_en``.
3. Auto rows are refreshed (count/score/df/grade) on every run.
4. New corpus terms are appended as auto.
5. ``--prune`` drops auto rows that the current corpus no longer supports;
   ``--rebuild`` re-derives all auto rows from scratch (manual rows kept).

Usage:
    python3 src/glossary_merge.py            # merge in the fresh corpus data
    python3 src/glossary_merge.py --rebuild  # re-derive auto rows
    python3 src/glossary_merge.py --prune    # also drop stale auto rows
    python3 src/glossary_merge.py --report   # print the merged glossary summary
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

from corpus import DATA, MASTER_GLOSSARY

SCHEMA = ["ru", "en", "count", "score", "df", "grade", "section",
          "alt_en", "source", "status", "note", "updated"]
MANUAL_STATUSES = ("manual", "verified", "rejected")
MINED = DATA / "glossary.tsv"


def read_tsv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="\t")]


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA, delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SCHEMA})


def key(row: dict) -> str:
    return row["ru"].strip().lower()


def merge(mined: list[dict], master: list[dict], today: str,
          rebuild: bool = False, prune: bool = False):
    out: dict[str, dict] = {}
    stats: Counter = Counter()

    for r in master:
        k = key(r)
        if r.get("status") in MANUAL_STATUSES:
            out[k] = dict(r)
            stats[f"keep_{r['status']}"] += 1
        elif not rebuild:
            out[k] = dict(r)

    mined_keys = {key(m) for m in mined}
    if prune:
        for k in list(out):
            if out[k].get("status") == "auto" and k not in mined_keys:
                del out[k]
                stats["pruned"] += 1

    grouped: dict[str, list[dict]] = {}
    for m in mined:
        grouped.setdefault(key(m), []).append(m)

    for k, items in grouped.items():
        cur = out.get(k)
        if cur is not None and cur.get("status") == "rejected":
            stats["skipped_rejected"] += 1
            continue
        best = max(items, key=lambda r: (r.get("grade") == "A",
                                         int(r.get("count") or 0),
                                         float(r.get("score") or 0)))
        variants = {i["en"].strip() for i in items
                    if i.get("en", "").strip()
                    and int(i.get("count") or 0) >= 3
                    and float(i.get("score") or 0) >= 0.35}

        if cur is not None and cur.get("status") in ("manual", "verified"):
            alts = {a for a in (cur.get("alt_en") or "").split(";") if a}
            alts |= {v for v in variants
                     if v.lower() != cur["en"].strip().lower()}
            cur["alt_en"] = ";".join(sorted(alts)[:5])
            for f in ("count", "score", "df"):
                cur[f] = best.get(f, cur.get(f, ""))
            cur["source"] = "corpus+manual"
            cur["updated"] = today
            stats["evidence_updated"] += 1
            continue

        alts = sorted(v for v in variants
                      if v.lower() != best["en"].strip().lower())[:5]
        if cur is None:
            row = {f: best.get(f, "") for f in
                   ("ru", "en", "count", "score", "df", "grade", "section")}
            row.update({"alt_en": ";".join(alts), "source": "corpus",
                        "status": "auto", "note": "", "updated": today})
            out[k] = row
            stats["added"] += 1
        else:
            changed = cur.get("en", "").strip().lower() != best["en"].strip().lower()
            for f in ("en", "count", "score", "df", "grade", "section"):
                cur[f] = best.get(f, cur.get(f, ""))
            cur["alt_en"] = ";".join(alts)
            cur["status"] = "auto"
            cur["source"] = "corpus"
            cur["updated"] = today
            stats["updated_changed" if changed else "refreshed"] += 1

    rows = sorted(out.values(), key=lambda r: r["ru"].lower())
    return rows, stats


def summary(rows: list[dict]) -> Counter:
    return Counter(r.get("status") or "auto" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="re-derive all auto rows from the corpus")
    ap.add_argument("--prune", action="store_true",
                    help="drop auto rows the corpus no longer supports")
    ap.add_argument("--report", action="store_true",
                    help="only print the summary of the existing master")
    args = ap.parse_args()

    today = dt.date.today().isoformat()
    if args.report:
        rows = read_tsv(MASTER_GLOSSARY)
        if not rows:
            print("master glossary not built yet")
            return 1
        print(f"{MASTER_GLOSSARY}: {len(rows)} rows")
        for st, n in sorted(summary(rows).items()):
            print(f"  {st:10} {n}")
        return 0

    mined = read_tsv(MINED)
    if not mined:
        print(f"no mined glossary at {MINED}; run src/terms.py first")
        return 1
    master = read_tsv(MASTER_GLOSSARY)
    rows, stats = merge(mined, master, today, args.rebuild, args.prune)
    write_tsv(MASTER_GLOSSARY, rows)

    # reverse index for the QA tools (English -> Russian)
    rev = {}
    for r in rows:
        if r.get("status") == "rejected":
            continue
        rev.setdefault(r["en"].lower(), []).append(r)
    with (DATA / "glossary_reverse.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["en", "ru", "count", "score", "grade", "status"])
        for en in sorted(rev):
            for r in sorted(rev[en], key=lambda x: -int(x.get("count") or 0)):
                w.writerow([r["en"], r["ru"], r.get("count", ""), r.get("score", ""),
                            r.get("grade", ""), r.get("status", "")])

    print(f"master glossary -> {MASTER_GLOSSARY}")
    print(f"  rows: {len(rows)}  " + "  ".join(
        f"{st}={n}" for st, n in sorted(summary(rows).items())))
    changed = {k: v for k, v in stats.items() if v}
    print("  merge:", ", ".join(f"{k}={v}" for k, v in sorted(changed.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
