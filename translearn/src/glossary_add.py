"""Add or edit one term in the master glossary.

Examples:
    python3 src/glossary_add.py "растительный опад" "plant litter" --alt litterfall
    python3 src/glossary_add.py "короед-типограф" "European spruce bark beetle" \
        --note "Ips typographus; в корпусе не встречался"
    python3 src/glossary_add.py "опадоуловитель" "litter trap" --status manual
    python3 src/glossary_add.py "почв" "soil" --status verified   # подтвердить
    python3 src/glossary_add.py "неверный термин" "" --status rejected
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys

from corpus import MASTER_GLOSSARY
from glossary_merge import SCHEMA, read_tsv, write_tsv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ru")
    ap.add_argument("en", nargs="?", default="")
    ap.add_argument("--alt", default="", help="альтернативные переводы через ;")
    ap.add_argument("--note", default="")
    ap.add_argument("--status", default="manual",
                    choices=["manual", "verified", "rejected"])
    args = ap.parse_args()

    rows = read_tsv(MASTER_GLOSSARY)
    by_key = {r["ru"].strip().lower(): r for r in rows}
    key = args.ru.strip().lower()
    today = dt.date.today().isoformat()

    cur = by_key.get(key)
    if cur is None:
        row = {f: "" for f in SCHEMA}
        row.update({"ru": args.ru.strip(), "en": args.en.strip(),
                    "count": "0", "score": "1.0", "df": "0", "grade": "M",
                    "alt_en": args.alt, "source": "manual",
                    "status": args.status, "note": args.note,
                    "updated": today})
        rows.append(row)
        action = "added"
    else:
        if args.en.strip():
            old = cur.get("en", "")
            if old and old.strip().lower() != args.en.strip().lower():
                alts = {a for a in (cur.get("alt_en") or "").split(";") if a}
                alts.add(old.strip())
                cur["alt_en"] = ";".join(sorted(alts))
            cur["en"] = args.en.strip()
        if args.alt:
            alts = {a for a in (cur.get("alt_en") or "").split(";") if a}
            alts |= {a.strip() for a in args.alt.split(";") if a.strip()}
            cur["alt_en"] = ";".join(sorted(alts))
        if args.note:
            cur["note"] = args.note
        cur["status"] = args.status
        cur["source"] = "corpus+manual" if cur.get("count") not in ("", "0") else "manual"
        cur["updated"] = today
        action = "updated"

    write_tsv(MASTER_GLOSSARY, sorted(rows, key=lambda r: r["ru"].lower()))
    print(f"{action}: {args.ru} -> {args.en or '(rejected)'} "
          f"[{args.status}] in {MASTER_GLOSSARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
