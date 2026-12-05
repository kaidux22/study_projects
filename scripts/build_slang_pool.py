"""Build a zoomer-slang candidate pool from Pikabushnik + 2ch.

Filters: Russian, length 30-400 chars, >=1 slang-dictionary hit, no profanity
(heuristic root filter), exact dedup. Samples disjoint generation/holdout splits.

Run: env -u PYTHONPATH .venv/bin/python scripts/build_slang_pool.py
Config via CLI args (no hardcoded paths beyond repo-relative defaults).
"""
import argparse
import csv
import itertools
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent

# Dictionary entries that are standard literary Russian or generic
# interjections, NOT zoomer/internet style markers — excluded from density
# counting to avoid inflating hits on neutral text (curated, see notebook).
SLANG_EXCLUDE = {
    "ага", "апокалипсис", "блогер", "вау", "вообще", "вот именно", "вот это да",
    "гений", "да ладно", "да ну", "давай", "досадно", "жаль", "зря", "контент",
    "красиво", "красотка", "ладненько", "ладно", "лады", "легенда", "может",
    "мощно", "неплохо", "ну", "ну и", "ну и ладно", "ну нет", "ну ок",
    "ну ты даёшь", "обидно", "ого", "ого-го", "ок", "ок ок", "окей", "плачу",
    "пока", "понял", "правда что ли", "серьёзно", "уважение", "увы", "угу",
    "угу-угу", "ужас", "ура", "факты", "фу", "фу-фу", "фу-фу-фу", "хм", "чао",
    "чистая правда", "шик", "шикарно", "это я", "я так и знал", "ясно",
}

# Profanity roots: strong roots matched anywhere in a token, weak roots only
# at token start (avoids false positives like "тебя" for "еб").
MAT_CONTAINS = ("пизд", "хуй", "хуе", "хуё", "бляд", "залуп", "дроч", "гандон",
                "пидор", "пидр", "мудак", "мудил", "сука", "сучк", "уеб", "заеб",
                "наеб", "объеб", "поеб", "выеб", "отъеб", "ебан", "ебуч", "ебнут",
                "ёбан", "ёбуч", "ебл", "еби", "ебу", "ебн", "ебаш", "ебос",
                "херн", "херов", "хрен", "сран", "ссан", "говн", "гавн", "дерьм",
                "минет", "отсос", "долбо", "дебил", "даун", "чмо", "лох")
MAT_STARTS = ("еб", "ёб", "бля", "суц", "пиз")

WS = re.compile(r"\s+")
TOKEN = re.compile(r"[а-яёa-z0-9]+")
# 'еб' inside употребление/потребление/требовать/истребление is NOT mat
TREB = re.compile(r"треб")


def norm(text: str) -> str:
    return WS.sub(" ", text.lower().replace("ё", "е")).strip()


def has_mat(text: str) -> bool:
    for tok in TOKEN.findall(text.lower().replace("ё", "е")):
        stems = MAT_CONTAINS
        if TREB.search(tok):
            stems = tuple(r for r in MAT_CONTAINS if not r.startswith(("еб", "ёб")))
        if any(r in tok for r in stems):
            return True
        if any(tok.startswith(r) for r in MAT_STARTS) and len(tok) > 3:
            return True
    return False


def load_slang(path: Path):
    """Return (exact_terms, match_set, multiword_terms).

    match_set adds all prefixes of length >=4 so inflected forms hit
    (краша -> краш, лайкать -> лайк) without per-term loops.
    """
    terms = set()
    with open(path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            term = norm(row["acronym"])
            if term and term not in SLANG_EXCLUDE:
                terms.add(term)
    single = {t for t in terms if " " not in t}
    multi = sorted(t for t in terms if " " in t)
    match = set(single)
    for t in single:
        if len(t) >= 4:
            for k in range(4, len(t) + 1):
                match.add(t[:k])
    return single, match, multi


def slang_hits(text: str, single: set, match: set, multi: list) -> list:
    ntext = norm(text)
    toks = TOKEN.findall(ntext)
    hits = [t for t in toks if t in match]
    hits += [m for m in multi if m in ntext]
    return hits


def iter_pikabu(path: Path):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=8192, columns=["user", "assistant", "u_lang", "a_lang"]):
        for row in batch.to_pylist():
            for side, lang in (("user", "u_lang"), ("assistant", "a_lang")):
                if row.get(lang) == "ru" and row.get(side):
                    yield "pikabu", row[side]


def iter_2ch(paths):
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=512, columns=["conversation", "board_name"]):
            for row in batch.to_pylist():
                for post in row.get("conversation") or []:
                    content = (post or {}).get("content")
                    if content:
                        yield f"2ch/{row.get('board_name','?')}", content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pikabu", default=str(REPO / "data/pikabu/pikabu_rudataset.parquet"))
    ap.add_argument("--dvach", nargs="+", default=sorted(str(p) for p in (REPO / "data/2ch").glob("*.parquet")))
    ap.add_argument("--slang", default=str(REPO / "data/slang/slang_ru.csv"))
    ap.add_argument("--out", default=str(REPO / "data/slang_pool"))
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=400)
    ap.add_argument("--min-hits", type=int, default=1)
    ap.add_argument("--n-generate", type=int, default=20000)
    ap.add_argument("--n-holdout", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    single, match, multi = load_slang(Path(args.slang))
    print(f"slang terms: {len(single)} single + {len(multi)} multiword")

    seen = set()
    pool = []
    stats = {"total": 0, "len": 0, "mat": 0, "noslang": 0, "dup": 0, "kept": 0}
    sources = itertools.chain(
        iter_pikabu(Path(args.pikabu)),
        iter_2ch([Path(p) for p in args.dvach]),
    )
    for src, text in sources:
        stats["total"] += 1
        text = WS.sub(" ", text).strip()
        if not (args.min_len <= len(text) <= args.max_len):
            stats["len"] += 1
            continue
        key = norm(text)
        if key in seen:
            stats["dup"] += 1
            continue
        if has_mat(text):
            stats["mat"] += 1
            continue
        hits = slang_hits(text, single, match, multi)
        if len(hits) < args.min_hits:
            stats["noslang"] += 1
            continue
        seen.add(key)
        pool.append({"source": src, "text": text, "slang_hits": hits, "n_hits": len(hits)})
        stats["kept"] += 1
        if stats["total"] % 200000 == 0:
            print(f"  processed {stats['total']}, kept {stats['kept']}", flush=True)

    print("stats:", json.dumps(stats, ensure_ascii=False))
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    need = args.n_generate + args.n_holdout
    if len(pool) < need:
        raise SystemExit(f"pool too small: {len(pool)} < {need}")
    holdout = pool[: args.n_holdout]
    generate = pool[args.n_holdout : need]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("holdout", holdout), ("generate", generate)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in part:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(part)} -> {out / (name + '.jsonl')}")
    # keep full pool for reproducibility/analysis (gitignored)
    with open(out / "pool_full.jsonl", "w", encoding="utf-8") as fh:
        for row in pool:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("pool_full:", len(pool))


if __name__ == "__main__":
    main()