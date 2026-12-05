"""Inspect downloaded corpora: schemas, row counts, sample rows. Run: env -u PYTHONPATH .venv/bin/python scripts/inspect_data.py"""
import json
from pathlib import Path
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent.parent / "data"

PARQUETS = [
    "pikabu/pikabu_rudataset.parquet",
    "2ch/train-00000-of-00002.parquet",
    "2ch/train-00001-of-00002.parquet",
    "wmt17/ru-en-test.parquet",
    "wmt17/ru-en-validation.parquet",
    "news_commentary/en-ru-train.parquet",
]

def trunc(v, n=120):
    s = str(v).replace("\n", "\\n")
    return s[:n] + ("..." if len(s) > n else "")

for rel in PARQUETS:
    p = BASE / rel
    pf = pq.ParquetFile(p)
    print(f"\n=== {rel} ===")
    print("rows:", pf.metadata.num_rows)
    print("schema:", [(f.name, str(f.type)) for f in pf.schema_arrow])
    batch = next(pf.iter_batches(batch_size=2))
    for row in batch.to_pylist():
        print("  sample:", {k: trunc(v) for k, v in row.items()})

# poetry JSONL check
for rel in ["poetry/russiantrain.json", "poetry/russianvalid.json"]:
    p = BASE / rel
    with open(p, encoding="utf-8") as fh:
        first = json.loads(fh.readline())
        n = 1 + sum(1 for _ in fh)
    print(f"\n=== {rel} === rows: {n}, keys: {list(first.keys())}")
    print("  sample:", trunc(json.dumps(first, ensure_ascii=False), 200))

for rel in ["poetry/testrussian.txt", "poetry/goldrussian.txt"]:
    p = BASE / rel
    lines = p.read_text(encoding="utf-8").splitlines()
    print(f"\n=== {rel} === lines: {len(lines)}; first: {trunc(lines[0])}")