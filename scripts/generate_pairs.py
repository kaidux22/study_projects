"""Generate neutral->zoomer training pairs via LLM normalization.

Target side = real slang post (from build_slang_pool.py).
Source side = LLM rewrite into neutral Russian (meaning preserved).
Resumable: appends to pairs.jsonl, skips already-processed indices.

Run:
  set -a; . ~/.hermes/.env; set +a
  env -u PYTHONPATH .venv/bin/python scripts/generate_pairs.py --limit 20   # smoke
  env -u PYTHONPATH .venv/bin/python scripts/generate_pairs.py              # full
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from build_slang_pool import has_mat, load_slang, norm, slang_hits  # noqa: E402

PROMPT = (
    "Перепиши текст ниже нейтральным литературным русским языком. "
    "Сохрани смысл, все факты и примерный объём. Убери сленг, интернет-выражения, "
    "грубость и излишнюю эмоциональность, но не добавляй ничего нового. "
    "Ответь только переписанным текстом, без пояснений и кавычек.\n\nТекст: {text}"
)
REFUSAL = re.compile(
    r"(извините|не могу|не стану|как (ии|ai|языковая модель)|отказываюсь|"
    r"неприемлем|оскорбительн|извини)", re.I)
WS = re.compile(r"\s+")
RE_REPLY = re.compile(r">>\d+\s*")  # forum reply markers, not style content


def call_api(base_url, key, model, text, timeout=90, retries=6):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(text=text)}],
        "temperature": 0.3,
        "max_tokens": 600,
    }).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions", data=body,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            return d["choices"][0]["message"]["content"].strip(), None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                ra = e.headers.get("Retry-After")
                delay = float(ra) if ra and ra.isdigit() else min(60, 5 * 2 ** attempt)
                time.sleep(delay + random.random() * 2)
                continue
            return None, f"http_{e.code}"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            return None, f"err_{type(e).__name__}"
    return None, "retries_exhausted"


def check_pair(orig, neutral, single, match, multi):
    """Quality gate; returns reason string or None if OK."""
    if not neutral:
        return "empty"
    neutral = WS.sub(" ", neutral).strip().strip('"«»')
    if REFUSAL.search(neutral):
        return "refusal"
    cyr = sum("а" <= c <= "я" or c == "ё" for c in neutral.lower())
    if cyr / max(len(neutral), 1) < 0.5:
        return "not_russian"
    ratio = len(neutral) / max(len(orig), 1)
    if not (0.4 <= ratio <= 2.5):
        return f"len_ratio_{ratio:.2f}"
    if norm(neutral) == norm(orig):
        return "unchanged"
    if has_mat(neutral):
        return "mat_in_neutral"
    hits_out = len(slang_hits(neutral, single, match, multi))
    hits_in = len(slang_hits(orig, single, match, multi))
    if hits_out > max(1, hits_in // 2):
        return f"slang_remains_{hits_out}/{hits_in}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(REPO / "data/slang_pool/generate.jsonl"))
    ap.add_argument("--out", default=str(REPO / "data/synthetic/full"))
    ap.add_argument("--slang", default=str(REPO / "data/slang/slang_ru.csv"))
    ap.add_argument("--base-url", default="https://litellm-proxy.ai.yadro.com/v1")
    ap.add_argument("--model", default="DeepSeek-V4-Flash")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    key = os.environ.get("YADRO_API_KEY")
    if not key:
        raise SystemExit("YADRO_API_KEY not set (source ~/.hermes/.env)")

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs_path = out / "pairs.jsonl"
    rejects_path = out / "rejects.jsonl"

    done = set()
    if pairs_path.exists():
        with open(pairs_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["idx"])
                except Exception:
                    pass
    todo = [(i, r) for i, r in enumerate(rows) if i not in done]
    print(f"total {len(rows)}, already done {len(done)}, todo {len(todo)}", flush=True)

    single, match, multi = load_slang(Path(args.slang))
    stats = {"ok": 0, "reject": 0, "api_err": 0}
    lock_write = __import__("threading").Lock()
    t0 = time.time()

    def work(item):
        i, row = item
        row["text"] = WS.sub(" ", RE_REPLY.sub("", row["text"])).strip()
        neutral, err = call_api(args.base_url, key, args.model, row["text"])
        if err:
            return i, row, None, err
        reason = check_pair(row["text"], neutral, single, match, multi)
        return i, row, neutral, reason

    with open(pairs_path, "a", encoding="utf-8") as pf, \
         open(rejects_path, "a", encoding="utf-8") as rf, \
         ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(work, it) for it in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            i, row, neutral, reason = fut.result()
            with lock_write:
                if reason is None:
                    assert neutral is not None
                    pf.write(json.dumps({
                        "idx": i, "source": WS.sub(" ", neutral).strip(),
                        "target": row["text"], "origin": row["source"],
                        "slang_hits": row["slang_hits"],
                    }, ensure_ascii=False) + "\n")
                    pf.flush()
                    stats["ok"] += 1
                else:
                    rf.write(json.dumps({
                        "idx": i, "target": row["text"], "neutral": neutral,
                        "reason": reason, "origin": row["source"],
                    }, ensure_ascii=False) + "\n")
                    rf.flush()
                    stats["api_err" if reason and reason.startswith(("http_", "err_", "retries")) else "reject"] += 1
            if n % 200 == 0:
                rate = n / (time.time() - t0)
                eta = (len(todo) - n) / max(rate, 1e-9) / 60
                print(f"{n}/{len(todo)} ok={stats['ok']} rej={stats['reject']} "
                      f"err={stats['api_err']} rate={rate:.1f}/s eta={eta:.0f}min", flush=True)
    print("FINAL", json.dumps(stats), f"elapsed={(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()