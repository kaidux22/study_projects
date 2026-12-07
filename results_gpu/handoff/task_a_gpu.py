# -*- coding: utf-8 -*-
"""Задача A (lab5 handoff): poetry-ft + base mBART-50 на GPU, fp16 (VRAM 4 ГБ < 16 ГБ).
Протокол: HANDOFF_LAB5_GPU.md + notebooks/lab5_part1_eval_cpu.ipynb.
Запись на Drive после каждого теста, read-back verification, resume через state.json.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys, json, time, random, subprocess, hashlib, gc
from pathlib import Path
from datetime import datetime, timezone

WORK = Path(r"D:\Coding\lab5_gpu")
DRIVE = WORK / "drive"          # локальная копия MyDrive/lab5_transformer (staging)
DATA = WORK / "data"
OUT = WORK / "out"
OUT.mkdir(exist_ok=True)
RCLONE = r"C:\Users\kaidu\AppData\Local\Microsoft\WinGet\Packages\Rclone.Rclone_Microsoft.Winget.Source_8wekyb3d8bbwe\rclone-v1.76.0-windows-amd64\rclone.exe"
REMOTE = "gdrive:lab5_transformer"
BASE_MODEL_DIR = WORK / "models" / "mbart-base"
FT_MODEL_DIR = DRIVE / "model_poetry_final"   # read-only источник, не изменяем

CFG = dict(src_lang="ru_RU", tgt_lang_en="en_XX", seed=42,
           max_len=128, num_beams=4, max_new_tokens=128, eval_batch=32)

LOG_PATH = OUT / "task_a_log.txt"
STATE_PATH = OUT / "state.json"

def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")

state = {"done": [], "ft": {}, "base": {}, "timings": {}, "uploads": [], "batch": None, "notes": []}
if STATE_PATH.exists():
    state.update(json.loads(STATE_PATH.read_text(encoding="utf-8")))

def save_state():
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

def sha256(b):
    return hashlib.sha256(b).hexdigest()

def upload(local: Path, rel: str):
    """copyto на Drive + проверка чтением обратно (sha256)."""
    dst = f"{REMOTE}/{rel}"
    r = subprocess.run([RCLONE, "copyto", str(local), dst], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"rclone copyto {rel} failed: {r.stderr[-500:]}")
    back = subprocess.run([RCLONE, "cat", dst], capture_output=True)
    if back.returncode != 0:
        raise RuntimeError(f"rclone cat {rel} failed: {back.stderr[-500:]}")
    local_bytes = local.read_bytes()
    if sha256(back.stdout) != sha256(local_bytes):
        raise RuntimeError(f"read-back mismatch: {rel}")
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    state["uploads"].append({"file": rel, "bytes": len(local_bytes), "ts": ts})
    save_state()
    log(f"UPLOADED {rel} ({len(local_bytes)} B, sha256 verified)")

def merge_upload_results(fname: str, gpu_fname: str, values: dict):
    """Свежее чтение с Drive -> merge -> запись -> upload обеих копий -> обновление staging."""
    tmp = OUT / ("_remote_" + fname)
    r = subprocess.run([RCLONE, "copyto", f"{REMOTE}/{fname}", str(tmp)], capture_output=True, text=True)
    merged = {}
    if r.returncode == 0 and tmp.exists():
        merged = json.loads(tmp.read_text(encoding="utf-8"))
    merged.update(values)
    p = OUT / fname
    p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    upload(p, fname)
    upload(p, gpu_fname)
    (DRIVE / fname).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    return merged

# ---------------- данные (единый протокол) ----------------
import numpy as np
import pandas as pd
random.seed(CFG["seed"]); np.random.seed(CFG["seed"])

test_ru = (DATA / "poetry_test_ru.txt").read_text(encoding="utf-8").splitlines()
test_en = (DATA / "poetry_gold_en.txt").read_text(encoding="utf-8").splitlines()
assert len(test_ru) == len(test_en) == 584, (len(test_ru), len(test_en))

wmt = pd.read_parquet(DATA / "wmt17_test.parquet")
news_ru = [t["ru"] for t in wmt["translation"]]
news_en = [t["en"] for t in wmt["translation"]]
nc = pd.read_parquet(DATA / "nc_en_ru.parquet")
nc = nc.sample(n=2000, random_state=42).reset_index(drop=True)
nc_ru = [t["ru"] for t in nc["translation"]]
nc_en = [t["en"] for t in nc["translation"]]

TESTS = {"poetry_gold": (test_ru, test_en),
         "wmt17_news": (news_ru, news_en),
         "nc_holdout": (nc_ru, nc_en)}
total = sum(len(v[0]) for v in TESTS.values())
assert total >= 5500, total
assert len(news_ru) == 3001 and len(nc_ru) == 2000

holdout = [json.loads(l) for l in open(DRIVE / "slang_pool" / "holdout.jsonl", encoding="utf-8")]
assert len(holdout) >= 50
dvach_ru = [h["text"] for h in holdout[:50]]

# снапшот старых CPU-чисел для отчёта (до всяких перезаписей)
CPU_SNAP = OUT / "cpu_results_snapshot.json"
if not CPU_SNAP.exists():
    snap = {}
    for f in ("results_base.json", "results_poetry_ft.json"):
        p = DRIVE / f
        if p.exists():
            snap[f] = json.loads(p.read_text(encoding="utf-8"))
    CPU_SNAP.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------- модель / генерация ----------------
import torch
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
import sacrebleu

log(f"torch {torch.__version__}, cuda_available={torch.cuda.is_available()}, "
    f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
assert torch.cuda.is_available(), "CUDA недоступна"
props = torch.cuda.get_device_properties(0)
VRAM_MB = props.total_memory // (1024 * 1024)
log(f"VRAM: {VRAM_MB} MiB")

tokenizer = MBart50TokenizerFast.from_pretrained(str(BASE_MODEL_DIR), src_lang=CFG["src_lang"])

def load_fp16(path):
    m = MBartForConditionalGeneration.from_pretrained(str(path))
    m = m.half().to("cuda")
    m.eval()
    m.gradient_checkpointing_disable()
    return m

def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())

@torch.no_grad()
def gen_batch(model, texts, bos):
    try:
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=CFG["max_len"]).to("cuda")
        gen = model.generate(**enc, forced_bos_token_id=bos,
                             num_beams=CFG["num_beams"], max_new_tokens=CFG["max_new_tokens"])
        return tokenizer.batch_decode(gen, skip_special_tokens=True)
    except Exception as e:
        if not is_oom(e) or len(texts) == 1:
            raise
        log(f"OOM на батче {len(texts)} — делю пополам")
        torch.cuda.empty_cache(); gc.collect()
        mid = len(texts) // 2
        return gen_batch(model, texts[:mid], bos) + gen_batch(model, texts[mid:], bos)

@torch.no_grad()
def translate(model, texts, tgt_lang, batch):
    model.eval()
    tokenizer.src_lang = CFG["src_lang"]
    bos = tokenizer.lang_code_to_id[tgt_lang]
    out = []
    t0 = time.time()
    nb = (len(texts) + batch - 1) // batch
    for bi, i in enumerate(range(0, len(texts), batch)):
        out += gen_batch(model, texts[i:i + batch], bos)
        if (bi + 1) % 10 == 0 or bi + 1 == nb:
            log(f"  translate: {bi+1}/{nb} batches, {len(out)}/{len(texts)} pairs, {time.time()-t0:.0f}s")
    return out

def bleu(refs, hyps):
    return sacrebleu.corpus_bleu(hyps, [refs]).score

def probe_batch(model):
    # чистый generate без OOM-фолбэка gen_batch, иначе проба всегда вернёт 32
    tokenizer.src_lang = CFG["src_lang"]
    bos = tokenizer.lang_code_to_id[CFG["tgt_lang_en"]]
    for b in (32, 16, 8, 4, 2):
        try:
            torch.cuda.empty_cache(); gc.collect()
            enc = tokenizer(news_ru[:b], return_tensors="pt", padding=True,
                            truncation=True, max_length=CFG["max_len"]).to("cuda")
            with torch.no_grad():
                model.generate(**enc, forced_bos_token_id=bos,
                               num_beams=CFG["num_beams"], max_new_tokens=CFG["max_new_tokens"])
            log(f"eval_batch = {b} (проба прошла)")
            return b
        except Exception as e:
            if not is_oom(e):
                raise
            log(f"проба: OOM при batch={b}")
            torch.cuda.empty_cache(); gc.collect()
    raise RuntimeError("OOM даже при batch=2")

def phase(name, fn):
    if name in state["done"]:
        log(f"фаза {name}: уже выполнена (resume), пропуск")
        return
    t0 = time.time()
    fn()
    state["timings"][name] = round(time.time() - t0, 1)
    state["done"].append(name)
    save_state()
    log(f"фаза {name}: done за {state['timings'][name]}s")

# ---------------- фазы ----------------
def ft_test(name):
    src, ref = TESTS[name]
    hyp_path = OUT / f"hyps_poetry_{name}.json"
    hyps = translate(ft_model, src, CFG["tgt_lang_en"], BATCH)
    hyp_path.write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
    score = round(bleu(ref, hyps), 2)
    state["ft"][name] = score
    save_state()
    log(f"poetry-ft {name} BLEU = {score}")
    merge_upload_results("results_poetry_ft.json", "results_poetry_ft_gpu.json", state["ft"])
    if name != "poetry_gold":
        # hyps_poetry_poetry_gold.json НЕ в списке разрешённых перезаписей — fp16-версия остаётся локально
        upload(hyp_path, f"hyps_poetry_{name}.json")

def base_test(name):
    src, ref = TESTS[name]
    hyps = translate(base_model, src, CFG["tgt_lang_en"], BATCH)
    (OUT / f"hyps_base_{name}_fp16.json").write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
    score = round(bleu(ref, hyps), 2)
    state["base"][name] = score
    save_state()
    log(f"base(fp16) {name} BLEU = {score}")
    merge_upload_results("results_base.json", "results_base_gpu.json", state["base"])

def ft_style():
    h_news = translate(ft_model, news_ru[:200], CFG["tgt_lang_en"], BATCH)
    h_dvach = translate(ft_model, dvach_ru, CFG["tgt_lang_en"], BATCH)
    (OUT / "ft_news200.json").write_text(json.dumps(h_news, ensure_ascii=False), encoding="utf-8")
    (OUT / "ft_dvach50.json").write_text(json.dumps(h_dvach, ensure_ascii=False), encoding="utf-8")

def base_style():
    h_news = translate(base_model, news_ru[:200], CFG["tgt_lang_en"], BATCH)
    h_dvach = translate(base_model, dvach_ru, CFG["tgt_lang_en"], BATCH)
    (OUT / "base_news200_fp16.json").write_text(json.dumps(h_news, ensure_ascii=False), encoding="utf-8")
    (OUT / "base_dvach50_fp16.json").write_text(json.dumps(h_dvach, ensure_ascii=False), encoding="utf-8")

def style_upload():
    bn = json.loads((OUT / "base_news200_fp16.json").read_text(encoding="utf-8"))
    bd = json.loads((OUT / "base_dvach50_fp16.json").read_text(encoding="utf-8"))
    fn_ = json.loads((OUT / "ft_news200.json").read_text(encoding="utf-8"))
    fd = json.loads((OUT / "ft_dvach50.json").read_text(encoding="utf-8"))
    rows = []
    for i in [0, 1, 2, 7, 13]:
        rows.append({"domain": "news", "ru": news_ru[i], "base_en": bn[i], "poetry_en": fn_[i]})
    for i in [0, 1, 2]:
        rows.append({"domain": "dvach", "ru": holdout[i]["text"], "base_en": bd[i], "poetry_en": fd[i]})
    p = OUT / "style_shift_examples.json"
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    upload(p, "style_shift_examples.json")
    upload(p, "style_shift_examples_gpu.json")

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(TESTS)
    b = [state["base"][n] for n in names]
    f = [state["ft"][n] for n in names]
    x = np.arange(len(names)); w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, b, w, label="mBART-50 base (GPU fp16)")
    ax.bar(x + w / 2, f, w, label="fine-tuned poetry (GPU fp16)")
    ax.bar_label(ax.containers[0], fmt="%.2f", fontsize=8)
    ax.bar_label(ax.containers[1], fmt="%.2f", fontsize=8)
    ax.set_xticks(x, names); ax.set_ylabel("BLEU (sacrebleu)")
    ax.set_title("Track 1: ru\u2192en, BLEU before/after poetry fine-tuning (GPU fp16)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = OUT / "bleu_poetry.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    upload(p, "bleu_poetry.png")

def main():
    global ft_model, base_model, BATCH
    t_start = time.time()
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    (OUT / "nvidia_smi.txt").write_text(smi, encoding="utf-8")

    BATCH = state.get("batch")
    ft_pending = any(f"ft_{n}" not in state["done"] for n in TESTS) or "ft_style" not in state["done"]
    if ft_pending:
        log("=== Задача A: poetry-ft (fp16) ===")
        ft_model = load_fp16(FT_MODEL_DIR)
        if not BATCH:
            BATCH = probe_batch(ft_model)
            state["batch"] = BATCH; save_state()
        for name in TESTS:
            phase(f"ft_{name}", lambda n=name: ft_test(n))
        phase("ft_style", ft_style)
        del ft_model; gc.collect(); torch.cuda.empty_cache()

    base_pending = any(f"base_{n}" not in state["done"] for n in TESTS) or "base_style" not in state["done"]
    if base_pending:
        log("=== Задача A: base (fp16, пересчёт по правилу precision) ===")
        base_model = load_fp16(BASE_MODEL_DIR)
        if not BATCH:
            BATCH = probe_batch(base_model)
            state["batch"] = BATCH; save_state()
        for name in TESTS:
            phase(f"base_{name}", lambda n=name: base_test(n))
        phase("base_style", base_style)
        del base_model; gc.collect(); torch.cuda.empty_cache()

    phase("style_upload", style_upload)
    phase("plot", plot)

    state["timings"]["TOTAL"] = round(time.time() - t_start, 1)
    save_state()
    log(f"=== Все прогоны завершены за {state['timings']['TOTAL']}s ===")
    log(f"ft: {state['ft']}")
    log(f"base(fp16): {state['base']}")

if __name__ == "__main__":
    main()
