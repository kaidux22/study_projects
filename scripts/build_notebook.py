"""Build notebooks/lab5_transformer_translation.ipynb (no outputs yet).

Run: env -u PYTHONPATH .venv/bin/python scripts/build_notebook.py
Outputs are produced by executing the notebook on Colab (colab exec -f ...),
which writes them back into the .ipynb so GitHub renders them.
"""
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Лабораторная работа №5. Машинный перевод на трансформерах

**Дата:** 22.12.2026
**Выполнил:** Прошичев А.В., студент группы 1385

**Задача:** реализовать систему машинного перевода предложений на архитектуре
трансформера с дообучением предобученной модели на специфическом датасете.
Метрика качества — BLEU.

**Дизайн (двухтрековый, см. `docs/adr/0002`):**

| Трек | Направление | Корпус дообучения | Оценка |
|---|---|---|---|
| 1 | ru → en | поэзия (50 001 пара, PoetryTranslationEMNLP2021) | BLEU до/после на 3 тестах: poetry gold (584), WMT17 news (3 001), News Commentary holdout (2 000) |
| 2 | ru → ru | синтетический корпус «нейтральный → зумерский сленг» (~20k пар: реальные посты Pikabu/Двач + LLM-нормализация) | плотность сленга по словарю до/после + качественные примеры на публицистике |

Доп. задание: после дообучения на поэзии переводы публицистики (новости, треды)
приобретают «поэтический» стилевой сдвиг — он измеряется и демонстрируется.
Трек 2 — «забавная» часть: перевод обычного русского в зумерский сленг.

Базовая модель: `facebook/mbart-large-50-many-to-many-mmt` (mBART-50, ~610M).
Обучение: Google Colab T4, полное дообучение, чекпоинты на Google Drive
(`docs/adr/0001`). Веса в репозиторий не входят.

Терминология — `GLOSSARY.md`. Все пути, id и гиперпараметры — в ячейке конфигурации.
""")

md("## 0. Конфигурация")
code("""
CFG = dict(
    # модель и языки (mBART-50 many-to-many)
    model_id="facebook/mbart-large-50-many-to-many-mmt",
    src_lang="ru_RU", tgt_lang_en="en_XX", tgt_lang_ru="ru_RU",
    seed=42,
    # пути на Colab VM
    repo_dir="/content/study_projects",
    repo_url="https://github.com/kaidux22/study_projects.git",
    repo_branch="lab5-transformer-translation",
    drive_root="/content/drive/MyDrive/lab5_transformer",
    data_dir="/content/data",
    # источники данных (проверены, скачиваются без авторизации)
    poetry_base="https://raw.githubusercontent.com/tuhinjubcse/PoetryTranslationEMNLP2021/master",
    poetry_train="corpus_v2.1/russiantrain.json",
    poetry_valid="corpus_v2.1/russianvalid.json",
    poetry_test="testdatawithtranslations/russian/testrussian.txt",
    poetry_gold="testdatawithtranslations/russian/goldrussian.txt",
    wmt17_test="https://huggingface.co/datasets/wmt/wmt17/resolve/main/ru-en/test-00000-of-00001.parquet",
    news_commentary="https://huggingface.co/datasets/Helsinki-NLP/news_commentary/resolve/main/en-ru/train-00000-of-00001.parquet",
    slang_dict="https://huggingface.co/datasets/PlatinumKub/internet-slang-ru/resolve/main/slang_ru.csv",
    nc_holdout_n=2000,
    # артефакты, подготовленные локально и загруженные на Drive (scripts/generate_pairs.py)
    synthetic_pairs="synthetic/pairs.jsonl",   # относительно drive_root
    slang_holdout="slang_pool/holdout.jsonl",  # относительно drive_root
    # обучение (полное дообучение, T4 16GB)
    max_len=128, batch_size=4, grad_accum=8, lr=2e-5, epochs=3,
    warmup_steps=200, save_every=500, fp16=True, grad_checkpointing=True,
    # генерация и оценка
    num_beams=4, max_new_tokens=128, eval_batch=32,
)
import os, random, json
import numpy as np
random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
os.makedirs(CFG["data_dir"], exist_ok=True)
print("config ok")
""")

md("## 1. Окружение: GPU, зависимости, Drive, репозиторий")
code("""
# Colab: Runtime -> Change runtime type -> T4 GPU (или colab new --gpu T4)
import torch
assert torch.cuda.is_available(), "Нужен GPU runtime (T4)"
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30, "GiB")
""")
code("""
!pip install -q "transformers>=4.44,<5" "protobuf>=7.36.1" datasets sacrebleu evaluate matplotlib pandas pyarrow nbformat
# protobuf>=7.36.1: gencode свежего transformers требует runtime не older (иначе VersionError)
""")
code("""
# Перезагружаем protobuf runtime в памяти ядра после апгрейда пакета:
# старый runtime 6.x уже импортирован Colab'ом; C-расширение лежит в google._upb.
import sys as _sys
for _m in list(_sys.modules):
    if _m.startswith('google.protobuf') or _m.startswith('google._upb'):
        del _sys.modules[_m]
import google.protobuf
print('protobuf runtime:', google.protobuf.__version__)
assert int(google.protobuf.__version__.split('.')[0]) >= 7, 'protobuf не обновился — нужен colab restart-kernel'
""")
code("""
# Drive: при headless-запуске монтируется через `colab drivemount` заранее.
import os
if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(CFG["drive_root"], exist_ok=True)
print("drive ok:", os.listdir(CFG["drive_root"]))
""")
code("""
# Репозиторий нужен ради scripts/ (фильтрация, словарь, плотность сленга) и docs/.
import os, subprocess
if not os.path.isdir(CFG["repo_dir"]):
    subprocess.run(["git", "clone", "-b", CFG["repo_branch"], "--depth", "1",
                    CFG["repo_url"], CFG["repo_dir"]], check=True)
import sys
sys.path.insert(0, os.path.join(CFG["repo_dir"], "scripts"))
print("repo ok")
""")

md("""
## 2. Данные

Публичные корпуса скачиваются напрямую (без авторизации). Синтетические пары
трека 2 и slang-holdout подготовлены локально (`scripts/build_slang_pool.py`,
`scripts/generate_pairs.py`) и загружены на Drive — ноутбук читает их оттуда.
""")
code("""
import urllib.request, gzip, json
from pathlib import Path
import pandas as pd

D = Path(CFG["data_dir"]); D.mkdir(exist_ok=True)

def fetch(url, name):
    p = D / name
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return p

# --- трек 1: поэзия (JSONL: {"translation": {"ru": ..., "en": ...}}) ---
def load_poetry_jsonl(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r["translation"]["ru"] for r in rows], [r["translation"]["en"] for r in rows]

ptr, pen = load_poetry_jsonl(fetch(CFG["poetry_base"] + "/" + CFG["poetry_train"], "poetry_train.jsonl"))
pvr, pve = load_poetry_jsonl(fetch(CFG["poetry_base"] + "/" + CFG["poetry_valid"], "poetry_valid.jsonl"))
test_ru = fetch(CFG["poetry_base"] + "/" + CFG["poetry_test"], "poetry_test_ru.txt").read_text(encoding="utf-8").splitlines()
test_en = fetch(CFG["poetry_base"] + "/" + CFG["poetry_gold"], "poetry_gold_en.txt").read_text(encoding="utf-8").splitlines()
assert len(test_ru) == len(test_en) == 584, (len(test_ru), len(test_en))
print("poetry:", len(ptr), "train /", len(pvr), "valid /", len(test_ru), "gold-test")

# --- публицистика: WMT17 news test + News Commentary holdout ---
wmt = pd.read_parquet(fetch(CFG["wmt17_test"], "wmt17_test.parquet"))
news_ru = [t["ru"] for t in wmt["translation"]]
news_en = [t["en"] for t in wmt["translation"]]
nc = pd.read_parquet(fetch(CFG["news_commentary"], "nc_en_ru.parquet"))
nc = nc.sample(n=CFG["nc_holdout_n"], random_state=CFG["seed"]).reset_index(drop=True)
nc_ru = [t["ru"] for t in nc["translation"]]
nc_en = [t["en"] for t in nc["translation"]]
print("news tests:", len(news_ru), "WMT17 +", len(nc_ru), "NC holdout")

TESTS = {  # единый протокол BLEU для всех прогонов
    "poetry_gold": (test_ru, test_en),
    "wmt17_news": (news_ru, news_en),
    "nc_holdout": (nc_ru, nc_en),
}
total = sum(len(v[0]) for v in TESTS.values())
print("BLEU test total:", total, "pairs (>= 5500 required)")
assert total >= 5500
""")
code("""
# --- slang-holdout с Drive (подготовлен scripts/build_slang_pool.py) ---
hold_path = Path(CFG["drive_root"]) / CFG["slang_holdout"]
assert hold_path.exists(), f"Загрузите holdout.jsonl на Drive: {hold_path}"
holdout = [json.loads(l) for l in open(hold_path, encoding="utf-8")]
print("slang holdout:", len(holdout))
""")
code("""
# --- словарь сленга и плотность (каноническая реализация в scripts/build_slang_pool.py) ---
from build_slang_pool import load_slang, slang_hits, has_mat, norm
slang_csv = fetch(CFG["slang_dict"], "slang_ru.csv")
single, match, multi = load_slang(slang_csv)

def slang_density(text):
    n = len(text.split())
    return len(slang_hits(text, single, match, multi)) / max(n, 1)

print("slang terms:", len(single), "+", len(multi), "multiword")
""")

md("""
## 3. Трек 1: ru → en, дообучение на поэзии

Протокол: базовый mBART-50 и дообученный переводят одни и те же тесты,
BLEU считается `sacrebleu` с единой сигнатурой токенизации. Ожидание: рост на
стихах, падение/стилевой сдвиг на публицистике (доп. задание).
""")
code("""
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
import sacrebleu, torch, gc

tokenizer = MBart50TokenizerFast.from_pretrained(CFG["model_id"], src_lang=CFG["src_lang"])

def load_model():
    m = MBartForConditionalGeneration.from_pretrained(CFG["model_id"])
    return m.cuda()

@torch.no_grad()
def translate(model, texts, tgt_lang, batch=None):
    model.eval()  # ОБЯЗАТЕЛЬНО: trainer.model после train() остаётся в train-режиме;
    # dropout в beam search даёт вырожденные повторы и BLEU 0 (проверено эмпирически)
    batch = batch or CFG["eval_batch"]
    tokenizer.src_lang = CFG["src_lang"]
    bos = tokenizer.lang_code_to_id[tgt_lang]
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i+batch], return_tensors="pt", padding=True,
                        truncation=True, max_length=CFG["max_len"]).to("cuda")
        gen = model.generate(**enc, forced_bos_token_id=bos,
                             num_beams=CFG["num_beams"],
                             max_new_tokens=CFG["max_new_tokens"])
        out += tokenizer.batch_decode(gen, skip_special_tokens=True)
    return out

def bleu(refs, hyps):
    return sacrebleu.corpus_bleu(hyps, [refs]).score

def eval_all(model, tag, tgt_lang=None):
    tgt_lang = tgt_lang or CFG["tgt_lang_en"]
    res = {}
    for name, (src, ref) in TESTS.items():
        hyps = translate(model, src, tgt_lang)
        res[name] = round(bleu(ref, hyps), 2)
        print(tag, name, res[name], flush=True)
    return res
""")
code("""
# Базовая модель: BLEU до дообучения (сохраняем на Drive для сравнения)
base_model = load_model()
base_results = eval_all(base_model, "base")
base_path = Path(CFG["drive_root"]) / "results_base.json"
base_path.write_text(json.dumps(base_results, ensure_ascii=False, indent=2))
# качественные примеры базовой модели на публицистике (для сравнения стиля)
base_news_hyps = translate(base_model, news_ru[:200], CFG["tgt_lang_en"])
base_dvach_hyps = translate(base_model, [h["text"] for h in holdout[:50]], CFG["tgt_lang_en"])
# освобождаем GPU под обучение; базовые гипотезы уже сохранены
base_model.cpu(); gc.collect(); torch.cuda.empty_cache()
""")
code("""
# Датасет поэзии для Seq2SeqTrainer
from datasets import Dataset

def make_ds(src, tgt):
    ds = Dataset.from_dict({"src": src, "tgt": tgt})
    def tok(b):
        tokenizer.src_lang = CFG["src_lang"]
        x = tokenizer(b["src"], truncation=True, max_length=CFG["max_len"])
        # targets: тот же токенизатор с lang-кодом целевого языка (префикс + eos);
        # text_target не используем — в свежих transformers сеттер tgt_lang падает на None
        tokenizer.src_lang = CFG["tgt_lang_en"]
        y = tokenizer(b["tgt"], truncation=True, max_length=CFG["max_len"])
        x["labels"] = y["input_ids"]
        return x
    return ds.map(tok, batched=True, remove_columns=["src", "tgt"])

train_ds = make_ds(ptr, pen)
valid_ds = make_ds(pvr, pve)
print(train_ds, valid_ds)
""")
code("""
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

ckpt_dir = Path(CFG["drive_root"]) / "checkpoints_poetry"
ckpt_dir.mkdir(parents=True, exist_ok=True)

args = Seq2SeqTrainingArguments(
    output_dir=str(ckpt_dir),
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"],
    gradient_accumulation_steps=CFG["grad_accum"],
    learning_rate=CFG["lr"], num_train_epochs=CFG["epochs"],
    warmup_steps=CFG["warmup_steps"], fp16=CFG["fp16"],
    gradient_checkpointing=CFG["grad_checkpointing"],
    save_steps=CFG["save_every"], save_total_limit=3,
    eval_strategy="steps", eval_steps=CFG["save_every"],
    logging_steps=50, report_to="none", seed=CFG["seed"],
    predict_with_generate=False,
)
model = load_model()
trainer = Seq2SeqTrainer(
    model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
)
last = None
if any(ckpt_dir.glob("checkpoint-*")):
    last = True  # Trainer сам найдёт последний чекпоинт при resume
trainer.train(resume_from_checkpoint=last)
trainer.save_model(str(Path(CFG["drive_root"]) / "model_poetry_final"))
tokenizer.save_pretrained(str(Path(CFG["drive_root"]) / "model_poetry_final"))
""")
code("""
# BLEU после дообучения + дельта; график PNG (рендерится на GitHub)
ft_model = trainer.model
ft_model.eval()
ft_model.gradient_checkpointing_disable()  # возвращаем use_cache для быстрой генерации
ft_results = eval_all(ft_model, "poetry-ft")
(Path(CFG["drive_root"]) / "results_poetry_ft.json").write_text(
    json.dumps(ft_results, ensure_ascii=False, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

names = list(TESTS)
b = [base_results[n] for n in names]
f = [ft_results[n] for n in names]
x = np.arange(len(names)); w = 0.35
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - w/2, b, w, label="mBART-50 base")
ax.bar(x + w/2, f, w, label="fine-tuned (poetry)")
ax.set_xticks(x, names); ax.set_ylabel("BLEU (sacrebleu)")
ax.set_title("Track 1: ru→en, BLEU before/after poetry fine-tuning")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(Path(CFG["drive_root"]) / "bleu_poetry.png", dpi=150)
plt.show()
print({n: round(ft_results[n] - base_results[n], 2) for n in names})
""")
code("""
# Стилевой сдвиг на публицистике: те же 200 новостей и 50 тред-постов, base vs poetry-ft
ft_news_hyps = translate(ft_model, news_ru[:200], CFG["tgt_lang_en"])
ft_dvach_hyps = translate(ft_model, [h["text"] for h in holdout[:50]], CFG["tgt_lang_en"])
rows = []
for i in [0, 1, 2, 7, 13]:
    rows.append({"domain": "news", "ru": news_ru[i], "base_en": base_news_hyps[i], "poetry_en": ft_news_hyps[i]})
for i in [0, 1, 2]:
    rows.append({"domain": "dvach", "ru": holdout[i]["text"], "base_en": base_dvach_hyps[i], "poetry_en": ft_dvach_hyps[i]})
pd.set_option("display.max_colwidth", 200)
display(pd.DataFrame(rows))
(Path(CFG["drive_root"]) / "style_shift_examples.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2))
""")
code("""
# освобождаем GPU перед треком 2
del trainer, model, ft_model
gc.collect(); torch.cuda.empty_cache()
""")

md("""
## 4. Трек 2: ru → ru, «обычный русский → зумерский сленг»

Обучающие пары синтетические: целевая сторона — реальный сленг-пост
(Pikabu/Двач, фильтрованный), исходная — его нейтральная LLM-нормализация.
Человеческих gold-референсов нет, поэтому BLEU не применяется; метрика —
плотность сленга по словарю (до/после) + качественные примеры (см. ADR 0002).
""")
code("""
# --- синтетические пары с Drive (подготовлены scripts/generate_pairs.py) ---
syn_path = Path(CFG["drive_root"]) / CFG["synthetic_pairs"]
assert syn_path.exists(), f"Загрузите pairs.jsonl на Drive: {syn_path}"
syn = [json.loads(l) for l in open(syn_path, encoding="utf-8")]
print("synthetic pairs:", len(syn))
print("example:", json.dumps(syn[0], ensure_ascii=False)[:300])
""")
code("""
syn_src = [r["source"] for r in syn]
syn_tgt = [r["target"] for r in syn]
# валидация — 5% пар, не пересекается с holdout (holdout из другого сплита)
n_val = max(200, len(syn) // 20)
tr_src, tr_tgt = syn_src[:-n_val], syn_tgt[:-n_val]
va_src, va_tgt = syn_src[-n_val:], syn_tgt[-n_val:]

def make_ds_ru(src, tgt):
    ds = Dataset.from_dict({"src": src, "tgt": tgt})
    def tok(b):
        tokenizer.src_lang = CFG["src_lang"]
        x = tokenizer(b["src"], truncation=True, max_length=CFG["max_len"])
        tokenizer.src_lang = CFG["tgt_lang_ru"]
        y = tokenizer(b["tgt"], truncation=True, max_length=CFG["max_len"])
        x["labels"] = y["input_ids"]
        return x
    return ds.map(tok, batched=True, remove_columns=["src", "tgt"])

train2, valid2 = make_ds_ru(tr_src, tr_tgt), make_ds_ru(va_src, va_tgt)
print(len(train2), "train /", len(valid2), "valid")
""")
code("""
ckpt2 = Path(CFG["drive_root"]) / "checkpoints_zoomer"
ckpt2.mkdir(parents=True, exist_ok=True)
args2 = Seq2SeqTrainingArguments(
    output_dir=str(ckpt2),
    per_device_train_batch_size=CFG["batch_size"],
    per_device_eval_batch_size=CFG["batch_size"],
    gradient_accumulation_steps=CFG["grad_accum"],
    learning_rate=CFG["lr"], num_train_epochs=CFG["epochs"],
    warmup_steps=CFG["warmup_steps"], fp16=CFG["fp16"],
    gradient_checkpointing=CFG["grad_checkpointing"],
    save_steps=CFG["save_every"], save_total_limit=3,
    eval_strategy="steps", eval_steps=CFG["save_every"],
    logging_steps=50, report_to="none", seed=CFG["seed"],
)
model2 = load_model()
trainer2 = Seq2SeqTrainer(
    model=model2, args=args2, train_dataset=train2, eval_dataset=valid2,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model2),
)
last2 = True if any(ckpt2.glob("checkpoint-*")) else None
trainer2.train(resume_from_checkpoint=last2)
trainer2.save_model(str(Path(CFG["drive_root"]) / "model_zoomer_final"))
tokenizer.save_pretrained(str(Path(CFG["drive_root"]) / "model_zoomer_final"))
""")
code("""
# Оценка: плотность сленга на holdout (вход -> выход base vs zoomer-ft)
base2 = load_model()
trainer2.model.gradient_checkpointing_disable()  # use_cache для быстрой генерации (eval — в translate)
hold_texts = [h["text"] for h in holdout]
base_out = translate(base2, hold_texts, CFG["tgt_lang_ru"])
zoom_out = translate(trainer2.model, hold_texts, CFG["tgt_lang_ru"])

dens_in = [slang_density(t) for t in hold_texts]
dens_base = [slang_density(t) for t in base_out]
dens_zoom = [slang_density(t) for t in zoom_out]
summary = {
    "holdout_n": len(hold_texts),
    "density_input": round(float(np.mean(dens_in)), 4),
    "density_base_out": round(float(np.mean(dens_base)), 4),
    "density_zoomer_out": round(float(np.mean(dens_zoom)), 4),
}
print(json.dumps(summary, indent=2))
(Path(CFG["drive_root"]) / "zoomer_density.json").write_text(json.dumps(summary, indent=2))

fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, max(0.2, np.percentile(dens_zoom, 99)), 30)
ax.hist(dens_base, bins=bins, alpha=0.6, label="base mBART-50 (ru→ru)")
ax.hist(dens_zoom, bins=bins, alpha=0.6, label="zoomer fine-tuned")
ax.set_xlabel("slang density (hits / tokens)"); ax.set_ylabel("posts")
ax.set_title("Track 2: slang density on holdout outputs")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(CFG["drive_root"]) / "zoomer_density.png", dpi=150)
plt.show()
""")
code("""
# Качественные примеры: нейтральные входы (нормализации holdout) и публицистика
qual = []
for i in [0, 1, 2, 3, 4]:
    qual.append({"input": holdout[i]["text"], "base": base_out[i], "zoomer": zoom_out[i]})
news_zoom_base = translate(base2, news_ru[:20], CFG["tgt_lang_ru"])
news_zoom_ft = translate(trainer2.model, news_ru[:20], CFG["tgt_lang_ru"])
for i in [0, 3, 7]:
    qual.append({"input": news_ru[i], "base": news_zoom_base[i], "zoomer": news_zoom_ft[i]})
pd.set_option("display.max_colwidth", 250)
display(pd.DataFrame(qual))
(Path(CFG["drive_root"]) / "zoomer_examples.json").write_text(
    json.dumps(qual, ensure_ascii=False, indent=2))
del base2, trainer2, model2
gc.collect(); torch.cuda.empty_cache()
""")

md("""
## 5. Выводы

*(заполняется после прогонов: BLEU-таблица трека 1, стилевой сдвиг на публицистике,
плотность сленга трека 2, ограничения синтетического корпуса и словарной метрики)*

**Ограничения (честно):**
- Трек 2 обучается на синтетических парах: потолок качества задаёт LLM-нормализация;
  BLEU против человеческих референсов невозможен (их нет), метрика — словарная плотность.
- Словарный фильтр мата и плотности — эвристики (см. `scripts/build_slang_pool.py`).
- mBART-50 — многоязычная модель; «зумерский» стиль ограничен покрытием словаря и корпуса.

---
**Выполнил: Прошичев А.В., студент группы 1385**
""")

nb.cells = C
out = REPO / "notebooks" / "lab5_transformer_translation.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(C), "cells")