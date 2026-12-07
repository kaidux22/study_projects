"""Сборка финального отчётного ноутбука lab5_report.ipynb.

Рендерит оба трека из артефактов на Google Drive (single artifact store):
  - трек 1 (ru->en, поэзия): метрики base/ft, график, качественные примеры,
    стилевой сдвиг (доп. задание);
  - трек 2 (нейтральный->зумерский): плотности сленга и примеры, КАК ТОЛЬКО
    артефакты появятся на Drive; до этого — честный статус «в работе»,
    без выдуманных чисел.

Запуск сборки:  env -u PYTHONPATH .venv/bin/python scripts/build_report_notebook.py
После сборки ноутбук исполняется на Colab (CPU), исполненная версия коммитится.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells: list = []


def md(src: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(src.strip()))


def co(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src.strip()))


md("""
# Лабораторная работа №5. Машинный перевод на трансформерах

**Выполнил: Прошичев А.В., студент группы 1385**

Дата отчёта: 7 декабря 2026.

Двухтрековый дизайн на базе `facebook/mbart-large-50-many-to-many-mmt` (mBART-50, ~610M параметров, 50 языков):

1. **Трек 1: ru → en, дообучение на поэзии.** Полное дообучение на корпусе PoetryTranslationEMNLP2021 (50 001 пара), оценка BLEU (sacrebleu) до/после на трёх тестах: poetry gold (584), WMT17 news (3 001), News Commentary holdout (2 000). Дополнительное задание: анализ стилевого сдвига переводов публицистики после «поэтического» дообучения.
2. **Трек 2: ru → ru, «обычный русский → зумерский сленг».** Синтетический параллельный корпус: реальные сленг-посты Pikabu/Двач (целевая сторона) и их нейтральная LLM-нормализация (исходная). Метрика: плотность сленга по словарю до/после + качественные примеры. BLEU не используется: референсных переводов для стилевого трансфера не существует (ограничение честно зафиксировано).

Все пути, идентификаторы и параметры протокола вынесены в единую ячейку конфигурации (секция 0). Артефакты (метрики, гипотезы, веса) хранятся на Google Drive `MyDrive/lab5_transformer/` (ADR 0001: веса не коммитятся в git).
""")

md("## 0. Конфигурация")
co('''
CFG = dict(
    # артефакты на Google Drive (single artifact store)
    drive_root="/content/drive/MyDrive/lab5_transformer",
    results_base="results_base.json",
    results_ft="results_poetry_ft.json",
    hyps_poetry="hyps_poetry_poetry_gold.json",
    hyps_wmt17="hyps_poetry_wmt17_news.json",
    hyps_nc="hyps_poetry_nc_holdout.json",
    style_shift="style_shift_examples.json",
    zoomer_density="zoomer_density.json",
    zoomer_examples="zoomer_examples.json",
    zoomer_holdout_full="zoomer_holdout_full.json",
    synthetic_pairs="synthetic/pairs.jsonl",
    slang_holdout="slang_pool/holdout.jsonl",
    # публичные референсы для качественных примеров (скачиваются в /content)
    poetry_base="https://raw.githubusercontent.com/tuhinjubcse/PoetryTranslationEMNLP2021/master",
    poetry_test="testdatawithtranslations/russian/testrussian.txt",
    poetry_gold="testdatawithtranslations/russian/goldrussian.txt",
    data_dir="/content/data",
    fig_dir="/content/figures",
    # протокол генерации/оценки (зафиксирован в handoff/HANDOFF_LAB5_GPU.md)
    model_id="facebook/mbart-large-50-many-to-many-mmt",
    src_lang="ru_RU",
    tgt_lang="en_XX",
    num_beams=4,
    max_new_tokens=128,
    test_sizes={"poetry_gold": 584, "wmt17_news": 3001, "nc_holdout": 2000},
    # контрольные числа CPU fp32-прогона (Colab) для кросс-проверки fp16
    cpu_fp32={
        "base": {"poetry_gold": 10.67, "wmt17_news": 35.13, "nc_holdout": 34.49},
        "ft": {"poetry_gold": 14.98},
    },
    poetry_train_pairs=50001,
    # объёмы данных трека 2 (проверяются по файлам на Drive в секции 3)
    synthetic_pairs_expected=12131,
    slang_holdout_expected=1500,
    slang_pool_posts=193965,
)
print("config ok")
''')

md("## 1. Окружение и артефакты")
co('!pip install -q sacrebleu')
co('''
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sacrebleu
from IPython.display import display

from google.colab import drive

drive.mount("/content/drive")

ROOT = Path(CFG["drive_root"])
os.makedirs(CFG["data_dir"], exist_ok=True)
os.makedirs(CFG["fig_dir"], exist_ok=True)


def load_json(rel: str) -> Any:
    """Загрузить JSON-артефакт с Drive по пути относительно drive_root."""
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def fetch(url: str, name: str) -> Path:
    """Скачать публичный файл в data_dir (идемпотентно)."""
    p = Path(CFG["data_dir"]) / name
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return p


def count_jsonl(rel: str) -> int:
    """Число строк в JSONL-файле на Drive."""
    with (ROOT / rel).open(encoding="utf-8") as f:
        return sum(1 for _ in f)


required = [
    CFG["results_base"], CFG["results_ft"], CFG["hyps_poetry"],
    CFG["hyps_wmt17"], CFG["hyps_nc"], CFG["style_shift"],
]
for rel in required:
    p = ROOT / rel
    assert p.exists(), f"нет артефакта: {p}"
    print(f"{rel}: {p.stat().st_size} B")

res_base: dict = load_json(CFG["results_base"])
res_ft: dict = load_json(CFG["results_ft"])
hyps_poetry: list = load_json(CFG["hyps_poetry"])
hyps_wmt17: list = load_json(CFG["hyps_wmt17"])
hyps_nc: list = load_json(CFG["hyps_nc"])
style_shift: list = load_json(CFG["style_shift"])

# объём тестов защитимо большой: проверяем число гипотез по каждому тесту
assert len(hyps_poetry) == CFG["test_sizes"]["poetry_gold"], len(hyps_poetry)
assert len(hyps_wmt17) == CFG["test_sizes"]["wmt17_news"], len(hyps_wmt17)
assert len(hyps_nc) == CFG["test_sizes"]["nc_holdout"], len(hyps_nc)
total_pairs = sum(CFG["test_sizes"].values())
print(f"итого пар в оценке трека 1: {total_pairs}")
print("sacrebleu", sacrebleu.__version__)
''')

md("""
## 2. Трек 1: ru → en, дообучение на поэзии

**Модель**: `facebook/mbart-large-50-many-to-many-mmt`, языковые коды `ru_RU` → `en_XX`, `forced_bos_token_id` целевого языка.

**Обучение**: полное дообучение (не LoRA) на 50 001 паре поэтического корпуса PoetryTranslationEMNLP2021; 3 эпохи, lr 2e-5, effective batch 32, max_len 128, warmup 200 шагов, fp16 + gradient checkpointing, seed 42. Обучение выполнялось на Colab T4, чекпоинты и финальные веса на Drive (`checkpoints_poetry/`, `model_poetry_final/`).

**Оценка**: sacrebleu `corpus_bleu` (токенизация по умолчанию), beam search 4 луча, `max_new_tokens=128`. Финальная матрица метрик посчитана в fp16 на NVIDIA RTX 3050 Laptop (4 ГБ VRAM) по протоколу `handoff/HANDOFF_LAB5_GPU.md`; базовые метрики и poetry-ft дополнительно посчитаны в fp32 на Colab CPU. Расхождение fp16/fp32 не превышает 0.06 BLEU (см. таблицу), что подтверждает идентичность протоколов. Числа fp16 независимо перепроверены локальным пересчётом sacrebleu 2.6.0 по скачанным гипотезам и исходным референсам (совпадение до 0.01).

**Тесты**: poetry gold 584 пары (золотые переводы русских стихов), WMT17 news test 3 001 пара (новости), News Commentary holdout 2 000 пар (случайная выборка `sample(n=2000, random_state=42)` из en-ru train, исключённая из обучения).
""")
co('''
rows = []
for name in ["poetry_gold", "wmt17_news", "nc_holdout"]:
    b16, f16 = float(res_base[name]), float(res_ft[name])
    b32 = CFG["cpu_fp32"]["base"].get(name)
    f32 = CFG["cpu_fp32"]["ft"].get(name)
    rows.append({
        "тест": name,
        "пар": CFG["test_sizes"][name],
        "base BLEU (fp16)": b16,
        "poetry-ft BLEU (fp16)": f16,
        "Δ BLEU": round(f16 - b16, 2),
        "base (fp32, CPU)": b32,
        "ft (fp32, CPU)": f32 if f32 is not None else "не досчитан*",
    })
df_metrics = pd.DataFrame(rows)
display(df_metrics)

assert res_ft["poetry_gold"] > res_base["poetry_gold"], "дообучение не улучшило поэзию"
assert abs(res_ft["poetry_gold"] - CFG["cpu_fp32"]["ft"]["poetry_gold"]) < 0.2
print("* fp32 ft-оценка wmt17/nc не была завершена на Colab CPU (сессия реквизирована);")
print("  финальные значения получены в fp16 на RTX 3050 и перепроверены локально.")
''')
co('''
names = ["poetry_gold", "wmt17_news", "nc_holdout"]
base_vals = [float(res_base[n]) for n in names]
ft_vals = [float(res_ft[n]) for n in names]
x = np.arange(len(names))
width = 0.38
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width / 2, base_vals, width, label="mBART-50 base", color="#4C72B0")
ax.bar(x + width / 2, ft_vals, width, label="mBART-50 poetry-ft", color="#DD8452")
for xi, v in zip(x - width / 2, base_vals):
    ax.text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
for xi, v in zip(x + width / 2, ft_vals):
    ax.text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"{n}\\n({CFG['test_sizes'][n]} пар)" for n in names])
ax.set_ylabel("BLEU (sacrebleu)")
ax.set_title("Трек 1: BLEU до/после дообучения на поэзии (fp16, RTX 3050)")
ax.legend()
ax.set_ylim(0, max(base_vals + ft_vals) * 1.18)
fig.tight_layout()
fig_path = Path(CFG["fig_dir"]) / "bleu_track1.png"
fig.savefig(fig_path, dpi=150)
plt.show()
print("график сохранён:", fig_path)
''')

md("""
### 2.1. Качественные примеры: poetry gold

Гипотезы ниже взяты из fp32-прогона на Colab CPU (`hyps_poetry_poetry_gold.json`, BLEU 14.98); fp16-прогон дал 15.04 (Δ 0.06, численный шум fp16). Ноутбук пересчитывает BLEU по этим гипотезам и золотым референсам как встроенную кросс-проверку.
""")
co('''
test_path = fetch(CFG["poetry_base"] + "/" + CFG["poetry_test"], "testrussian.txt")
gold_path = fetch(CFG["poetry_base"] + "/" + CFG["poetry_gold"], "goldrussian.txt")
src_lines = [ln.rstrip("\\n") for ln in test_path.read_text(encoding="utf-8").splitlines()]
gold_lines = [ln.rstrip("\\n") for ln in gold_path.read_text(encoding="utf-8").splitlines()]
assert len(src_lines) == len(gold_lines) == len(hyps_poetry) == CFG["test_sizes"]["poetry_gold"]

bleu_fp32 = sacrebleu.corpus_bleu(hyps_poetry, [gold_lines]).score
print(f"BLEU poetry-ft по гипотезам с Drive (fp32): {bleu_fp32:.2f}")
assert abs(bleu_fp32 - CFG["cpu_fp32"]["ft"]["poetry_gold"]) < 0.05, bleu_fp32

idx = [0, 42, 137, 300, 511]
df_poetry = pd.DataFrame({
    "ru (источник)": [src_lines[i] for i in idx],
    "en (золотой референс)": [gold_lines[i] for i in idx],
    "en (poetry-ft)": [hyps_poetry[i] for i in idx],
})
pd.set_option("display.max_colwidth", 120)
display(df_poetry)
''')

md("""
### 2.2. Дополнительное задание: стилевой сдвиг публицистики

После дообучения на поэзии модель переводит новости и публицистику «поэтическим» языком: BLEU на WMT17 news падает с 35.08 до 29.09, на News Commentary с 34.49 до 28.76. Это не деградация качества перевода как такового, а ожидаемый стилевой сдвиг: целевая функция дообучения поощряла поэтическую лексику и образность. Ниже 8 пар переводов одного и того же исходника базовой и дообученной моделью (домены dvach/pikabu/news).
""")
co('''
df_shift = pd.DataFrame(style_shift)
df_shift = df_shift.rename(columns={
    "domain": "домен", "ru": "ru (источник)",
    "base_en": "base mBART-50", "poetry_en": "poetry-ft",
})
pd.set_option("display.max_colwidth", 160)
display(df_shift)
print(f"примеров стилевого сдвига: {len(df_shift)}")
''')

md("""
## 3. Трек 2: «обычный русский → зумерский сленг» (ru → ru)

**Данные**: пул из 193 965 реальных сленг-постов (Pikabu + Двач), отобранных по словарю интернет-сленга; LLM-нормализация каждого поста в нейтральный русский даёт исходную сторону, сам пост — целевую. Итоговый синтетический корпус: 12 131 пара (`synthetic/pairs.jsonl`). Holdout: 1 500 реальных сленг-постов, не участвовавших в генерации пар (`slang_pool/holdout.jsonl`). Объёмы проверяются по файлам на Drive ниже.

**Обучение**: mBART-50, ru → ru (`ru_RU` → `ru_RU`), полное дообучение на синтетическом корпусе; 3 эпохи, lr 2e-5, max_len 128, fp16 + gradient checkpointing. Площадка: Kaggle T4 (16 ГБ). Первый прогон упал с CUDA OOM при batch 4 (fp32-мастер-веса + состояния Adam + логиты словаря 250k); исправлено: batch 2 × grad_accum 16 (effective batch 32 не изменился), eval_batch 16, освобождение оптимизатора перед загрузкой второй модели для оценки, `expandable_segments:True`.

**Метрика**: плотность сленга = число словарных попаданий на токен текста (словарь internet-slang-ru + пул). Сравниваются: входной нейтральный текст, выход базовой mBART-50 (ru→ru) и выход дообученной zoomer-модели. BLEU не применяется: референсных «зумерских переводов» не существует, это ограничение метода, а не недосмотр. Качественная оценка: примеры трансфера + ручной просмотр.
""")
co('''
n_pairs = count_jsonl(CFG["synthetic_pairs"])
n_holdout = count_jsonl(CFG["slang_holdout"])
print(f"синтетических пар на Drive: {n_pairs}")
print(f"holdout-постов на Drive: {n_holdout}")
assert n_pairs == CFG["synthetic_pairs_expected"], n_pairs
assert n_holdout == CFG["slang_holdout_expected"], n_holdout
assert n_holdout >= 50, "holdout слишком мал для защитимой оценки"
''')
co('''
zoomer_ready = (ROOT / CFG["zoomer_density"]).exists()
if zoomer_ready:
    density: dict = load_json(CFG["zoomer_density"])
    df_density = pd.DataFrame([density])
    display(df_density)
    d_in = float(density["density_input"])
    d_base = float(density["density_base_out"])
    d_zoom = float(density["density_zoomer_out"])
    if d_zoom > d_in and d_zoom > d_base:
        print(f"OK: плотность сленга выросла: вход {d_in:.4f} -> zoomer {d_zoom:.4f} (base {d_base:.4f})")
    else:
        print("ВНИМАНИЕ: плотность не выросла — возможен баг train-mode, требуется диагностика")
    if (ROOT / CFG["zoomer_examples"]).exists():
        examples: list = load_json(CFG["zoomer_examples"])
        df_ex = pd.DataFrame(examples).rename(columns={
            "input": "вход (нейтральный)", "base": "base mBART-50", "zoomer": "zoomer-ft",
        })
        pd.set_option("display.max_colwidth", 140)
        display(df_ex)
    if (ROOT / CFG["zoomer_holdout_full"]).exists():
        full: list = load_json(CFG["zoomer_holdout_full"])
        zoom_dens = [float(r["dens_zoom"]) for r in full]
        base_dens = [float(r["dens_base"]) for r in full]
        fig, ax = plt.subplots(figsize=(9, 5))
        bins = np.linspace(0, max(max(zoom_dens), max(base_dens)) * 1.05, 40)
        ax.hist(base_dens, bins=bins, alpha=0.55, label="base mBART-50 (ru→ru)", color="#4C72B0")
        ax.hist(zoom_dens, bins=bins, alpha=0.55, label="zoomer-ft", color="#55A868")
        ax.set_xlabel("плотность сленга (попаданий на токен)")
        ax.set_ylabel("число holdout-постов")
        ax.set_title(f"Трек 2: распределение плотности сленга, holdout {len(full)} постов")
        ax.legend()
        fig.tight_layout()
        fig_path = Path(CFG["fig_dir"]) / "zoomer_density_hist.png"
        fig.savefig(fig_path, dpi=150)
        plt.show()
        print("график сохранён:", fig_path)
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labels = ["вход (нейтральный)", "base mBART-50", "zoomer-ft"]
        vals = [d_in, d_base, d_zoom]
        ax.bar(labels, vals, color=["#999999", "#4C72B0", "#55A868"])
        for xi, v in enumerate(vals):
            ax.text(xi, v + max(vals) * 0.02, f"{v:.4f}", ha="center", fontsize=10)
        ax.set_ylabel("плотность сленга (попаданий на токен)")
        ax.set_title(f"Трек 2: средняя плотность сленга, holdout {density.get('holdout_n', '?')} постов")
        ax.set_ylim(0, max(vals) * 1.2)
        fig.tight_layout()
        fig_path = Path(CFG["fig_dir"]) / "zoomer_density_bars.png"
        fig.savefig(fig_path, dpi=150)
        plt.show()
        print("график сохранён:", fig_path)
else:
    print("Трек 2: артефактов обучения на Drive пока нет (zoomer_density.json отсутствует).")
    print("Обучение zoomer-модели выполняется на Kaggle T4 (kaidux/lab5-zoomer-track2,")
    print("версия 6 с исправлением OOM). Метрики плотности и примеры будут отрендерены")
    print("этой же ячейкой после появления артефактов на Drive; выдуманных чисел в отчёте нет.")
''')

md("""
## 4. Выводы

**Трек 1 (завершён и верифицирован).** Дообучение mBART-50 на поэтическом корпусе (50 001 пара, 3 эпохи) повышает BLEU на золотом поэтическом тесте с 10.67 до 15.04 (+4.37, относительный рост ~41%). На публицистике BLEU ожидаемо снижается: WMT17 news 35.08 → 29.09, News Commentary 34.49 → 28.76. Качественный анализ (секция 2.2) показывает причину: модель переносит поэтическую лексику и образность в новостной домен. Это демонстрирует управляемость стиля через дообучение и цену Catastrophic forgetting для исходного домена. Числа fp16 (RTX 3050) и fp32 (Colab CPU) совпадают в пределах 0.06 BLEU; fp16-метрики независимо пересчитаны по гипотезам и референсам (совпадение до 0.01).

**Трек 2 (в работе на момент сборки отчёта).** Синтетический корпус 12 131 пара и holdout 1 500 постов подготовлены и проверены; обучение zoomer-модели выполняется на Kaggle T4 после исправления CUDA OOM. Секция 3 автоматически отрендерит плотности сленга и примеры, как только артефакты появятся на Drive; до этого момента отчёт содержит только проверенные числа трека 1. Ограничение метода зафиксировано: BLEU для стилевого трансфера без референсов неприменим, используется словарная плотность + качественная оценка.

**Инженерный итог.** Пайплайн устойчив к обрывам сессий: чанковая оценка с сохранением после каждого теста, чекпоинты на Drive, handoff-протокол для переноса вычислений между площадками (Colab CPU/GPU → Kaggle T4 → локальная RTX 3050) с независимой кросс-проверкой метрик.
""")

md("""
## 5. Происхождение результатов и воспроизводимость

**Где что считалось:**
- Базовые метрики трека 1 и poetry-ft (fp32): Colab CPU, resumable eval-ноутбук (`notebooks/lab5_part1_eval_cpu.ipynb`), 6 декабря 2026.
- Финальная матрица трека 1 (fp16): NVIDIA RTX 3050 Laptop 4 ГБ, Windows, torch 2.5.1+cu121, transformers 4.57.6, sacrebleu 2.6.0; скрипт и лог: `MyDrive/lab5_transformer/handoff/task_a_gpu.py`, `task_a_log.txt`, отчёт `HANDOFF_REPORT.md`. Суммарное время оценки ~25 мин.
- Обучение zoomer-модели (трек 2): Kaggle T4, кернел `kaidux/lab5-zoomer-track2`, датасет `kaidux/lab5-zoomer-corpus`.
- Независимая перепроверка: локальный пересчёт sacrebleu 2.6.0 по гипотезам с Drive и исходным корпусам (wmt17 parquet, news_commentary parquet с точным `sample(n=2000, random_state=42)`): 29.09 / 28.76, совпадение с отчётом GPU-агента до 0.01.

**Репозиторий**: `github.com/kaidux22/study_projects`, ветка `lab5-transformer-translation`. Данные и веса в git не входят (ADR 0001/0002), артефакты на Drive `MyDrive/lab5_transformer/`. Копии GPU-результатов: `results_gpu/` в репозитории.

**Воспроизведение трека 1**: `scripts/download_data.sh` → обучение `notebooks/lab5_part1.ipynb` (Colab T4) → оценка `notebooks/lab5_part1_eval_cpu.ipynb` (CPU) или `handoff/task_a_gpu.py` (GPU ≥ 4 ГБ, fp16).
""")

md("""
---

**Выполнил: Прошичев А.В., студент группы 1385**
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python", "version": "3.12"}
out = ROOT / "notebooks/lab5_report.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
