# HANDOFF REPORT — lab5 (машинный перевод на трансформерах), GPU-прогон

Дата: 2026-12-07 02:09 +0300
Исполнитель: Qwen Code (агент на Windows-машине владельца), по инструкции `HANDOFF_LAB5_GPU.md`.

## 1. Железо и окружение

- GPU: **NVIDIA GeForce RTX 3050 Laptop, 4096 MiB VRAM** (драйвер 566.14, CUDA 12.7) — см. `nvidia_smi.txt` в handoff/.
- Python 3.11.9, venv `D:\Coding\lab5_gpu\.venv`.
- Версии пакетов: torch==2.5.1+cu121, transformers==4.57.6, sacrebleu==2.6.0, pandas==3.1.2, numpy==2.4.6, tokenizers==0.22.2, sentencepiece==0.2.3, protobuf==7.36.2, pyarrow==26.0.1, matplotlib==3.11.2.
- **Precision: fp16** (`model.half().to("cuda")`), т.к. VRAM 4 ГБ < 16 ГБ — по правилу инструкции.
  Следствие: база пересчитана в fp16 на всех трёх тестах; старые CPU fp32 числа сохранены ниже и в снапшоте.
- `eval_batch = 32` (проба 32→16→8→4→2; при OOM батч автоматически делится пополам — на BLEU не влияет).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — на Windows не поддерживается (warning, аллокатор работает в штатном режиме; на результаты не влияет).
- Генерация: `model.eval()` + `torch.no_grad()` + `gradient_checkpointing_disable()`, `num_beams=4`,
  `max_new_tokens=128`, `max_length=128`, `forced_bos_token_id=en_XX`, src_lang=ru_RU. BLEU: `sacrebleu.corpus_bleu`, дефолтная токенизация, round 2.
- nc_holdout: `nc.sample(n=2000, random_state=42).reset_index(drop=True)` — строго по протоколу.

## 2. Метрики (BLEU)

| Тест | base CPU fp32 (старые) | base GPU fp16 (новые) | poetry-ft CPU fp32 (старые) | poetry-ft GPU fp16 (новые) |
|---|---|---|---|---|
| poetry_gold | 10.67 | 10.67 | 14.98 | 15.04 |
| wmt17_news | 35.13 | 35.08 | 0.0* | 29.09 |
| nc_holdout | 34.49 | 34.49 | 0.0* | 28.76 |

\* В исходном `results_poetry_ft.json` на Drive `wmt17_news` и `nc_holdout` содержали **0.0 — плейсхолдеры** вырожденной генерации
(известный баг train-режима/dropout, описанный в инструкции); полноценных CPU fp32 измерений для этих тестов не было.
Снапшот исходных файлов: `out/cpu_results_snapshot.json` (локально).

Эталоны для сверки (CPU fp32): base poetry_gold 10.67, wmt17_news 35.13, nc_holdout 34.49; poetry-ft poetry_gold 14.98.
GPU fp16 числа могут незначительно отличаться от CPU fp32 из-за precision — это ожидаемо и зафиксировано инструкцией.
Фактически: base poetry_gold и nc_holdout совпали точно (10.67 / 34.49), wmt17_news 35.08 vs 35.13 (Δ0.05);
poetry-ft poetry_gold 15.04 vs 14.98 (Δ+0.06). Просадка ft на публицистике (29.09 / 28.76 vs 35.08 / 34.49) —
ожидаемый стилевой сдвиг после дообучения на поэзии (доп. задание трека 1), виден в `style_shift_examples.json`.

## 3. Задача B (zoomer, трек 2)

**ПРОПУЩЕНА** по условию инструкции: VRAM 4 ГБ < 12 ГБ. Обучение не запускалось, артефакты трека 2 не создавались.
Данные трека 2 (`synthetic/pairs.jsonl`, `slang_pool/holdout.jsonl`) на Drive не тронуты.

## 4. Время (секунды)

| Фаза | Сек |
|---|---|
| ft_poetry_gold | 29.2 |
| ft_wmt17_news | 389.3 |
| ft_nc_holdout | 311.9 |
| ft_style | 43.1 |
| base_poetry_gold | 37.4 |
| base_wmt17_news | 364.7 |
| base_nc_holdout | 278.0 |
| base_style | 38.5 |
| style_upload | 12.0 |
| plot | 7.4 |
| TOTAL | 1525.9 |

## 5. Отклонения от инструкции (все технические, протокол метрик не менялся)

1. Отклонений по eval_batch нет: проба прошла на штатных 32 (fp16-модель помещается в 4 ГБ VRAM).
2. В pip-список добавлен `sentencepiece` — необходим для `MBart50TokenizerFast` (в репозитории базовой модели нет `tokenizer.json`, fast-токенизатор конвертируется из `sentencepiece.bpe.model`).
3. `hyps_poetry_poetry_gold.json` НЕ перезаписан (нет в списке разрешённых файлов): fp16-гипотезы poetry_gold сохранены локально `out/hyps_poetry_poetry_gold.json`. На Drive прежняя CPU fp32 версия.
4. `hyps_base_news.json` / `hyps_base_dvach.json` НЕ перезаписаны (нет в списке): 250 пар base пересчитаны в fp16 для стилевого сдвига, локально `out/base_news200_fp16.json`, `out/base_dvach50_fp16.json`.
5. Базовая модель скачана curl'ом с HF в локальную папку `models/mbart-base` (файлы идентичны репозиторию `facebook/mbart-large-50-many-to-many-mmt`), ft — из `DRIVE/model_poetry_final` (read-only, не изменялась).
6. poetry_gold для poetry-ft пересчитан в fp16 по правилу precision (старое значение 14.98 — в таблице выше).
7. Стилевой сдвиг: base-гипотезы пересчитаны в fp16 (сопоставимость), ft-гипотезы — fp16; индексы news [0,1,2,7,13], dvach [0,1,2] — по инструкции.

## 6. Файлы, записанные на Drive (read-back sha256 проверен для каждого)

| Файл | Байт | Время записи |
|---|---|---|
| `results_poetry_ft.json` | 72 | 2026-12-07T01:42:42+03:00 |
| `results_poetry_ft_gpu.json` | 72 | 2026-12-07T01:42:48+03:00 |
| `results_poetry_ft.json` | 74 | 2026-12-07T01:49:06+03:00 |
| `results_poetry_ft_gpu.json` | 74 | 2026-12-07T01:49:12+03:00 |
| `hyps_poetry_wmt17_news.json` | 374465 | 2026-12-07T01:49:18+03:00 |
| `results_poetry_ft.json` | 76 | 2026-12-07T01:54:18+03:00 |
| `results_poetry_ft_gpu.json` | 76 | 2026-12-07T01:54:23+03:00 |
| `hyps_poetry_nc_holdout.json` | 290842 | 2026-12-07T01:54:30+03:00 |
| `results_base.json` | 76 | 2026-12-07T01:55:47+03:00 |
| `results_base_gpu.json` | 76 | 2026-12-07T01:55:53+03:00 |
| `results_base.json` | 76 | 2026-12-07T02:01:52+03:00 |
| `results_base_gpu.json` | 76 | 2026-12-07T02:01:58+03:00 |
| `results_base.json` | 76 | 2026-12-07T02:06:31+03:00 |
| `results_base_gpu.json` | 76 | 2026-12-07T02:06:36+03:00 |
| `style_shift_examples.json` | 4553 | 2026-12-07T02:07:20+03:00 |
| `style_shift_examples_gpu.json` | 4553 | 2026-12-07T02:07:26+03:00 |
| `bleu_poetry.png` | 43808 | 2026-12-07T02:07:34+03:00 |

Финальные артефакты в `handoff/`: этот отчёт, `task_a_gpu.py` (исполненный скрипт), `task_a_log.txt` (лог),
`nvidia_smi.txt`, `state.json` (тайминги/состояние). Локальные промежуточные гипотезы: `D:\Coding\lab5_gpu\out\`.

## 7. Блокеры

Не было.
