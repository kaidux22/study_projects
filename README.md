# study_projects

Учебные проекты. Лабораторные работы по курсу NLP/трансформеров.

## Лабораторная работа №5 — машинный перевод на трансформерах

Ветка: `lab5-transformer-translation`. Ноутбук:
[`notebooks/lab5_transformer_translation.ipynb`](notebooks/lab5_transformer_translation.ipynb)
(выходы и графики рендерятся в GitHub после прогона на Colab).

Выполнил: Прошичев А.В., группа 1385.

Двухтрековый дизайн:

1. **ru → en, дообучение на поэзии** — mBART-50 (`facebook/mbart-large-50-many-to-many-mmt`),
   корпус PoetryTranslationEMNLP2021 (50 001 пара). BLEU (sacrebleu) до/после на трёх
   тестах: poetry gold (584), WMT17 news (3 001), News Commentary holdout (2 000).
   Доп. задание: стилевой сдвиг переводов публицистики после «поэтического» дообучения.
2. **ru → ru, «обычный русский → зумерский сленг»** — синтетический корпус:
   реальные сленг-посты Pikabu/Двач (целевая сторона) + их нейтральная LLM-нормализация
   (исходная). Метрика: плотность сленга по словарю до/после + качественные примеры.

### Пайплайн данных (локально)

```bash
bash scripts/download_data.sh          # публичные корпуса -> data/ (в git не входит)
.venv/bin/python scripts/inspect_data.py            # проверка форматов/объёмов
.venv/bin/python scripts/build_slang_pool.py        # пул сленг-постов (Pikabu + 2ch)
set -a; . ~/.hermes/.env; set +a                    # YADRO_API_KEY
.venv/bin/python scripts/generate_pairs.py --limit 20   # smoke-тест генерации
.venv/bin/python scripts/generate_pairs.py              # полный прогон (~20k пар)
.venv/bin/python scripts/build_notebook.py          # пересборка .ipynb (без outputs)
```

Артефакты генерации (`data/synthetic/full/pairs.jsonl`, `data/slang_pool/holdout.jsonl`)
загружаются на Google Drive (`MyDrive/lab5_transformer/`) — ноутбук читает их оттуда;
веса и чекпоинты тоже живут на Drive (см. `docs/adr/0001`).

### Обучение (Colab, headless)

```bash
colab new -s lab5 --gpu T4             # один раз: OAuth в браузере
colab drivemount -s lab5
colab upload -s lab5 notebooks/lab5_transformer_translation.ipynb /content/lab5.ipynb
colab exec -s lab5 -f /content/lab5.ipynb   # outputs пишутся в .ipynb
colab download -s lab5 /content/lab5.ipynb notebooks/lab5_transformer_translation.ipynb
```

### Документы

- `GLOSSARY.md` — терминология проекта.
- `docs/adr/0001` — обучение на Colab, чекпоинты на Drive, веса не в git.
- `docs/adr/0002` — двухтрековый дизайн и синтетический zoomer-корпус.