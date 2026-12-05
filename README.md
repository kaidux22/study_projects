# study_projects

Учебные проекты: лабораторные работы курса NLP и смежных дисциплин. Каждая лабораторная живёт в отдельной ветке.

## Ветки

- `master` — пустая основная ветка, точка отсчёта для лабораторных.
- `wsd` — лабораторная №4: снятие лексической неоднозначности (WSD). Оригинальный Леск и расширенный BP-Леск (BP-2002) на тезаурусе RuWordNet, оценка ARI на датасете RUSSE (bts-rnc, train). Ноутбук: `notebooks/wsd.ipynb`, терминология: `GLOSSARY.md`.

## Запуск

```bash
uv sync
uv run python -m ruwordnet download   # тезаурус RuWordNet (~100 МБ, кладётся в venv)
uv run jupyter notebook notebooks/wsd.ipynb
```

Графики Plotly в закоммиченном ноутбуке сохранены как PNG (GitHub не исполняет JavaScript). При локальном запуске без флага `WSD_EXPORT_PNG` графики интерактивные. Если ноутбук перезапущен локально, перед пушем верни PNG-выводы:

```bash
WSD_EXPORT_PNG=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/wsd.ipynb
```
