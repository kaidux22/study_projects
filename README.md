# study_projects

Учебные проекты: лабораторные работы курса NLP и смежных дисциплин. Каждая лабораторная живёт в отдельной ветке.

## Ветки

- `master` — пустая основная ветка, точка отсчёта для лабораторных.
- `wsd` — лабораторная №4: снятие лексической неоднозначности (WSD). Оригинальный Леск и расширенный BP-Леск (BP-2002) на тезаурусе RuWordNet, оценка ARI на датасете RUSSE (bts-rnc, train). Ноутбук: `notebooks/wsd.ipynb`, терминология: `GLOSSARY.md`.

## Две копии ноутбука (режим графиков зашит, выбора нет)

- `notebooks/wsd.ipynb` — локальная версия для GitHub: **статические PNG**-графики (kaleido). GitHub не исполняет JavaScript, поэтому в закоммиченном ноутбуке графики хранятся как `image/png`.
- `notebooks/wsd_colab.ipynb` — версия для Google Colab: **интерактивные** графики plotly (зум, pan, hover). Собирается из локальной версии скриптом `scripts/build_colab_notebook.py`; на Drive лежит под именем `lab4_wsd.ipynb` в папке «1385 группа. Материалы/3 семестр/NLP/4 лаба».

Все импорты — только в блоке «Настройка окружения». Термины определены в блоке «Термины» в начале ноутбука и в `GLOSSARY.md`.

## Запуск (локально, PNG для GitHub)

```bash
uv sync
uv run python -m ruwordnet download   # тезаурус RuWordNet (~100 МБ, кладётся в venv)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/wsd.ipynb
```

Режим PNG зашит в `show_figure`, флаг `WSD_EXPORT_PNG` больше не используется. Исполненный ноутбук с PNG-выводами коммитится в ветку `wsd`.

## Сборка и прогон Colab-версии

```bash
uv run python scripts/build_colab_notebook.py   # notebooks/wsd.ipynb -> notebooks/wsd_colab.ipynb
```

Colab-версия фиксирует версии пакетов в pip-ячейке (`pymorphy3`, `pymorphy3-dicts-ru`, `nltk`, `ruwordnet`, `plotly`), чтобы результаты не зависели от среды Colab. Прогон на реальном Colab (CPU) через официальный CLI:

```bash
colab new -s wsd
colab drivemount -s wsd                 # согласие по ссылке из вывода
colab upload -s wsd notebooks/wsd_colab.ipynb /content/lab4_wsd.ipynb
colab exec -s wsd -f notebooks/wsd_colab.ipynb --timeout 900
```

Исполненная копия (интерактивные выводы) загружается на Drive под именем `lab4_wsd.ipynb` (замена). Датасет `bts-rnc-train.csv` лежит рядом в папке лабы на Drive.
