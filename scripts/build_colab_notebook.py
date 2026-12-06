"""Colab-версия wsd.ipynb для папки «1385 группа. Материалы/3 семестр/NLP/4 лаба».

Оригинал (notebooks/wsd.ipynb) — локальная PNG-версия для GitHub (статические графики).
Этот скрипт собирает из неё Colab-версию (notebooks/wsd_colab.ipynb) с ИНТЕРАКТИВНЫМИ
графиками plotly. Выбор режима не предлагается: режим зашит в каждую копию.

Отличия Colab-версии:
- pip-ячейка с зафиксированными версиями (воспроизводимость лемм/стоп-слов/тезауруса/графиков);
- все импорты в одном блоке «Настройка окружения» (включая google.colab.drive, shutil,
  subprocess, sys, nltk.corpus.stopwords);
- скачивание тезауруса RuWordNet и корпуса стоп-слов;
- пути на /content, датасет копируется из папки лабы на Drive (drive.mount);
- show_figure показывает интерактивный plotly (без PNG/kaleido);
- HTML с графами демо дополнительно сохраняется в папку лабы на Drive.

Outputs очищаются: интерактивные выводы появляются после исполнения на Colab
(colab exec -f wsd_colab.ipynb). Структура тела совпадает с локальной версией.
"""
import nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
nb = nbformat.read(root / "notebooks/wsd.ipynb", as_version=4)

LAB_DIR = "/content/drive/My Drive/1385 группа. Материалы/3 семестр/NLP/4 лаба"

PIP = (
    "%pip install -q pymorphy3==2.0.6 pymorphy3-dicts-ru==2.4.417150.4580142 "
    "nltk==3.10.4 ruwordnet==0.0.6 plotly==7.2.0\n"
)

IMPORTS = '''import pathlib
import re
import shutil
import subprocess
import sys
import typing as t
from collections import Counter

import nltk
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pymorphy3
from google.colab import drive
from IPython.display import HTML, display
from nltk.corpus import stopwords
from pydantic import BaseModel, ConfigDict
from ruwordnet import RuWordNet
from ruwordnet.models import Synset
from sklearn.metrics import adjusted_rand_score

# Интерактивные графики plotly (зум, pan, hover).
pio.renderers.default = "notebook_connected"


def show_figure(figure: go.Figure) -> None:
    """Показ интерактивного графика plotly."""
    figure.show()


# Colab-пути: датасет в /content (копируется с Drive), ассеты в /content/assets.
LAB_DIR = pathlib.Path("/content/drive/My Drive/1385 группа. Материалы/3 семестр/NLP/4 лаба")
RUSSE_DATA_PATH = pathlib.Path("/content/bts-rnc-train.csv")
ASSETS_DIR = pathlib.Path("/content/assets")
'''

DOWNLOADS = '''subprocess.run([sys.executable, "-m", "ruwordnet", "download"], check=True)
nltk.download("stopwords", quiet=True)
print("тезаурус RuWordNet и корпус стоп-слов скачаны")
'''

MOUNT = '''drive.mount("/content/drive")
if not RUSSE_DATA_PATH.exists():
    src = LAB_DIR / "bts-rnc-train.csv"
    assert src.exists(), f"нет датасета: {src}"
    shutil.copy(src, RUSSE_DATA_PATH)
print("датасет на месте:", RUSSE_DATA_PATH)
'''

HTML_DRIVE_COPY = (
    "\n# Копия автономного HTML в папку лабы на Drive (если примонтирован).\n"
    "if LAB_DIR.exists():\n"
    '    shutil.copy(html_path, LAB_DIR / "wsd_demo_graphs.html")\n'
    '    print("копия на Drive:", LAB_DIR / "wsd_demo_graphs.html")'
)

# Блок «Настройка окружения»: md, затем imports, затем resources.
i_setup = next(
    i for i, c in enumerate(nb.cells)
    if c.cell_type == "markdown" and c.source.strip() == "## Настройка окружения"
)
assert nb.cells[i_setup + 1].cell_type == "code", "ожидалась ячейка импортов после заголовка"
assert nb.cells[i_setup + 2].cell_type == "code", "ожидалась ячейка ресурсов после импортов"
nb.cells[i_setup + 1].source = IMPORTS
nb.cells[i_setup + 2].source = DOWNLOADS
# pip перед импортами, mount после ресурсов
nb.cells.insert(i_setup + 1, nbformat.v4.new_code_cell(PIP))
nb.cells.insert(i_setup + 4, nbformat.v4.new_code_cell(MOUNT))

# HTML-ассет: копия на Drive
for c in nb.cells:
    if c.cell_type == "code" and "html_path.write_text" in c.source:
        c.source = c.source.rstrip() + HTML_DRIVE_COPY

# Outputs очищаются (режим графиков другой; выводы появятся после прогона на Colab)
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = []
        c.execution_count = None

nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = root / "notebooks/wsd_colab.ipynb"
nbformat.write(nb, out)
print("wrote", out, len(nb.cells), "cells")
