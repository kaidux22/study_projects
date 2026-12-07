"""Colab-версия объединённого ноутбука лабы 5 для папки «.../NLP/5 лаба» на Drive.

Оригинал notebooks/lab5_transformer_translation.ipynb не меняется. Отличия:
- scripts/ берутся из папки лабы на Drive (ветка может быть не запушена — ноутбук самодостаточен);
- обучение трека 1/2 пропускается, если готовая модель уже на Drive (ADR 0001),
  и модель грузится для оценки — ноутбук можно перезапускать ради отчёта без ретрейна;
- пути/конфиг по-прежнему в одной ячейке CFG.
"""
import nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
nb = nbformat.read(root / "notebooks/lab5_transformer_translation.ipynb", as_version=4)

LAB_FOLDER = "/content/drive/My Drive/1385 группа. Материалы/3 семестр/NLP/5 лаба"


def indent_body(src: str, drop_first_line: bool = True) -> str:
    lines = src.splitlines()
    if drop_first_line:
        lines = lines[1:]  # строка импорта Trainer'ов — выносим наружу
    return "\n".join("    " + l if l.strip() else l for l in lines)


for c in nb.cells:
    if c.cell_type != "code":
        continue
    s = c.source
    if s.startswith("CFG = dict("):
        s = s.replace(
            '    drive_root="/content/drive/MyDrive/lab5_transformer",',
            '    drive_root="/content/drive/MyDrive/lab5_transformer",\n'
            f'    lab_folder="{LAB_FOLDER}",  # папка лабы на Drive (scripts/ для самодостаточности)',
        )
        assert "lab_folder" in s
    elif "git" in s and "clone" in s and "repo_branch" in s:
        s = (
            "# scripts/ берём из папки лабы на Drive: ветка может быть не запушена,\n"
            "# ноутбук должен запускаться самодостаточно (данные — с Drive и публичных URL).\n"
            "import os, shutil, sys\n"
            'scripts_dst = os.path.join(CFG["repo_dir"], "scripts")\n'
            "os.makedirs(scripts_dst, exist_ok=True)\n"
            'for name in ("build_slang_pool.py",):\n'
            '    src = os.path.join(CFG["lab_folder"], name)\n'
            "    dst = os.path.join(scripts_dst, name)\n"
            "    if not os.path.exists(dst):\n"
            '        assert os.path.exists(src), f"нет {src} — загрузите скрипт в папку лабы на Drive"\n'
            "        shutil.copy(src, dst)\n"
            "sys.path.insert(0, scripts_dst)\n"
            'print("scripts ok")'
        )
    elif s.startswith("from transformers import Seq2SeqTrainer"):
        s = (
            "from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq\n"
            "from pathlib import Path\n\n"
            'final_dir = Path(CFG["drive_root"]) / "model_poetry_final"\n'
            'if final_dir.exists() and any(final_dir.glob("*.safetensors")):\n'
            "    # Обучение уже выполнено (веса на Drive, ADR 0001) — грузим готовую модель.\n"
            '    print("model_poetry_final на Drive — обучение пропускаем")\n'
            "    model = MBartForConditionalGeneration.from_pretrained(str(final_dir)).cuda()\n"
            "    trainer = None\n"
            "else:\n"
            + indent_body(s)
        )
    elif "ft_model = trainer.model" in s:
        s = s.replace(
            "ft_model = trainer.model",
            "ft_model = model  # тот же объект, что trainer.model; при пропуске обучения загружен с Drive",
        )
    elif s.startswith("ckpt2 = Path("):
        s = (
            "from pathlib import Path\n\n"
            'final2 = Path(CFG["drive_root"]) / "model_zoomer_final"\n'
            'if final2.exists() and any(final2.glob("*.safetensors")):\n'
            '    print("model_zoomer_final на Drive — обучение пропускаем")\n'
            "    model2 = MBartForConditionalGeneration.from_pretrained(str(final2)).cuda()\n"
            "    trainer2 = None\n"
            "else:\n"
            + indent_body(s, drop_first_line=False)
        )
    elif "trainer2.model" in s:
        s = s.replace("trainer2.model.gradient_checkpointing_disable()", "model2.gradient_checkpointing_disable()")
        s = s.replace("translate(trainer2.model,", "translate(model2,")
        assert "trainer2.model" not in s
    c.source = s

nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = root / "notebooks/lab5_colab.ipynb"
nbformat.write(nb, out)
print("wrote", out, len(nb.cells), "cells")
