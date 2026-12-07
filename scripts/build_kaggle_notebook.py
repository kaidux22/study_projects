"""Kaggle-версия part2: артефакты в /kaggle/working, данные из Kaggle Dataset."""
import nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
nb = nbformat.read(root / "notebooks/lab5_part2.ipynb", as_version=4)

for c in nb.cells:
    if c.cell_type != "code":
        continue
    s = c.source
    s = s.replace('drive_root="/content/drive/MyDrive/lab5_transformer",',
                  'drive_root="/kaggle/working/artifacts",  # на Kaggle — локальные артефакты\n'
                  '    input_dir="/kaggle/input/lab5-zoomer-corpus",')
    s = s.replace('repo_dir="/content/study_projects",', 'repo_dir="/kaggle/working/repo",')
    s = s.replace('data_dir="/content/data",', 'data_dir="/kaggle/working/data",')
    s = s.replace('Path(CFG["drive_root"]) / CFG["slang_holdout"]',
                  'Path(CFG["input_dir"]) / "holdout.jsonl"')
    s = s.replace('Path(CFG["drive_root"]) / CFG["synthetic_pairs"]',
                  'Path(CFG["input_dir"]) / "pairs.jsonl"')
    s = s.replace("save_steps=CFG[\"save_every\"], save_total_limit=3,",
                  "save_steps=CFG[\"save_every\"], save_total_limit=1,")
    if "drive.mount" in s:
        s = ('# Kaggle: Drive не нужен — артефакты пишутся в /kaggle/working (скачиваются как output).\n'
             'import os\n'
             'os.makedirs(CFG["drive_root"], exist_ok=True)\n'
             'print("artifacts dir ok:", CFG["drive_root"])')
    if "git" in s and "clone" in s:
        s = ('# Kaggle: путь к датасету может отличаться (/kaggle/input/datasets/...) — ищем по файлу.\n'
             'import os, sys, zipfile, glob\n'
             'print("input tree:", glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*"))\n'
             'hits = glob.glob("/kaggle/input/**/pairs.jsonl", recursive=True)\n'
             'assert hits, "pairs.jsonl не найден в /kaggle/input"\n'
             'CFG["input_dir"] = os.path.dirname(hits[0])\n'
             'inp = CFG["input_dir"]\n'
             'print("input_dir:", inp, "files:", os.listdir(inp))\n'
             'cands = glob.glob(os.path.join(inp, "**", "build_slang_pool.py"), recursive=True)\n'
             'if not cands:\n'
             '    for z in glob.glob(os.path.join(inp, "**", "*.zip"), recursive=True):\n'
             '        zipfile.ZipFile(z).extractall("/kaggle/working/scripts_extracted")\n'
             '    cands = glob.glob("/kaggle/working/scripts_extracted/**/build_slang_pool.py", recursive=True)\n'
             'assert cands, "build_slang_pool.py не найден в dataset"\n'
             'sys.path.insert(0, os.path.dirname(cands[0]))\n'
             'from build_slang_pool import load_slang  # проверка доступности\n'
             'print("repo ok")')
    c.source = s

# part2 на Kaggle запускается отдельно от part1: tokenizer/хелперы из part1 (cell 14)
# должны быть определены здесь, иначе NameError (Dataset, tokenizer, load_model, ...).
setup_src = '''# Kaggle: part2 запускается отдельно от part1, поэтому tokenizer и хелперы
# (канонические реализации из notebooks/lab5_part1.ipynb) определяем здесь.
from transformers import (MBart50TokenizerFast, MBartForConditionalGeneration,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq)
from datasets import Dataset
import matplotlib.pyplot as plt
import gc

tokenizer = MBart50TokenizerFast.from_pretrained(CFG["model_id"], src_lang=CFG["src_lang"])

def load_model() -> MBartForConditionalGeneration:
    m = MBartForConditionalGeneration.from_pretrained(CFG["model_id"])
    return m.cuda()

@torch.no_grad()
def translate(model: MBartForConditionalGeneration, texts: list[str], tgt_lang: str,
              batch: int | None = None) -> list[str]:
    model.eval()  # ОБЯЗАТЕЛЬНО: trainer.model после train() остаётся в train-режиме;
    # dropout в beam search даёт вырожденные повторы и BLEU 0 (проверено эмпирически)
    batch = batch or CFG["eval_batch"]
    tokenizer.src_lang = CFG["src_lang"]
    bos = tokenizer.lang_code_to_id[tgt_lang]
    out: list[str] = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i+batch], return_tensors="pt", padding=True,
                        truncation=True, max_length=CFG["max_len"]).to("cuda")
        gen = model.generate(**enc, forced_bos_token_id=bos,
                             num_beams=CFG["num_beams"],
                             max_new_tokens=CFG["m...s"])
        out += tokenizer.batch_decode(gen, skip_special_tokens=True)
    return out

print("setup ok: tokenizer + helpers")
'''
if not any("setup ok: tokenizer + helpers" in c.source for c in nb.cells):
    idx = next(i for i, c in enumerate(nb.cells)
               if c.cell_type == "code" and "def make_ds_ru" in c.source)
    nb.cells.insert(idx, nbformat.v4.new_code_cell(setup_src))

# полный дамп holdout-переводов для отчёта (без потери деталей)
dump = nbformat.v4.new_code_cell("""# Полный дамп: все holdout-входы/выходы base/zoomer + плотности (для сводного отчёта)
full_dump = [
    {"input": t, "base": b, "zoomer": z,
     "dens_in": round(di, 4), "dens_base": round(db, 4), "dens_zoom": round(dz, 4)}
    for t, b, z, di, db, dz in zip(hold_texts, base_out, zoom_out, dens_in, dens_base, dens_zoom)
]
(Path(CFG["drive_root"]) / "zoomer_holdout_full.json").write_text(
    json.dumps(full_dump, ensure_ascii=False, indent=1))
import os
for f in sorted(os.listdir(CFG["drive_root"])):
    p = Path(CFG["drive_root"]) / f
    print(f, "(dir)" if p.is_dir() else f"{p.stat().st_size/2**20:.1f} MB")
""")
nb.cells.append(dump)
p = root / "notebooks/lab5_part2_kaggle.ipynb"
nbformat.write(nb, p)
print("wrote", p, len(nb.cells), "cells")
