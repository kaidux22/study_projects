"""Собирает eval-only ноутбук трека 1: обучение уже выполнено (model_poetry_final на Drive),
нужно только переоценить BLEU с исправленным translate() (model.eval())."""
import nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
nb = nbformat.read(root / "notebooks/lab5_part1.ipynb", as_version=4)
cells = nb.cells

base_cell = nbformat.v4.new_code_cell("""# База: BLEU уже посчитан в первом прогоне и сохранён на Drive — грузим.
base_results = json.loads((Path(CFG["drive_root"]) / "results_base.json").read_text())
print("base:", base_results)
# качественные примеры базы для стилевого сдвига (в памяти не сохранились)
base_model = load_model()
base_news_hyps = translate(base_model, news_ru[:200], CFG["tgt_lang_en"])
base_dvach_hyps = translate(base_model, [h["text"] for h in holdout[:50]], CFG["tgt_lang_en"])
base_model.cpu(); gc.collect(); torch.cuda.empty_cache()
""")

ft_cell = cells[18]
ft_cell.source = ft_cell.source.replace(
    "ft_model = trainer.model",
    'ft_model = MBartForConditionalGeneration.from_pretrained(\n'
    '    str(Path(CFG["drive_root"]) / "model_poetry_final")).cuda()')
assert "from_pretrained" in ft_cell.source

out = nbformat.v4.new_notebook()
out.metadata = nb.metadata
out.cells = cells[0:15] + [base_cell, ft_cell, cells[19]]
p = root / "notebooks/lab5_part1_eval.ipynb"
nbformat.write(out, p)
print("wrote", p, len(out.cells), "cells")
