"""CPU-версия eval-only ноутбука трека 1."""
import re
import nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
nb = nbformat.read(root / "notebooks/lab5_part1_eval.ipynb", as_version=4)
for c in nb.cells:
    if c.cell_type != "code":
        continue
    s = c.source
    s = re.sub(r"^assert torch\.cuda\.is_available\(\).*$",
               'print("CPU runtime:", torch.get_num_threads(), "threads")', s, flags=re.M)
    s = re.sub(r"^.*torch\.cuda\.get_device_name.*$", "", s, flags=re.M)
    s = s.replace(".cuda()", ".cpu()")
    s = s.replace('.to("cuda")', '.to("cpu")')
    s = s.replace('"eval_batch": 32', '"eval_batch": 8')
    if "git" in s and "clone" in s:
        s = ('# scripts/build_slang_pool.py загружен в сессию отдельно '
             '(ветка lab5 может быть не запушена на GitHub).\n'
             'import os, sys\n'
             'os.makedirs(os.path.join(CFG["repo_dir"], "scripts"), exist_ok=True)\n'
             'sys.path.insert(0, os.path.join(CFG["repo_dir"], "scripts"))\n'
             'assert os.path.isfile(os.path.join(CFG["repo_dir"], "scripts", "build_slang_pool.py")), "загрузи build_slang_pool.py"\n'
             'print("repo ok")')
    assert ".cuda()" not in s and '"cuda"' not in s, s[:200]
    c.source = s

# ft-оценка: чанки по 500 с прогрессом + сохранение после каждого теста (защита от обрыва сессии)
for c in nb.cells:
    if c.cell_type == "code" and "res_ft = eval_all(trainer, tests)" in c.source:
        c.source = '''trainer = PoetryTrainer(model_id=CFG["model_poetry_final"])
res_ft = {}
out_p = Path(CFG["drive_root"]) / CFG["results_poetry_ft"]
for name, pairs in tests.items():
    srcs = [s for s, _ in pairs]; refs = [r for _, r in pairs]
    hyps = []
    for i in range(0, len(srcs), 500):
        hyps += trainer.translate(srcs[i:i+500])
        print(f"{name}: {min(i+500, len(srcs))}/{len(srcs)}", flush=True)
    res_ft[name] = compute_bleu(hyps, refs)["bleu"]
    print("BLEU", name, res_ft[name], flush=True)
    out_p.write_text(json.dumps(res_ft, ensure_ascii=False, indent=2))
    (Path(CFG["drive_root"]) / f"hyps_poetry_{name}.json").write_text(json.dumps(hyps, ensure_ascii=False))
print(res_ft)'''

p = root / "notebooks/lab5_part1_eval_cpu.ipynb"
nbformat.write(nb, p)
print("wrote", p, len(nb.cells), "cells")
