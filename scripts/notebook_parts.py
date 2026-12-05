"""Split the lab5 notebook into part1 (setup+track1) and part2 (setup+track2)
for staged Colab execution, and merge executed parts back into the full notebook.

  split: env -u PYTHONPATH .venv/bin/python scripts/notebook_parts.py split
  merge: env -u PYTHONPATH .venv/bin/python scripts/notebook_parts.py merge

part2 re-runs setup cells (config/env/data) so it survives a session restart;
merge keeps part1's setup+track1 outputs and part2's track2+conclusion outputs.
"""
import sys
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
NB = REPO / "notebooks"
TRACK2 = "## 4. Трек 2"
CONCL = "## 5. Выводы"


def idx(cells, marker):
    for i, c in enumerate(cells):
        if c.cell_type == "markdown" and c.source.startswith(marker):
            return i
    raise SystemExit(f"marker not found: {marker}")


def split():
    nb = nbf.read(NB / "lab5_transformer_translation.ipynb", as_version=4)
    t2 = idx(nb.cells, TRACK2)
    p1 = nbf.v4.new_notebook(metadata=nb.metadata)
    p1.cells = nb.cells[:t2]
    p2 = nbf.v4.new_notebook(metadata=nb.metadata)
    setup_end = idx(nb.cells, "## 3. Трек 1")
    p2.cells = nb.cells[:setup_end] + nb.cells[t2:]
    nbf.write(p1, NB / "lab5_part1.ipynb")
    nbf.write(p2, NB / "lab5_part2.ipynb")
    print(f"part1: {len(p1.cells)} cells, part2: {len(p2.cells)} cells")


def merge():
    p1 = nbf.read(NB / "lab5_part1_executed.ipynb", as_version=4)
    p2 = nbf.read(NB / "lab5_part2_executed.ipynb", as_version=4)
    t2 = idx(p2.cells, TRACK2)
    full = nbf.v4.new_notebook(metadata=p1.metadata)
    full.cells = p1.cells + p2.cells[t2:]
    nbf.write(full, NB / "lab5_transformer_translation.ipynb")
    executed = sum(1 for c in full.cells if c.cell_type == "code" and c.get("outputs"))
    code_n = sum(1 for c in full.cells if c.cell_type == "code")
    print(f"merged: {len(full.cells)} cells, {executed}/{code_n} code cells with outputs")


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1]]()