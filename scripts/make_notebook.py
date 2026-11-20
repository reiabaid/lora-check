"""Convert a '# %% [cell N] Title' marked .py file into a clean Colab-compatible .ipynb.

Usage: python scripts/make_notebook.py notebooks/01_setup_cells.py notebooks/01_setup.ipynb
- Text before the first marker becomes the opening markdown cell.
- Each marker becomes a markdown title cell followed by a code cell (marker line removed).
- Every cell gets a unique id (required by nbformat 4.5) and the notebook is marked for a T4 GPU.
"""
import json
import re
import sys
import uuid

MARK = re.compile(r"^# %%\s*(?:\[cell (\w+)\])?\s*(.*)$")


def _lines(text: str) -> list:
    """Notebook 'source' format: list of lines, each keeping its newline except the last."""
    return text.strip("\n").splitlines(keepends=True)


def convert(src: str, title: str) -> dict:
    """Split source text on '# %%' markers into nbformat 4.5 cells."""
    parts = re.split(r"(?m)^(?=# %%)", src)
    head, blocks = parts[0], parts[1:]
    if not blocks:
        raise ValueError("no '# %%' markers found")
    cells = []

    def md(text: str) -> None:
        cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:12], "metadata": {},
                      "source": _lines(text)})

    intro = "\n".join(l[1:].strip() if l.startswith("#") else l for l in head.splitlines()).strip()
    md(f"# {title}\n\n{intro}" if intro else f"# {title}")
    for b in blocks:
        first, _, rest = b.partition("\n")
        m = MARK.match(first)
        num, name = (m.group(1), m.group(2).strip()) if m else ("", first)
        md(f"## Cell {num}: {name}" if num else f"## {name}")
        cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:12], "metadata": {},
                      "execution_count": None, "outputs": [], "source": _lines(rest)})
    return {"cells": cells,
            "metadata": {"accelerator": "GPU",
                         "colab": {"name": title, "provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    src_path, out_path = sys.argv[1], sys.argv[2]
    name = out_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    nb = convert(open(src_path, encoding="utf-8").read(), name)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {out_path} with {len(nb['cells'])} cells")
