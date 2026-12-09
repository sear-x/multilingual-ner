"""Generates ``colab_train.ipynb`` so the notebook stays reviewable as plain Python.

Run: ``python notebooks/build_colab_notebook.py``
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "sear-x/multilingual-ner"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        f"""# Multilingual NER: training runs

This notebook only *launches* the code in [`{REPO}`](https://github.com/{REPO}).
Everything it produces goes to Google Drive under `MyDrive/mner/`, so a
disconnected runtime loses nothing: re-run all cells and finished runs are skipped.

**Before running:** *Runtime → Change runtime type → GPU* (A100 or L4).
The repository is private, so add a GitHub token with read access in the
🔑 **Secrets** panel on the left, named `GITHUB_TOKEN`, and enable notebook access.

Approximate time on an A100: 3–4 hours for every experiment below.""",
    ),
    (
        "code",
        """from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE = '/content/drive/MyDrive/mner'
RUNS = f'{DRIVE}/runs'
os.makedirs(RUNS, exist_ok=True)
os.environ['MNER_DATA_DIR'] = f'{DRIVE}/data'   # downloaded corpora survive resets
os.environ['HF_HOME'] = f'{DRIVE}/hf_home'      # so do pretrained model downloads
!nvidia-smi --query-gpu=name,memory.total --format=csv""",
    ),
    (
        "code",
        f"""import subprocess
BRANCH = 'rebuild'   # change to 'main' once merged
try:
    from google.colab import userdata
    token = userdata.get('GITHUB_TOKEN')
    url = f'https://x-access-token:{{token}}@github.com/{REPO}.git'
except Exception:
    url = 'https://github.com/{REPO}.git'   # works once the repo is public
!rm -rf /content/repo
r = subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, url, '/content/repo'],
                   capture_output=True, text=True)
if r.returncode != 0:   # never echo the command: it contains the token
    raise RuntimeError('clone failed: ' + r.stderr.replace(url, '<repo url>'))
# Drop the token from the saved remote.
!git -C /content/repo remote set-url origin https://github.com/{REPO}.git
!git -C /content/repo log --oneline -1
!pip install -q -e /content/repo""",
    ),
    (
        "markdown",
        """## Run every experiment in `configs/plan.yaml`

Finished runs are skipped. To run a subset, add `--only <config name>` (repeatable).
Error analysis runs straight after each run that keeps its model.""",
    ),
    (
        "code",
        """%cd /content/repo
!mner-batch --output-root {RUNS} --analyze""",
    ),
    (
        "markdown",
        """## Bundle the small result files

Metrics, configs and analysis tables only (well under 1 MB): no weights, no
predictions. Put the zip's `results/` folder into the repo and run `mner-report`.""",
    ),
    (
        "code",
        """import glob, os, zipfile
from google.colab import files
bundle = f'{DRIVE}/results_bundle.zip'
keep = ('metrics.json', 'config.yaml', 'errors.csv', 'fragmentation.csv')
with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as zf:
    for path in glob.glob(f'{RUNS}/*/*'):
        if os.path.basename(path) in keep:
            zf.write(path, 'results/' + os.path.relpath(path, RUNS))
print(round(os.path.getsize(bundle) / 1e6, 2), 'MB')
files.download(bundle)""",
    ),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("colab_train.ipynb")
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
