"""Where downloaded corpora are kept.

Defaults to ``~/.cache/mner``. On Colab, point ``MNER_DATA_DIR`` at a Google
Drive folder so downloads survive runtime resets.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path


def data_dir() -> Path:
    root = Path(os.environ.get("MNER_DATA_DIR", Path.home() / ".cache" / "mner"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def fetch(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Download ``url`` to ``dest`` once; later calls reuse the file."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mner-data-loader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        fh.write(resp.read())
    tmp.replace(dest)
    return dest
