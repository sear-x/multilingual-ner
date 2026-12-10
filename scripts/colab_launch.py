"""Run on the Colab VM via ``colab exec -s <session> -f scripts/colab_launch.py``.

Starts ``colab_remote.sh`` (uploaded to /content beforehand) and prints its output. The setup part
runs in the foreground; the batch itself is detached by the shell script, so this returns once the
batch has started. Configs to run: the MNER_ONLY environment variable (space separated), or all.
"""

import os
import subprocess

only = os.environ.get("MNER_ONLY", "").split()
result = subprocess.run(
    ["bash", "/content/colab_remote.sh", "full", *only], capture_output=True, text=True, check=False
)
print(result.stdout[-3000:])
print(result.stderr[-3000:])
print("exit code", result.returncode)
