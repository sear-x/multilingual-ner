#!/usr/bin/env bash
# Runs on a Colab VM (uploaded and started by the `colab` CLI from a local machine).
# Unpacks the project, installs it, and starts the experiment batch in the background
# so it survives the CLI disconnecting. Progress: /content/runs/batch.log
#
#   bash colab_remote.sh smoke   # 1-minute pipeline check on the GPU, in the foreground
#   bash colab_remote.sh full    # every experiment in configs/plan.yaml, detached
#   bash colab_remote.sh full uner_en_xlmr-base_skipmark ...   # only the named configs, detached
set -euo pipefail

MODE="${1:-smoke}"
shift || true
ONLY=()
for name in "$@"; do ONLY+=(--only "$name"); done
cd /content
rm -rf repo && mkdir repo && tar -xzf mner.tar.gz -C repo
pip install -q -e /content/repo 2>&1 | tail -n 2
export MNER_DATA_DIR=/content/data
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p /content/runs
cd /content/repo
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$MODE" = "smoke" ]; then
  mner-train --config configs/smoke.yaml --output-root /content/smoke_runs
else
  nohup mner-batch --output-root /content/runs --analyze "${ONLY[@]}" > /content/runs/batch.log 2>&1 &
  echo "started batch, pid $!"
fi
