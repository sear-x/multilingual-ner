"""Run on the Colab VM: zip the small result files (and optionally one model) for download.

Writes /content/results_bundle.zip with every run's metrics.json, config.yaml and analysis CSVs,
plus batch_status.jsonl and batch.log. If DEMO_RUN names a run directory that has a model/ folder,
that model is zipped separately into /content/demo_model.zip.
"""

import json
import zipfile
from pathlib import Path

RUNS = Path("/content/runs")
SMALL = {"metrics.json", "config.yaml", "errors.csv", "fragmentation.csv"}
DEMO_RUN = "uner_multi_xlmr-base__seed42"

statuses = [json.loads(line) for line in (RUNS / "batch_status.jsonl").read_text().splitlines() if line]
failed = [s for s in statuses if s.get("status") != "ok"]
print(f"status lines: {len(statuses)}, not ok: {len(failed)}")
for s in failed:
    print("  FAILED:", s)

with zipfile.ZipFile("/content/results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(RUNS.rglob("*")):
        if path.is_file() and (path.name in SMALL or path.parent == RUNS):
            zf.write(path, path.relative_to(RUNS))
print("results_bundle.zip", Path("/content/results_bundle.zip").stat().st_size, "bytes")

model_dir = RUNS / DEMO_RUN / "model"
if model_dir.is_dir():
    with zipfile.ZipFile("/content/demo_model.zip", "w", zipfile.ZIP_STORED) as zf:
        for path in sorted(model_dir.rglob("*")):
            if path.is_file():
                zf.write(path, Path("model") / path.relative_to(model_dir))
    print("demo_model.zip", Path("/content/demo_model.zip").stat().st_size, "bytes")
