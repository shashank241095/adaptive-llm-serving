#!/bin/bash

cd /workspace/llm-paper
source .venv/bin/activate

echo "===== PREPARING FINAL SCREENING ====="

if [ ! -d results/long_long_283bcdd0c5ba ]; then

python - <<'PY'
from pathlib import Path

s = Path(
    "/tmp/run_capacity_validation_final.py"
).read_text()

changes = [
    (
        'OUT = Path("/workspace/llm-paper/results/capacity_283bcdd0c5ba")',
        'OUT = Path("/workspace/llm-paper/results/long_long_283bcdd0c5ba")'
    ),
    (
        '("short_short", 60, 128, 100),',
        '("long_long", 12, 2048, 500),'
    ),
    (
        '("short_long", 16, 128, 500)',
        ''
    ),
    (
        'await asyncio.to_thread(wait_ready, "two_tp2")',
        'await asyncio.to_thread(wait_ready, "four_replicas")'
    ),
    (
        'for topology in ["two_tp2", "four_replicas"]:',
        'for topology in ["four_replicas", "two_tp2"]:'
    ),
    (
        'if topology == "four_replicas":',
        'if topology == "two_tp2":'
    ),
    (
        '"from": "two_tp2",',
        '"from": "four_replicas",'
    )
]

for old, new in changes:
    assert s.count(old) == 1, (
        "Unexpected source: " + old
    )
    s = s.replace(old, new, 1)

p = Path("/tmp/run_long_long_screening.py")
p.write_text(s)

compile(s, str(p), "exec")

print("Screening runner prepared successfully")
PY

if [ "$?" -eq 0 ]; then
    python -u /tmp/run_long_long_screening.py
else
    echo "Runner preparation failed"
fi

else
    echo "Existing Long-Long results found; skipping rerun"
fi

echo "===== STARTING OFFLINE ANALYSIS ====="

python -u results/wrap_283bcdd0c5ba/analyze.py

echo "===== WORKFLOW FINISHED ====="
