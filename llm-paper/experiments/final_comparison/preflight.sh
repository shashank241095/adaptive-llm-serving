#!/usr/bin/env bash
set -euo pipefail
cd /workspace/llm-paper
source .venv/bin/activate

echo '=== FINAL COMPARISON PREFLIGHT ==='
python -m py_compile experiments/final_comparison/run_policy_trial.py
for f in \
  analysis/adaptive_policy/topology_policy.csv \
  analysis/adaptive_policy/switch_aware_policy.csv \
  experiments/characterization/run_characterization.py \
  experiments/final_comparison/config/focused_trace.json; do
  test -f "$f" || { echo "MISSING: $f"; exit 1; }
done
GPU_COUNT=$(nvidia-smi -L | wc -l | tr -d ' ')
[ "$GPU_COUNT" -eq 4 ] || { echo "Expected 4 GPUs, found $GPU_COUNT"; exit 1; }
echo 'Python syntax: OK'
echo 'Required files: OK'
echo '4 GPUs: OK'
echo -n 'Gateway: '
if curl -fsS http://127.0.0.1:8000/health >/dev/null; then echo OK; else echo 'not running (runner will attempt startup)'; fi
echo '=== PREFLIGHT COMPLETE ==='
