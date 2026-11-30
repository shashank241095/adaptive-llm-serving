#!/usr/bin/env bash
set -euo pipefail
cd /workspace/llm-paper
source .venv/bin/activate
python experiments/final_comparison/run_policy_trial.py \
  --policy token_aware \
  --rep 3 \
  --trace experiments/final_comparison/config/focused_trace.json
