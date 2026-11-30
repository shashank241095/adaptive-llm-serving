#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for script in 09_system_architecture 10_gpu_topologies 11_controller_workflow 12_publication_tables 14_polish_figures 13_final_reproducibility; do
 python "$HERE/$script.py" --project "$1" --out "$2"
done
