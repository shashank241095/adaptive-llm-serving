#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "Usage: bash $0 PROJECT FINAL_ANALYSIS" >&2; exit 2; fi
HERE="$(cd "$(dirname "$0")" && pwd)"
for script in 00_inventory.py 01_audit_focused_v2.py 02_plot_focused_v2.py 03_break_even_sensitivity.py; do
    python "$HERE/$script" --project "$1" --out "$2"
done
