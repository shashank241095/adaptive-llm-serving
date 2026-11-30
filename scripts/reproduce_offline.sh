#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname -- "$here")"
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash scripts/reproduce_offline.sh NEW_OUTPUT_DIR [PROJECT_DIR]" >&2
    exit 2
fi
output="$1"
project="${2:-$repo/llm-paper}"
python_bin="${PYTHON:-python3}"
if [[ -e "$output" || -L "$output" ]]; then
    echo "Choose a new output directory: $output" >&2
    exit 2
fi
export ARTIFACT_SKIP_FIGURES=1
export PYTHONDONTWRITEBYTECODE=1

for script in 00_inventory 01_audit_focused_v2 03_break_even_sensitivity 04_characterization \
    05_reconfiguration 06_hardware_variability 07_historical_v1 08_calibration_accuracy \
    12_publication_tables; do
    "$python_bin" "$here/$script.py" --project "$project" --out "$output"
done
echo "Reconstructed data and tables in $output."
