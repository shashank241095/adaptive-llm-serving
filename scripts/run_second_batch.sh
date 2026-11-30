#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for script in 04_characterization 05_reconfiguration 06_hardware_variability 07_historical_v1 08_calibration_accuracy; do
  python "$HERE/$script.py" --project "$1" --out "$2"
done
