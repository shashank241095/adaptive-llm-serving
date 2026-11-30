# four_replicas Characterization

## Topology
- 4 x TP1
- Model: Qwen/Qwen3-8B
- max_model_len: 8192
- Prefix caching: disabled
- Per-request metrics: enabled
- generation-config: vllm

## Workloads
- short_short: 128 input / 100 output
- long_short: 2048 input / 100 output
- short_long: 128 input / 500 output
- long_long: 2048 input / 500 output

## Observed Saturation Boundaries
- short_short: first rejection at 50 RPS
- long_short: first rejection at 20 RPS
- short_long: first rejection at 16 RPS
- long_long: first rejection at 10 RPS

## Source
Canonical characterization derived from:
trial_01

Original raw data remains under:
trial_01/raw/

Canonical summary:
characterization_summary.csv
