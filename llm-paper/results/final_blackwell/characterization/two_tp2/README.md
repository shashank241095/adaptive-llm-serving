# two_tp2 Characterization

## Topology
- 2 x TP2
- GPUs: 4 total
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
- short_short: first rejection at 60 RPS
- long_short: first rejection at 15 RPS
- short_long: no rejection through 16 RPS
- long_long: first rejection at 10 RPS

## Source
Canonical characterization derived from:
trial_01

Canonical summary:
characterization_summary.csv
