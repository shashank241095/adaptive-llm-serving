# Final comparison bundle

Measured GPU policies:

1. Static-Best x3
2. Greedy x3
3. Token-Aware x3
4. Ours (reconfiguration-aware) x3

Oracle is analytical/offline, so there is intentionally no GPU script for Oracle.

## Current trace

`config/focused_trace.json`

- long_short @ 20 RPS for 600 s
- long_short @ 20 RPS for 1200 s
- adaptive policies start from TP4

The trace is external JSON, so it can be replaced later without modifying the 12 wrappers.

## Policy definitions

- Static-Best: chooses one single topology with hindsight from the existing characterization summaries; it is preconfigured before measured traffic and never switches.
- Greedy: uses `topology_policy.csv` and immediately follows the empirical winner for workload + nearest RPS, ignoring reconfiguration cost.
- Token-Aware: uses only `RPS * (prompt_tokens + max_output_tokens)`. Two thresholds are auto-calibrated from existing characterization winner labels with constrained mapping low->TP4, medium->2xTP2, high->4xTP1. It ignores future duration and switch cost.
- Ours: uses `switch_aware_policy.csv`, conservative runtime-aware switch cost, rescaled break-even, and the existing 1.25x safety factor.

All four policies use the same exact prompt generator, gateway, vLLM flags, traffic generator, observer stability rule, and result schema.

## Install into the repo

Copy this directory to:

`/workspace/llm-paper/experiments/final_comparison`

## Preflight

```bash
cd /workspace/llm-paper
source .venv/bin/activate
bash experiments/final_comparison/preflight.sh
```

## Run one specific experiment

```bash
bash experiments/final_comparison/runs/run_02_greedy_rep1.sh
```

## Run all 12 unattended

```bash
cd /workspace/llm-paper
nohup bash experiments/final_comparison/run_all_12.sh \
  > results/final_comparison_driver.log 2>&1 < /dev/null &
echo $!
```

Monitor:

```bash
tail -f results/final_comparison_driver.log
```

## Outputs

Each measured run writes to:

`results/final_comparison/<trace>/<policy>/rep_XX/`

including `manifest.json`, `decisions.csv`, `switches.csv`, raw request CSVs, `phase_summary.csv`, and `trace_summary.json`.

Aggregate:

`results/final_comparison/all_runs_summary.csv`

## Important

Run `preflight.sh` before the expensive batch. The master script uses `set -e`, so it stops on the first failed trial instead of continuing and mixing bad data with good data.
