#!/usr/bin/env bash
set -euo pipefail
cd /workspace/llm-paper
mkdir -p results/final_comparison

bash experiments/final_comparison/preflight.sh

echo "===== RUN 1/12: run_01_static_best_rep1.sh ====="
bash experiments/final_comparison/runs/run_01_static_best_rep1.sh
echo "===== COMPLETE 1/12 ====="

echo "===== RUN 2/12: run_02_greedy_rep1.sh ====="
bash experiments/final_comparison/runs/run_02_greedy_rep1.sh
echo "===== COMPLETE 2/12 ====="

echo "===== RUN 3/12: run_03_token_aware_rep1.sh ====="
bash experiments/final_comparison/runs/run_03_token_aware_rep1.sh
echo "===== COMPLETE 3/12 ====="

echo "===== RUN 4/12: run_04_ours_rep1.sh ====="
bash experiments/final_comparison/runs/run_04_ours_rep1.sh
echo "===== COMPLETE 4/12 ====="

echo "===== RUN 5/12: run_05_static_best_rep2.sh ====="
bash experiments/final_comparison/runs/run_05_static_best_rep2.sh
echo "===== COMPLETE 5/12 ====="

echo "===== RUN 6/12: run_06_greedy_rep2.sh ====="
bash experiments/final_comparison/runs/run_06_greedy_rep2.sh
echo "===== COMPLETE 6/12 ====="

echo "===== RUN 7/12: run_07_token_aware_rep2.sh ====="
bash experiments/final_comparison/runs/run_07_token_aware_rep2.sh
echo "===== COMPLETE 7/12 ====="

echo "===== RUN 8/12: run_08_ours_rep2.sh ====="
bash experiments/final_comparison/runs/run_08_ours_rep2.sh
echo "===== COMPLETE 8/12 ====="

echo "===== RUN 9/12: run_09_static_best_rep3.sh ====="
bash experiments/final_comparison/runs/run_09_static_best_rep3.sh
echo "===== COMPLETE 9/12 ====="

echo "===== RUN 10/12: run_10_greedy_rep3.sh ====="
bash experiments/final_comparison/runs/run_10_greedy_rep3.sh
echo "===== COMPLETE 10/12 ====="

echo "===== RUN 11/12: run_11_token_aware_rep3.sh ====="
bash experiments/final_comparison/runs/run_11_token_aware_rep3.sh
echo "===== COMPLETE 11/12 ====="

echo "===== RUN 12/12: run_12_ours_rep3.sh ====="
bash experiments/final_comparison/runs/run_12_ours_rep3.sh
echo "===== COMPLETE 12/12 ====="

echo "ALL 12 FINAL COMPARISON RUNS COMPLETE"
echo "Summary: /workspace/llm-paper/results/final_comparison/all_runs_summary.csv"
