# GPU experiment replication

Use a disposable Linux x86-64 host or container with four compatible NVIDIA GPUs. The measured host used RTX PRO 4500 Blackwell Server Edition GPUs, driver 595.112.07, CUDA SDK 12.9.2, Python 3.12.3, uv 0.13.1, PyTorch 2.13.0+cu129 and vLLM 0.30.0+cu129. Compare `nvidia-smi topo -m` with the preserved GPU topology report. The original base image digest is unavailable.

The restart-based runners can terminate all visible vLLM serving processes and require exclusive GPUs. They use ports 8000 and 8101–8104 and may bind workers to all interfaces. Keep those ports on an isolated network or inside the container. Use a writable workspace dedicated to this run. The scripts retain the original `/workspace/llm-paper`, `/workspace/reconfig_logs`, `/workspace/huggingface`, and `/workspace/vllm-cache` paths so the archived runner hashes remain verifiable.

## Restore the environment

From the artifact root, stage the source and calibration in an empty workspace. Commands below write to the experimental host and are intended for future replication.

```sh
set -e
mkdir /workspace/llm-paper
mkdir -p /workspace/reconfig_logs
cp -a llm-paper/. /workspace/llm-paper/
cd /workspace/llm-paper
uv venv --python 3.12.3 .venv
uv pip sync --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match \
  results/focused_v2_283bcdd0c5ba/pip-freeze.txt
source .venv/bin/activate
set -a
source recovery/runtime.env.example
set +a
hf download Qwen/Qwen3-8B --revision "$(cat recovery/model-config/revision.txt)"
```

The freeze includes the exact vLLM wheel URL. The secondary index is for the pinned CUDA-compatible PyTorch wheels. If the pinned wheel or other binary dependency cannot be restored, record the replacement as an environment deviation. The upstream model download includes the tokenizer and weight shards. Verify that the Hugging Face cache ref for the model resolves to `b968826d9c46dd6066d109eabc6255188de91218` before setting `HF_HUB_OFFLINE=1`. The code requests the model by name. On a fresh cache, if downloading the exact hash did not create `refs/main`, create that ref pointing to the downloaded revision within this disposable cache. This binds name-based cache lookups to the recorded snapshot. Requirements for gateway-only installation are under `recovery/pod-tmp/`.

## Replay the focused protocol with frozen inputs

Move the copied focused **output** directory aside to make room for the new experiment. Keep `results/capacity_283bcdd0c5ba/`, `results/long_long_283bcdd0c5ba/`, and `results/wrap_283bcdd0c5ba/corrected/` in the replication tree. The harness checks that those inputs agree before it runs. Offline verification uses the original files in the artifact checkout.

```sh
export HF_HUB_OFFLINE=1
bash experiments/final_comparison/preflight.sh
mv results/focused_v2_283bcdd0c5ba /workspace/focused-v2-archived
uvicorn app.main:app --host 127.0.0.1 --port 8000 > /workspace/gateway-replication.log 2>&1 &
curl --retry 15 --retry-connrefused --retry-delay 2 --fail http://127.0.0.1:8000/health
flock -n /tmp/llm-capacity.lock python -u experiments/final_comparison/run_focused_v2.py --run
```

The focused harness establishes topology, runs the fixed order from `protocol.json`, validates token counts, and retains all raw outcomes. The new output path is `results/focused_v2_283bcdd0c5ba/`. Compare the new decisions, switch timings, response counts and success latency against the archived data. Identical counts are unlikely because readiness, timing and serving capacity are hardware- and runtime-dependent.

## Replicate the upstream measurements

Use independent working copies or move aside the corresponding copied outputs before each stage. The legacy programs may write to fixed output paths or append to existing CSVs. The preserved results are the benchmark specification and a comparison target.

1. **Characterization.** Start each of the three topologies in turn using the topology definitions and runner helpers in `experiments/final_comparison/run_policy_trial.py`. Run `python experiments/characterization/run_characterization.py --topology TOPOLOGY --trial 1 --profile scout --results-root NEW_DIRECTORY`. The three archived `trial_01/metadata.json` files record the original 25-cell workload map, duration, cooldown, seed, and rate order. To override rates, export the metadata's `workloads` object as a JSON file and pass it with `--rates-file`.
2. **Directed reconfiguration.** Run `python experiments/reconfiguration/run_all_reconfigurations.py --runs 1` on the isolated host. Preserve a fresh `analysis/reconfiguration/reconfiguration_runs.csv` and the worker logs. The phase-readiness timestamps in the switch log are cumulative.
3. **Historical V1 policy runs.** Use the original policy tables for a frozen replay. Move aside `results/final_comparison/` in the replication tree. Run `bash experiments/final_comparison/runs/run_01_static_best_rep1.sh` through `run_08_ours_rep2.sh` in numeric order, or call `run_policy_trial.py` with the same flags. The archived experiment used two repetitions per policy. The remaining prewritten wrappers describe a third repetition beyond the eight completed trials.
4. **Steady-state and TP2 checks.** Use `experiments/steady_state_validation/run.py`, which writes a timestamped directory. Use the characterization runner with Two TP2 and a single 60 RPS Short–Short cell for the paired TP2 check. Inspect the archived diagnostic data and worker log flags for the sampler configuration. An exact standalone launch recipe for the historical sampler-off diagnostic and its original container digest were not recovered, so record the comparison as a replication with that limitation.
5. **Fresh V2 calibration.** In a separate replay tree, move aside `results/capacity_283bcdd0c5ba/`, `results/long_long_283bcdd0c5ba/` and `results/wrap_283bcdd0c5ba/corrected/`. Start the gateway and establish Two TP2. Run `python -u recovery/pod-tmp/run_capacity_validation_final.py`; it starts from healthy Two TP2 and leaves Four Replicas. Then run `python -u recovery/pod-tmp/run_long_long_screening.py` from healthy Four Replicas. The screening returns to Two TP2. Run the preserved `results/wrap_283bcdd0c5ba/analyze_corrected.py` with the matching venv and `PYTHONPATH=/workspace/llm-paper` to rebuild the correction from the new measurements. Review failures, token counts, rate tables and the two verified switch directions. The focused harness assumes Four Replicas dominates the calibrated workloads and checks expected smoke-test decisions. If those checks fail with new measurements, report the deviation. Do not blend new calibration with the archived one or bypass validity checks.

The portable CPU-side verification and tables in the repository root consume the archived study. New runs should retain their own manifests, raw CSVs, logs, dependency freeze and GPU inventory.
