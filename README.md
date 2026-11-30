# When Does Reconfiguration Pay Off?

Companion artifacts for *When Does Reconfiguration Pay Off? A Cost-Aware Study of Adaptive Parallelism in Distributed LLM Serving*, a 2026 manuscript by Shashank Mishra and Shweta Mishra.

## Research question

When does switching inference topology recover its restart and readiness cost before a workload ends? The experiments use Qwen3-8B and vLLM under a fixed four-GPU budget. A FastAPI gateway admits and schedules requests, an observer estimates the workload, and a controller selects whether to preserve the deployed topology or restart the engines in a different grouping.

The historical characterization measures **Four Replicas** (four TP1 engines), **Two TP2** (two TP2 engines), and **TP4** (one TP4 engine) across 75 workload–rate configurations and all six directed transitions. Eight V1 trials compare four policies across two repetitions. The separate V2 evaluation has six single-repetition policy–horizon cells. It offers 12 long-input/long-output requests per second, with 2,048 input and 500 output tokens, for either 900 or 1,800 seconds.

For the focused V2 policy, switching pays when the extra completions at the candidate rate offset service lost during transition. The controller uses frozen rates, a measured switch cost and a 1.25 safety factor. In this controlled setting it receives the exact phase duration as a hint. The frozen Long–Long rates are 2.167 and 4.433 completions/s for Two TP2 and Four Replicas. The 545.017 s frozen cost gives a 1,066.22 s economic break-even and a 1,332.78 s policy threshold, both measured in *remaining* time.

## Principal results

| Focused comparison | V2 vs. baseline | Relative change |
|---|---:|---:|
| 900 s, vs. Greedy | 2,357 vs. 1,421 within-window completions | +65.87% |
| 1,800 s, vs. Static-Current | 6,035 vs. 5,006 within-window completions | +20.56% |
| 1,800 s, vs. Static-Current | 58.97 vs. 111.45 s successful-response P95 | −47.08% |

V2 stayed on Two TP2 for the short trial and switched to Four Replicas for the long trial. Preconfigured Static-Best completed the most requests in both horizons. It starts on Four Replicas and excludes one-time setup from the offered window. Across six focused trials, 97,200 requests produced 26,481 within-window completions and 28,010 HTTP 200s after counting drained responses. The remaining outcomes were 58,924 HTTP 429s and 10,266 switch-associated HTTP 503s. Successful responses had zero token mismatches. Latency is nearest-rank P95 over successful responses, and switch-time unavailability is reported separately. The single repetition per focused cell and supplied duration limit generalization. The sensitivity tables and figures are deterministic model calculations.

## Verify the artifact offline

Run from the repository root with Python 3.12 or later. This command uses the standard library and requires neither GPU hardware nor network access.

```sh
python3 verify_artifacts.py
```

It verifies the full SHA-256 inventory, reconstructs HTTP outcomes, token counts, within-window completions and latency percentiles from all six original V2 request CSVs, reconciles decisions and switch timings, and checks historical request totals, model grid dimensions and the figure inventory.

To reconstruct the paper's data tables, install the pinned analysis dependency, then run the portable pipeline with a fresh output directory outside `llm-paper/`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements.txt
PYTHON="$PWD/.venv/bin/python" bash scripts/reproduce_offline.sh ../reproduced-data
```

After dependency installation the pipeline runs entirely offline. It resolves the bundled project relative to the script, independently compares the raw inputs with the source summaries, and writes data, reports and tables to the requested directory. It leaves all original figure files intact. To use another extracted project, pass its `llm-paper` directory as the optional second argument. See [analysis entry points](scripts/README.md) and [GPU replication](docs/GPU_REPLICATION.md).

## Repository contents

| Path | Contents |
|---|---|
| `llm-paper/app/` | Original gateway, schedulers, worker code and workload observer. |
| `llm-paper/experiments/` | Historical, V1 and V2 policies, workload configurations and experiment runners. |
| `llm-paper/results/` | Original request CSVs, run and switch logs, manifests, summaries and focused calibration. |
| `llm-paper/analysis/`, `llm-paper/recovery/` | Historical policy tables and simulations, version pins, model configuration and supplemental runners. |
| `reconfig_logs/` | Worker-side historical and focused transition logs. |
| `data/`, `tables/`, `reports/` | Preserved measured and modeled outputs, publication table inputs and verification reports. |
| `figures/` | 20 indexed paper figures in PDF, SVG and PNG, plus four prior variants in a separate directory. |
| `scripts/`, `inventory/` | Offline analysis, verification support and source provenance. |

The original study used four NVIDIA RTX PRO 4500 Blackwell Server Edition GPUs, Python 3.12.3, PyTorch 2.13.0+cu129, vLLM 0.30.0+cu129 and CUDA SDK 12.9.2. New GPU runs use the checked-in experimental code on an isolated Linux host. Hardware matching, dependency restoration, remeasurement and the fixed-calibration protocol are documented in [GPU replication](docs/GPU_REPLICATION.md).

Citation metadata is in [CITATION.cff](CITATION.cff). This local candidate awaits author approval and licensing decisions before public release. [Release audit](PUBLIC_RELEASE_AUDIT.md).
