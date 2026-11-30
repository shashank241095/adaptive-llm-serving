# Public release audit

**Technical verification passed. Publication remains pending author approval and licensing.** This is a local release candidate for the 2026 manuscript *When Does Reconfiguration Pay Off? A Cost-Aware Study of Adaptive Parallelism in Distributed LLM Serving*, by Shashank Mishra and Shweta Mishra.

Audit date: November 29, 2026. The working directory supplied to the session was projectless. Two manuscript-adjacent artifact candidates contained the same files. The release tree was staged in a fresh directory from the latest candidate. Neither source candidate nor any original backup was edited. Release content was prepared without a commit, push, remote publication or GPU run.

## Integrated files and provenance

| Area | Integrated evidence |
|---|---|
| Inference implementation | Gateway, worker, scheduler, observer and pre-adaptive snapshots under `llm-paper/app/`. Original experiment and reconfiguration runners, V1 and V2 controllers, 12 V1 shell wrappers and trace configurations under `llm-paper/experiments/`. |
| Original measurements | The complete primary archive's research directory structure and all 184 experimental and analysis CSVs within `llm-paper/`. Includes raw requests, original summaries, manifests, decisions, switch logs, GPU topology and environment metadata, failed and partial historical attempts, and their logs. |
| Reconfiguration and calibration | 103 worker logs under `reconfig_logs/`, four characterization worker logs recovered from the supplement, six historical directed transition measurements, second-pod steady-state and TP2 diagnostic results, current-pod capacity and Long–Long screening data, and the final V2 protocol and frozen calibration. |
| Supplemental reproduction inputs | Exact temporary capacity and Long–Long runners, gateway requirements, Python venv configuration, OS and CUDA descriptors, model revision, model configuration, generation config and upstream terms for those model files. The gateway environment file was replaced by a documented example with the reproducible settings. |
| Paper outputs | 15 derived data CSVs, all 11 archived table/figure-index files, archived reports, 20 indexed publication figures in PDF, SVG and PNG, and four earlier figure variants in the same three formats. All 72 figure files are byte-identical to the verified analysis. |
| Release tooling | Portable CPU-only pipeline, raw-data and SHA-256 verification, replication guide, README, CFF citation and targeted ignore rules. |

`inventory/research-source-integrity.csv` records 565 exact matches and the original and release hashes for the seven privacy-filtered metadata files. The two focused V2 code hashes match the values recorded at experiment time. The four original backup archives under the supplied backup directory passed gzip checks. The previous-pod and checkpoint inventories, and the supplemental backups, were checked for missing study inputs. The original archives remain separate.

## Offline validation

The dependency-free verifier ran with Python 3.12. It read the original per-request records, reconciled historical response totals, and cross-checked each focused run against the manifest, summary JSON, aggregate CSV, controller decision and launch log. For switching runs it reconciled the inner switch log with the enclosing harness time. The verifier also checked the reporting and model-sensitivity datasets and the three deposited formats of each indexed figure.

| Check | Reconstructed result |
|---|---:|
| First-pod characterization | 75 configurations, 47,790 offered requests |
| Historical directed transitions | 6 |
| V1 | 8 trials, 288,000 offered requests |
| V2 | 6 valid trials, 97,200 offered requests |
| V2 within-window successes | 26,481 |
| V2 HTTP 200, including drain | 28,010 |
| V2 HTTP 429 / 503 | 58,924 / 10,266 |
| Successful V2 responses with token mismatches | 0 |
| V2 Short vs. Greedy, within-window completions | 2,357 vs. 1,421, +65.87% |
| V2 Long vs. Static-Current, within-window completions | 6,035 vs. 5,006, +20.56% |
| V2 Long vs. Static-Current, successful-response P95 | 58,972.605 vs. 111,446.606 ms, −47.08% |

The portable offline replay with the verified Matplotlib 3.10.8 environment independently produced all 15 deposited analysis CSVs and all 10 generated table files byte for byte. The remaining archived table file is the index of frozen figures. The replay generated no figures. `SHA256SUMS` inventories the entire release tree apart from itself and transient local tooling caches.

## Security and privacy

- Scanned the staged sources, CSVs, logs, structured metadata, documentation and figure contents. PDF checks covered extracted text and document metadata. SVGs were scanned as text and PNG text chunks were decoded. Pattern and targeted checks covered common service tokens, API and cloud keys, private SSH material, authentication headers, user-specific paths, public or private service endpoints, email addresses and host identifiers. The remaining SSH filename matches are ignore rules. Loopback and wildcard bind addresses document the experiment configuration. The pod-scoped suffix in historical result paths is retained as an experiment identifier without credentials or a service endpoint.
- Replaced GPU UUIDs and unit serial numbers in four GPU inventory text files and the container hostname in three characterization metadata JSONs. Only identifier fields changed. Measurement CSVs, calibration inputs, tables, figures and controller code retain their original bytes. The private archives preserve the unfiltered inventory.
- The staged tree excludes private archive bundles, virtual environment binaries, model weights, provider bootstrap files, actual environment files, credentials, generated caches and manuscript/template packages. The added upstream license text applies to the copied Qwen model configuration files. Repository-wide code and data licensing remains open.
- This scan is scoped to the staged worktree. A future import into an existing Git repository requires a separate history scan. The GPU launchers use broad worker shutdown and network binds by design, so replication requires an isolated host as documented.

## Size and remaining dependencies

The staged worktree is approximately **155 MiB**. The largest file is `llm-paper/results/final_gateway.log` at **24,493,013 bytes (23.36 MiB)**. No file reaches GitHub's 50 MiB Git warning or 100 MiB individual-file limit, so none of the staged files requires LFS or separate storage for size. Original private archives and model weights remain outside the release by scope. [GitHub large-file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

No missing primary raw data, calibration tables or publication figures were found. A fresh GPU host must obtain the pinned Qwen3-8B weights/tokenizer and restore CUDA, Python and package binaries from the version pins. The original base image digest and a standalone launcher for the historical sampler-off TP2 diagnostic were unavailable. The diagnostic captures and worker logs remain included. The focused replication instructions retain the original absolute Linux workspace paths and explain how to isolate new outputs. The GPU replay has yet to be run on a fresh host.

The citation names and order were checked against both local manuscript drafts. `CITATION.cff` identifies the preferred reference as unpublished, with year 2026. Before making the repository public, approve the code/data reuse terms, confirm author authorization and verify the actual publication target and its history. [Citation File Format schema guide](https://github.com/citation-file-format/citation-file-format/blob/main/schema-guide.md).
