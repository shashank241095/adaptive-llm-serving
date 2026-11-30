# Offline analysis entry points

`python3 verify_artifacts.py` at the repository root performs read-only checks using the standard library. Its temporary reconstruction is automatically removed.

`bash scripts/reproduce_offline.sh NEW_OUTPUT_DIR [PROJECT_DIR]` replays the measured, modeled and tabular analysis. The default project path is the checked-in `llm-paper/`. The scripts accept explicit `--project` and `--out` paths, which must be separate and non-nested. Set `PYTHON` to the Python interpreter where `requirements.txt` is installed. The runner disables figure export and skips the diagram and figure-polish steps.

Original batch entry points and plotting scripts are retained for provenance. They accept the same project and output roots as before. The original legacy simulation code under `llm-paper/analysis/adaptive_policy_v2/` resolves input and output files next to the script. To rerun it, place its whole directory in an independent scratch tree first. Legacy correction and setup scripts under `llm-paper/results/wrap_283bcdd0c5ba/` reference `/workspace/llm-paper` and `/tmp`. For an exact run of these historical entry points, restore those paths on the isolated replication host. The portable paper analysis takes the archived correction files as input and has no dependency on those machine-specific paths.

`python3 scripts/manifest.py` checks the deposited manifest. Use `--write` only when deliberately updating the release inventory. The archived `inventory/original_full_output_manifest.csv` describes the earlier verified analysis bundle. It contains provenance entries for files that are outside the current artifact.
