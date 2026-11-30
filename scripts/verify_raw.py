"""Cross-check deposited raw inputs without installing analysis dependencies."""

import csv
import json
from itertools import permutations
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from .manifest import sha256

FOCUSED = Path("results/focused_v2_283bcdd0c5ba")
V1 = Path("results/final_comparison")
TOPOLOGIES = ("four_replicas", "two_tp2", "tp4")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_count(records, expected, label):
    ok = sum(row["success"].lower() == "true" for row in records)
    rejected = sum(row["status_code"] == "429" for row in records)
    actual = (len(records), ok, rejected, len(records) - ok - rejected)
    require(actual == tuple(map(int, expected)), f"{label}: {actual} != {expected}")


def verify_history(project):
    characterization = project / "results/final_blackwell/characterization"
    configurations = set()
    total = 0
    for topology in TOPOLOGIES:
        trial = characterization / topology / "trial_01"
        summaries = rows(trial / "summary.csv")
        require(len(summaries) == 25, f"{topology}: expected 25 configurations")
        for row in summaries:
            workload, rate = row["workload"], float(row["arrival_rate_rps"])
            configurations.add((topology, workload, rate))
            raw = trial / "raw" / f"{workload}__{rate:g}rps.csv"
            records = rows(raw)
            fields = ("requests_generated", "successful_requests", "rejected_429", "other_failures")
            verify_count(records, [row[key] for key in fields], raw.name)
            elapsed = float(row["total_benchmark_time_sec"])
            require(math.isclose(int(row["successful_requests"]) / elapsed,
                                 float(row["drain_adjusted_throughput_rps"]), abs_tol=.03),
                    f"{raw.name}: drain-adjusted throughput")
            total += len(records)
    require(len(configurations) == 75 and total == 47790, "Historical characterization totals")

    switch_rows = rows(project / "analysis/reconfiguration/reconfiguration_runs.csv")
    pairs = {(row["from_topology"], row["to_topology"]) for row in switch_rows}
    require(len(switch_rows) == 6 and pairs == set(permutations(TOPOLOGIES, 2)),
            "Historical directed transitions")
    require(all(0 <= float(row["model_health_ready_sec"]) <= float(row["total_reconfiguration_sec"]) + .1
                for row in switch_rows), "Historical transition times")

    rows_v1 = rows(project / V1 / "all_runs_summary.csv")
    policies = ("static_best", "greedy", "token_aware", "ours")
    expected = {(policy, str(rep)) for policy in policies for rep in (1, 2)}
    require(len(rows_v1) == 8 and {(r["policy"], r["repetition"]) for r in rows_v1} == expected,
            "Historical V1 run matrix")
    total = 0
    for row in rows_v1:
        run = project / V1 / row["trace_name"] / row["policy"] / f"rep_{int(row['repetition']):02}"
        files = sorted(run.glob("phase_*_requests.csv"))
        require(len(files) == 2, f"{run.name}: expected two V1 phases")
        records = [record for path in files for record in rows(path)]
        fields = ("requests", "successful", "rejected_429", "failures")
        verify_count(records, [row[key] for key in fields], run.name)
        total += len(records)
    require(total == 288000, "Historical V1 aggregate offered requests")
    print("PASS: 75 characterization configurations, six directed transitions, "
          "eight V1 trials and 288,000 V1 offered requests")


def verify_focused(repo, project):
    focused = project / FOCUSED
    protocol = json.loads((focused / "protocol.json").read_text())
    scripts = project / "experiments/final_comparison"
    require(sha256(scripts / "run_policy_trial_v2.py") == protocol["runner_sha256"], "V2 code hash")
    require(sha256(scripts / "run_focused_v2.py") == protocol["harness_sha256"], "Focused harness hash")
    decision_lines = [line.split()[1:] for line in (focused / "launch.log").read_text().splitlines()
                      if line.startswith("DECISION ")]
    decisions = []
    for horizon, policy in protocol["plan"]:
        decision = json.loads((focused / "runs" / f"{horizon}_{policy}_rep01/decision.json").read_text())
        decisions.append([horizon, policy, decision["candidate"], "SWITCH" if decision["switch"] else "STAY"])
    require(decisions == decision_lines, "Focused controller DECISION lines")
    with tempfile.TemporaryDirectory(prefix="llm-artifact-verification-") as destination:
        output = Path(destination)
        subprocess.run([sys.executable, "-B", str(repo / "scripts/01_audit_focused_v2.py"),
                        "--project", str(project), "--out", destination], check=True)
        for name in ("data/focused_v2_metrics.csv", "data/focused_v2_60s.csv",
                     "data/focused_v2_success_latency.csv", "data/focused_v2_errors.csv",
                     "data/focused_v2_provenance.csv", "tables/focused_v2_comparisons.csv"):
            require(rows(output / name) == rows(repo / name), f"Raw reconstruction differs: {name}")
    print("PASS: V2 runner hashes, decisions, raw outcomes, token counts, completion bins and latencies")


def verify(repo):
    project = repo / "llm-paper"
    verify_history(project)
    verify_focused(repo, project)
