import pandas as pd
from pathlib import Path
import math

BASE = Path("analysis/adaptive_policy")

FILES = {
    "four_replicas": BASE / "four_replicas.csv",
    "two_tp2": BASE / "two_tp2.csv",
    "tp4": BASE / "tp4.csv",
}

POLICY_FILE = BASE / "topology_policy.csv"
RECONFIG_FILE = BASE / "reconfiguration.csv"

# ---------------------------------------------------------
# Load characterization data
# ---------------------------------------------------------

frames = []

for topology, path in FILES.items():
    df = pd.read_csv(path)
    df["topology"] = topology
    frames.append(df)

perf = pd.concat(frames, ignore_index=True)

policy = pd.read_csv(POLICY_FILE)
reconfig = pd.read_csv(RECONFIG_FILE)

keys = [
    "workload",
    "prompt_tokens_target",
    "max_output_tokens",
    "arrival_rate_rps",
]

# Reconfiguration lookup:
# (current topology, target topology) -> seconds
switch_cost = {}

for _, row in reconfig.iterrows():
    switch_cost[
        (row["from_topology"], row["to_topology"])
    ] = row["total_reconfiguration_sec"]


rows = []

# ---------------------------------------------------------
# Evaluate every workload point from every possible
# currently-running topology.
# ---------------------------------------------------------

for _, p in policy.iterrows():

    workload = p["workload"]
    prompt_tokens = int(p["prompt_tokens"])
    output_tokens = int(p["output_tokens"])
    rps = float(p["arrival_rate_rps"])

    target = p["recommended_topology"]

    point = perf[
        (perf["workload"] == workload)
        & (perf["prompt_tokens_target"] == prompt_tokens)
        & (perf["max_output_tokens"] == output_tokens)
        & (perf["arrival_rate_rps"] == rps)
    ]

    target_row = point[
        point["topology"] == target
    ].iloc[0]

    for current in FILES.keys():

        current_row = point[
            point["topology"] == current
        ].iloc[0]

        current_goodput = float(
            current_row["successes_per_offer_window_rps"]
        )

        target_goodput = float(
            target_row["successes_per_offer_window_rps"]
        )

        current_admission = float(
            current_row["admission_rate_percent"]
        )

        target_admission = float(
            target_row["admission_rate_percent"]
        )

        current_p95 = float(
            current_row["p95_e2e_ms"]
        )

        target_p95 = float(
            target_row["p95_e2e_ms"]
        )

        if current == target:

            cost = 0.0
            goodput_gain = 0.0
            admission_gain = 0.0
            latency_improvement_pct = 0.0

            break_even_sec = 0.0
            reason = "already_best"

        else:

            cost = switch_cost.get(
                (current, target)
            )

            if cost is None:
                raise RuntimeError(
                    f"Missing switch cost: "
                    f"{current} -> {target}"
                )

            goodput_gain = (
                target_goodput - current_goodput
            )

            admission_gain = (
                target_admission - current_admission
            )

            latency_improvement_pct = (
                (current_p95 - target_p95)
                / current_p95
                * 100.0
            )

            # Approximate requests lost while topology
            # is unavailable during reconfiguration.
            lost_requests = (
                current_goodput * cost
            )

            # Throughput-based break-even:
            #
            # lost requests during switch
            # ---------------------------
            # additional requests/sec afterward
            #
            # = seconds required to recover switch loss.
            if goodput_gain > 0.01:
                break_even_sec = (
                    lost_requests / goodput_gain
                )
                reason = "goodput_gain"

            elif admission_gain > 1.0:
                # Admission improves, but measured goodput
                # did not show a meaningful delta.
                break_even_sec = math.inf
                reason = "admission_gain_only"

            elif latency_improvement_pct >= 10.0:
                # Better latency, but no throughput gain.
                # Do not derive a fake throughput break-even.
                break_even_sec = math.inf
                reason = "latency_gain_only"

            else:
                break_even_sec = math.inf
                reason = "negligible_gain"

        rows.append({
            "workload": workload,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "arrival_rate_rps": rps,

            "current_topology": current,
            "target_topology": target,

            "switch_cost_sec": round(cost, 3),

            "current_admission_percent":
                round(current_admission, 2),

            "target_admission_percent":
                round(target_admission, 2),

            "admission_gain_points":
                round(admission_gain, 2),

            "current_goodput_rps":
                round(current_goodput, 2),

            "target_goodput_rps":
                round(target_goodput, 2),

            "goodput_gain_rps":
                round(goodput_gain, 2),

            "current_p95_ms":
                round(current_p95, 2),

            "target_p95_ms":
                round(target_p95, 2),

            "latency_improvement_percent":
                round(latency_improvement_pct, 2),

            "throughput_break_even_sec":
                (
                    round(break_even_sec, 2)
                    if math.isfinite(break_even_sec)
                    else "INF"
                ),

            "decision_reason": reason,
        })


result = pd.DataFrame(rows)

output = BASE / "switch_aware_policy.csv"
result.to_csv(output, index=False)

print()
print("=" * 100)
print("SWITCH-AWARE POLICY")
print("=" * 100)

interesting = result[
    result["current_topology"]
    != result["target_topology"]
]

print(
    interesting[
        [
            "workload",
            "arrival_rate_rps",
            "current_topology",
            "target_topology",
            "switch_cost_sec",
            "goodput_gain_rps",
            "latency_improvement_percent",
            "throughput_break_even_sec",
            "decision_reason",
        ]
    ].to_string(index=False)
)

print()
print(f"Saved -> {output}")
