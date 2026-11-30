import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/adaptive_policy_v2"

TOPOLOGIES = ["four_replicas", "two_tp2", "tp4"]
SAFETY = 1.25

# Load revised throughput estimates
matrix = {}

for topology in TOPOLOGIES:
    path = (
        ROOT / "results/final_blackwell/characterization"
        / topology / "trial_01/summary.csv"
    )

    with open(path) as f:
        for row in csv.DictReader(f):
            key = (
                row["workload"],
                float(row["arrival_rate_rps"])
            )

            matrix.setdefault(key, {})[topology] = float(
                row["drain_adjusted_throughput_rps"]
            )

# Reuse existing profiled switching costs
costs = {}

with open(ROOT / "analysis/adaptive_policy/switch_aware_policy.csv") as f:
    for row in csv.DictReader(f):
        source = row["current_topology"]
        target = row["target_topology"]
        cost = float(row["switch_cost_sec"])

        if source != target and cost > 0:
            key = (source, target)
            costs[key] = max(costs.get(key, 0), cost)

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

topology_rows = []
switch_rows = []

for (workload, rps), values in sorted(matrix.items()):

    if set(values) != set(TOPOLOGIES):
        raise ValueError(f"Incomplete matrix: {workload}, {rps}")

    best = max(values, key=values.get)

    topology_rows.append({
        "workload": workload,
        "arrival_rate_rps": rps,
        **values,
        "recommended_topology": best,
        "estimated_throughput_rps": values[best]
    })

    for current in TOPOLOGIES:
        gain = values[best] - values[current]
        target = best if gain > 0 else current

        if current == target:
            cost = 0
            break_even = 0
            required = 0
            reason = "already_best"
        else:
            cost = costs[(current, target)]

            # Correct total-horizon break-even formula
            break_even = values[target] * cost / gain
            required = break_even * SAFETY
            reason = "throughput_gain"

        switch_rows.append({
            "workload": workload,
            "arrival_rate_rps": rps,
            "current_topology": current,
            "target_topology": target,
            "current_throughput_rps": values[current],
            "target_throughput_rps": values[target],
            "throughput_gain_rps": round(gain, 3),
            "switch_cost_sec": cost,
            "break_even_total_sec": round(break_even, 3),
            "required_duration_sec": round(required, 3),
            "decision_reason": reason
        })

write_csv(OUT / "topology_policy.csv", topology_rows)
write_csv(OUT / "switch_aware_policy.csv", switch_rows)

print("V2 policy generation complete")
print(f"Workload configurations: {len(topology_rows)}")
print(f"Switching configurations: {len(switch_rows)}")
print(f"Output directory: {OUT}")
