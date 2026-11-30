import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOPS = ["four_replicas", "two_tp2", "tp4"]
POLICIES = ["static_best", "greedy", "token_aware", "ours_v2"]

SAFETY = 1.25

TOKENS = {
    "short_short": (128, 100),
    "short_long": (128, 500),
    "long_short": (2048, 100),
    "long_long": (2048, 500),
}

# Load throughput estimates
matrix = {}

with open(ROOT / "topology_policy.csv") as f:
    for r in csv.DictReader(f):
        key = (r["workload"], float(r["arrival_rate_rps"]))
        matrix[key] = {
            t: float(r[t]) for t in TOPS
        }


# Load frozen historical switching costs
costs = {}

with open(ROOT / "switch_costs_frozen.csv") as f:
    for r in csv.DictReader(f):
        costs[
            r["from_topology"],
            r["to_topology"]
        ] = float(r["effective_switch_sec"])


def token_target(workload, rps):
    p, o = TOKENS[workload]
    pressure = rps * (p + o)

    if pressure <= 3850:
        return "tp4"
    if pressure <= 31398:
        return "two_tp2"

    return "four_replicas"


def static_best(phases):
    return max(
        TOPS,
        key=lambda t: sum(
            matrix[w, r][t] * d
            for w, r, d in phases
        )
    )


def simulate(policy, phases, initial,
             observation=30, cost_factor=1.0):

    static = static_best(phases)
    current = static if policy == "static_best" else initial

    successes = 0
    switches = 0
    switch_time = 0
    details = []

    for i, (workload, rps, duration) in enumerate(phases, 1):

        rates = matrix[workload, rps]
        source = current
        target = current
        remaining = max(0, duration - observation)

        if policy == "greedy":
            target = max(TOPS, key=lambda t: rates[t])

        elif policy == "token_aware":
            target = token_target(workload, rps)

        elif policy == "ours_v2":
            best = max(TOPS, key=lambda t: rates[t])
            gain = rates[best] - rates[current]

            if gain > 0:
                cost = costs[current, best] * cost_factor

                break_even = (
                    rates[best] * cost / gain
                )

                required = break_even * SAFETY

                if remaining >= required:
                    target = best

        cost = 0

        if target != current:
            cost = costs[current, target] * cost_factor

            if cost > remaining:
                raise ValueError(
                    "Switch crosses phase boundary; "
                    "this simulator does not model that yet."
                )

            completed = (
                rates[current] * observation
                + rates[target] * (remaining - cost)
            )

            switches += 1
            switch_time += cost
            current = target

        else:
            completed = rates[current] * duration

        successes += completed

        details.append({
            "phase": i,
            "workload": workload,
            "rps": rps,
            "duration_sec": duration,
            "source": source,
            "target": target,
            "decision": "SWITCH" if source != target else "STAY",
            "switch_sec": round(cost, 3),
            "predicted_successful": round(completed, 2),
        })

    duration = sum(d for _, _, d in phases)
    offered = sum(r * d for _, r, d in phases)

    return {
        "policy": policy,
        "duration_sec": duration,
        "predicted_successful": round(successes, 2),
        "predicted_goodput_rps": round(successes / duration, 3),
        "predicted_success_rate_pct": round(
            100 * successes / offered, 3
        ),
        "switches": switches,
        "switch_time_sec": round(switch_time, 3),
    }, details


# A: Two TP2 is preferred
A = ("short_short", 60.0)

# B: Four Replicas is preferred
B = ("long_short", 20.0)

scenarios = {
    "original_focused": (
        "tp4",
        [(*B, 600), (*B, 1200)]
    ),
    "transient": (
        "two_tp2",
        [(*A, 600), (*B, 600), (*A, 600)]
    ),
}

# Test multiple durations of sustained workload change
for duration in [600, 1200, 1800, 2400, 3600, 4800]:
    scenarios[f"mixed_{duration}"] = (
        "two_tp2",
        [
            (*A, 600),
            (*B, 600),
            (*A, 600),
            (*B, duration),
        ]
    )

results = []
phase_results = []

for name, (initial, phases) in scenarios.items():

    for observation in [0, 30, 70]:

        for factor in [1.0, 1.25]:

            for policy in POLICIES:

                summary, details = simulate(
                    policy,
                    phases,
                    initial,
                    observation,
                    factor,
                )

                metadata = {
                    "scenario": name,
                    "observation_sec": observation,
                    "cost_factor": factor,
                }

                results.append({**metadata, **summary})

                for detail in details:
                    phase_results.append({
                        **metadata,
                        "policy": policy,
                        **detail
                    })


def save(filename, rows):
    with open(ROOT / filename, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


save("simulation_summary.csv", results)
save("simulation_phases.csv", phase_results)

# Display the main results
print(
    f"{'Scenario':20} {'Policy':15} "
    f"{'Successful':>12} {'Goodput':>10} {'Switches':>8}"
)

print("-" * 72)

for r in results:
    if r["observation_sec"] == 70 and r["cost_factor"] == 1.0:
        print(
            f"{r['scenario']:20} "
            f"{r['policy']:15} "
            f"{r['predicted_successful']:12.2f} "
            f"{r['predicted_goodput_rps']:10.3f} "
            f"{r['switches']:8}"
        )

print(f"\nTotal simulations: {len(results)}")
print("Saved simulation_summary.csv")
print("Saved simulation_phases.csv")
