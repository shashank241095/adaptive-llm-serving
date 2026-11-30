import csv
import json
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path("/workspace/llm-paper")
OUT = ROOT / "results/wrap_283bcdd0c5ba/corrected"
OUT.mkdir(parents=True, exist_ok=True)

FOUR = "four_replicas"
TWO = "two_tp2"

dirs = [
    ROOT / "results/capacity_283bcdd0c5ba",
    ROOT / "results/long_long_283bcdd0c5ba"
]

rates = {}
costs = {}
issues = []

print("\n===== CAPACITY ANALYSIS =====", flush=True)

for directory in dirs:
    path = directory / "summary.csv"

    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):

                valid = (
                    row["valid"].lower() == "true"
                    and int(row["failures"]) == 0
                    and int(row["invalid_tokens"]) == 0
                    and int(row["requests"]) ==
                        int(row["arrival_rps"]) *
                        int(row["duration_sec"])
                    and int(row["successful"]) +
                        int(row["rejected_429"]) ==
                        int(row["requests"])
                )

                if not valid:
                    issues.append(f"Invalid measurement: {row}")
                    continue

                workload = row["workload"]
                topology = row["topology"]

                rates.setdefault(workload, {})[topology] = (
                    float(row["steady_rps"])
                )

    path = directory / "measured_switch.json"

    if path.exists():
        x = json.loads(path.read_text())
        src, dst = x["from"], x["to"]

        if directory.name == "long_long_283bcdd0c5ba":
            with open(directory / "switches.csv") as f:
                transitions = list(csv.DictReader(f))

            assert len(transitions) == 1
            transition = transitions[0]

            assert transition["success"].lower() == "true"
            assert transition["from_topology"] == "four_replicas"
            assert transition["to_topology"] == "two_tp2"

            src = transition["from_topology"]
            dst = transition["to_topology"]

            print("Corrected switch metadata:", src, "->", dst)

        costs[(src, dst)] = x["elapsed_sec"]

print(json.dumps(rates, indent=2))

print("\n===== TOPOLOGY WINNERS =====")

winners = {}

for workload, values in rates.items():

    if len(values) != 2:
        issues.append(f"Incomplete workload: {workload}")
        continue

    winner = max(values, key=values.get)
    loser = min(values, key=values.get)

    gain = (
        values[winner] / values[loser] - 1
    ) * 100 if values[loser] else 0

    winners[workload] = winner

    print(
        workload,
        "winner:", winner,
        "gain:", round(gain, 2), "%"
    )

crossover = len(set(winners.values())) > 1

print("Performance crossover:", crossover)

print("\n===== MEASURED SWITCH COSTS =====")

for direction, cost in costs.items():
    print(direction, round(cost, 2), "seconds")

print("\n===== BREAK-EVEN ANALYSIS =====")

for workload, values in rates.items():

    if len(values) != 2:
        continue

    target = max(values, key=values.get)
    current = min(values, key=values.get)

    gain = values[target] - values[current]
    cost = costs.get((current, target))

    if gain > 0 and cost is not None:

        threshold = (
            values[target] * cost / gain * 1.25
        )

        print(
            workload,
            current, "->", target,
            "required duration:",
            round(threshold / 60, 2), "minutes"
        )

print("\n===== V2 CONTROLLER SMOKE TEST =====")

smoke_ok = False

try:
    from experiments.final_comparison import (
        run_policy_trial_v2 as v2
    )

    with tempfile.TemporaryDirectory() as temp:

        project = Path(temp)
        folder = project / "analysis/adaptive_policy_v2"
        folder.mkdir(parents=True)

        (folder / "switch_aware_policy.csv").write_text(
            "current_topology,target_topology,switch_cost_sec\n"
            "four_replicas,two_tp2,100\n"
            "two_tp2,four_replicas,100\n"
        )

        synthetic = {
            FOUR: 5.0,
            TWO: 10.0
        }

        with patch.object(v2, "PROJECT", project), \
             patch.object(
                 v2, "v2_rates",
                 return_value=(synthetic, 16)
             ), \
             patch.object(
                 v2, "effective_cost",
                 side_effect=lambda a,b,c: c
             ):

            cases = [
                (FOUR, 100, FOUR, False),
                (FOUR, 300, TWO, True),
                (TWO, 300, TWO, False)
            ]

            for current, duration, expected, switch in cases:

                result = v2.ours_decision(
                    "short_long",
                    16,
                    current,
                    duration,
                    1.25
                )

                assert (result[0] if result[1] else current) == expected, result
                assert result[1] == switch, result

                print(
                    "PASS:",
                    current, duration,
                    "->", expected
                )

    smoke_ok = True

except Exception:
    traceback.print_exc()
    issues.append("V2 decision smoke test failed")

print("\n===== OFFLINE POLICY SIMULATION =====")

def simulate(policy, phases, factor):

    if policy == "static_best":

        return max(
            sum(rates[w][t] * d for w, d in phases)
            for t in [FOUR, TWO]
        )

    current = FOUR
    completed = 0.0

    for workload, duration in phases:

        values = rates[workload]
        target = max(values, key=values.get)

        observation = min(70, duration)
        remaining = duration - observation

        completed += values[current] * observation

        if target != current:

            cost = costs[(current, target)] * factor
            gain = values[target] - values[current]

            required = (
                values[target] * cost / gain * 1.25
                if gain > 0 else float("inf")
            )

            switch = (
                policy == "greedy"
                or (
                    policy == "ours_v2"
                    and remaining >= required
                )
            )

            if switch:

                # This simplified simulator does not model
                # switches spanning multiple workload phases.
                if cost > remaining:
                    return None

                remaining -= cost
                current = target

        completed += values[current] * remaining

    return completed

simulations = []

complete = (
    all(
        set(rates.get(w, {})) == {FOUR, TWO}
        for w in ["short_short", "short_long", "long_long"]
    )
    and (FOUR, TWO) in costs
    and (TWO, FOUR) in costs
)

if complete:

    for factor in [1.0, 1.25, 1.5]:

        for duration in [1200, 1800, 3600, 7200]:

            phases = [
                ("short_short", 1800),
                ("long_long", duration),
                ("short_short", 1800)
            ]

            total = sum(d for w, d in phases)

            result = {
                "long_long_duration": duration,
                "cost_factor": factor
            }

            for policy in [
                "static_best", "greedy", "ours_v2"
            ]:

                n = simulate(policy, phases, factor)

                result[policy] = (
                    round(n / total, 4)
                    if n is not None else None
                )

            simulations.append(result)
            print(result)

else:
    issues.append("Capacity or switch measurements incomplete")

if simulations:

    with open(OUT / "simulation.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(simulations[0])
        )
        writer.writeheader()
        writer.writerows(simulations)

# Screening criterion, not a statistical significance test:
# >2% modeled improvement over Static-Best with 25% higher
# switch costs and a sustained phase no longer than one hour.

promising = [
    x for x in simulations
    if x["cost_factor"] == 1.25
    and x["long_long_duration"] <= 3600
    and x["ours_v2"] is not None
    and x["ours_v2"] > 1.02 * x["static_best"]
]

if issues or not smoke_ok or not complete:
    decision = "REVIEW_REQUIRED"

elif not crossover:
    decision = "NO_GO_NO_CROSSOVER"

elif not promising:
    decision = "NO_GO_SWITCH_COST_TOO_HIGH"

else:
    decision = "GO_FOCUSED_LIVE_PILOT"

report = {
    "rates": rates,
    "switch_costs": {
        f"{a}->{b}": c
        for (a,b),c in costs.items()
    },
    "winners": winners,
    "crossover": crossover,
    "smoke_test_passed": smoke_ok,
    "promising_scenarios": promising,
    "issues": issues,
    "decision": decision
}

(OUT / "decision.json").write_text(
    json.dumps(report, indent=2)
)

print("\n===== FINAL DECISION =====")
print(json.dumps(report, indent=2))
