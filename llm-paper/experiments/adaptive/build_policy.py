import pandas as pd
from pathlib import Path

BASE = Path("analysis/adaptive_policy")

FILES = {
    "four_replicas": BASE / "four_replicas.csv",
    "two_tp2": BASE / "two_tp2.csv",
    "tp4": BASE / "tp4.csv",
}

frames = []

for topology, path in FILES.items():
    df = pd.read_csv(path)
    df["topology"] = topology
    frames.append(df)

all_df = pd.concat(frames, ignore_index=True)

keys = [
    "workload",
    "prompt_tokens_target",
    "max_output_tokens",
    "arrival_rate_rps",
]

rows = []

for key_values, group in all_df.groupby(keys):
    workload, prompt_tokens, output_tokens, rps = key_values

    # Highest admission rate.
    best_admission = group.loc[
        group["admission_rate_percent"].idxmax()
    ]

    # Highest successfully completed offered-window throughput.
    best_goodput = group.loc[
        group["successes_per_offer_window_rps"].idxmax()
    ]

    # Lowest p95 latency.
    best_latency = group.loc[
        group["p95_e2e_ms"].idxmin()
    ]

    # Recommended topology:
    #
    # 1. Prefer topologies within 1 percentage point of the best
    #    admission rate.
    # 2. Among those, maximize successful offered-window throughput.
    # 3. If effectively tied, prefer lower p95 latency.
    max_admission = group["admission_rate_percent"].max()

    candidates = group[
        group["admission_rate_percent"] >= max_admission - 1.0
    ].copy()

    max_goodput = candidates[
        "successes_per_offer_window_rps"
    ].max()

    candidates = candidates[
        candidates["successes_per_offer_window_rps"]
        >= max_goodput - 0.01
    ]

    recommended = candidates.sort_values(
        "p95_e2e_ms"
    ).iloc[0]

    rows.append({
        "workload": workload,
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
        "arrival_rate_rps": float(rps),

        "recommended_topology":
            recommended["topology"],

        "recommended_admission_percent":
            recommended["admission_rate_percent"],

        "recommended_goodput_rps":
            recommended["successes_per_offer_window_rps"],

        "recommended_p95_e2e_ms":
            recommended["p95_e2e_ms"],

        "best_admission_topology":
            best_admission["topology"],

        "best_goodput_topology":
            best_goodput["topology"],

        "best_latency_topology":
            best_latency["topology"],
    })

result = pd.DataFrame(rows)

workload_order = {
    "short_short": 0,
    "long_short": 1,
    "short_long": 2,
    "long_long": 3,
}

result["_order"] = result["workload"].map(workload_order)

result = result.sort_values(
    ["_order", "arrival_rate_rps"]
).drop(columns="_order")

output = BASE / "topology_policy.csv"
result.to_csv(output, index=False)

print()
print("=" * 90)
print("TOPOLOGY POLICY")
print("=" * 90)

print(
    result[
        [
            "workload",
            "arrival_rate_rps",
            "recommended_topology",
            "recommended_admission_percent",
            "recommended_goodput_rps",
            "recommended_p95_e2e_ms",
        ]
    ].to_string(index=False)
)

print()
print(f"Saved -> {output}")
