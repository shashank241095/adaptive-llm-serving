import argparse
import math
import pandas as pd
from pathlib import Path

POLICY_FILE = Path(
    "analysis/adaptive_policy/switch_aware_policy.csv"
)

VALID_TOPOLOGIES = [
    "four_replicas",
    "two_tp2",
    "tp4",
]


def normalize_break_even(value):
    if pd.isna(value):
        return math.inf

    text = str(value).strip().lower()

    if text in {"inf", "infinity"}:
        return math.inf

    return float(value)


def find_policy_row(
    df,
    workload,
    rps,
    current_topology,
):
    subset = df[
        (df["workload"] == workload)
        & (df["current_topology"] == current_topology)
    ].copy()

    if subset.empty:
        raise RuntimeError(
            f"No policy rows for workload={workload}, "
            f"current_topology={current_topology}"
        )

    # Pick nearest characterized RPS point.
    subset["rps_distance"] = (
        subset["arrival_rate_rps"] - rps
    ).abs()

    return subset.sort_values(
        ["rps_distance", "arrival_rate_rps"]
    ).iloc[0]


def decide(
    row,
    expected_duration_sec,
    time_since_last_switch_sec,
    min_dwell_sec,
    safety_factor,
    latency_slo_ms,
):
    current = row["current_topology"]
    target = row["target_topology"]

    if current == target:
        return False, "already_best"

    if time_since_last_switch_sec < min_dwell_sec:
        remaining = (
            min_dwell_sec
            - time_since_last_switch_sec
        )

        return (
            False,
            f"minimum_dwell_not_met "
            f"({remaining:.0f}s remaining)"
        )

    reason = row["decision_reason"]

    switch_cost = float(
        row["switch_cost_sec"]
    )

    break_even = normalize_break_even(
        row["throughput_break_even_sec"]
    )

    current_p95 = float(
        row["current_p95_ms"]
    )

    target_p95 = float(
        row["target_p95_ms"]
    )

    # -----------------------------------------------------
    # Throughput/goodput-driven decision
    # -----------------------------------------------------
    if reason == "goodput_gain":

        required_duration = max(
            break_even * safety_factor,
            switch_cost * safety_factor,
        )

        if expected_duration_sec >= required_duration:
            return (
                True,
                f"goodput_gain_payback: "
                f"expected={expected_duration_sec:.0f}s "
                f">= required={required_duration:.0f}s"
            )

        return (
            False,
            f"workload_not_long_enough: "
            f"expected={expected_duration_sec:.0f}s "
            f"< required={required_duration:.0f}s"
        )

    # -----------------------------------------------------
    # Latency-only improvement:
    # switch only if an explicit latency SLO justifies it.
    # -----------------------------------------------------
    if reason == "latency_gain_only":

        if latency_slo_ms is None:
            return (
                False,
                "latency_gain_only_but_no_slo"
            )

        current_violates = (
            current_p95 > latency_slo_ms
        )

        target_meets = (
            target_p95 <= latency_slo_ms
        )

        if not current_violates:
            return (
                False,
                "current_topology_meets_latency_slo"
            )

        if not target_meets:
            return (
                False,
                "target_also_violates_latency_slo"
            )

        required_duration = (
            switch_cost * safety_factor
        )

        if expected_duration_sec >= required_duration:
            return (
                True,
                f"latency_slo_recovery: "
                f"current_p95={current_p95:.0f}ms, "
                f"target_p95={target_p95:.0f}ms"
            )

        return (
            False,
            "latency_better_but_phase_too_short"
        )

    # -----------------------------------------------------
    # Negligible improvement
    # -----------------------------------------------------
    return False, "gain_too_small"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--current-topology",
        choices=VALID_TOPOLOGIES,
        required=True,
    )

    parser.add_argument(
        "--workload",
        choices=[
            "short_short",
            "long_short",
            "short_long",
            "long_long",
        ],
        required=True,
    )

    parser.add_argument(
        "--rps",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--expected-duration-sec",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--time-since-last-switch-sec",
        type=float,
        default=999999,
    )

    parser.add_argument(
        "--min-dwell-sec",
        type=float,
        default=600,
    )

    parser.add_argument(
        "--safety-factor",
        type=float,
        default=1.25,
    )

    parser.add_argument(
        "--latency-slo-ms",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    df = pd.read_csv(POLICY_FILE)

    row = find_policy_row(
        df,
        args.workload,
        args.rps,
        args.current_topology,
    )

    should_switch, reason = decide(
        row=row,
        expected_duration_sec=
            args.expected_duration_sec,
        time_since_last_switch_sec=
            args.time_since_last_switch_sec,
        min_dwell_sec=
            args.min_dwell_sec,
        safety_factor=
            args.safety_factor,
        latency_slo_ms=
            args.latency_slo_ms,
    )

    print()
    print("=" * 72)
    print("ADAPTIVE CONTROLLER DECISION")
    print("=" * 72)

    print(
        f"Observed workload:       "
        f"{args.workload}"
    )

    print(
        f"Observed RPS:            "
        f"{args.rps}"
    )

    print(
        f"Matched characterized:   "
        f"{row['arrival_rate_rps']} RPS"
    )

    print(
        f"Current topology:        "
        f"{args.current_topology}"
    )

    print(
        f"Preferred topology:      "
        f"{row['target_topology']}"
    )

    print(
        f"Switch cost:             "
        f"{row['switch_cost_sec']} sec"
    )

    print(
        f"Goodput gain:            "
        f"{row['goodput_gain_rps']} req/s"
    )

    print(
        f"Latency improvement:     "
        f"{row['latency_improvement_percent']}%"
    )

    print(
        f"Break-even:              "
        f"{row['throughput_break_even_sec']} sec"
    )

    print(
        f"Expected phase duration: "
        f"{args.expected_duration_sec} sec"
    )

    print()

    print(
        "DECISION: "
        + (
            f"SWITCH -> {row['target_topology']}"
            if should_switch
            else "STAY"
        )
    )

    print(f"REASON:   {reason}")

    print("=" * 72)


if __name__ == "__main__":
    main()
