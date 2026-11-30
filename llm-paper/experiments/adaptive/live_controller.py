import argparse
import httpx
import pandas as pd

from adaptive_controller import (
    find_policy_row,
    decide,
)

STATUS_URL = "http://127.0.0.1:8000/adaptive/status"

POLICY_FILE = (
    "analysis/adaptive_policy/"
    "switch_aware_policy.csv"
)


def infer_topology(healthy_workers):
    workers = set(healthy_workers)

    if workers == {
        "worker-0",
        "worker-1",
        "worker-2",
        "worker-3",
    }:
        return "four_replicas"

    if workers == {
        "worker-1",
        "worker-2",
    }:
        return "two_tp2"

    if workers == {
        "worker-1",
    }:
        return "tp4"

    return None


def main():
    parser = argparse.ArgumentParser()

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

    response = httpx.get(
        STATUS_URL,
        timeout=5.0,
    )

    response.raise_for_status()

    status = response.json()

    print()
    print("=" * 72)
    print("LIVE ADAPTIVE CONTROLLER")
    print("=" * 72)

    if not status["ready"]:
        print("DECISION: WAIT")
        print("REASON: observer_not_ready")
        return

    if status.get("idle_sec", 999) > 5:
        print("DECISION: WAIT")
        print(
            "REASON: traffic_not_recent "
            f"(idle={status['idle_sec']}s)"
        )
        return

    if status["exact_prompt_fraction"] < 0.8:
        print("DECISION: WAIT")
        print(
            "REASON: insufficient_exact_prompt_metrics "
            f"({status['exact_prompt_fraction']})"
        )
        return

    current_topology = infer_topology(
        status["healthy_workers"]
    )

    if current_topology is None:
        print("DECISION: WAIT")
        print(
            "REASON: topology_not_stable "
            f"{status['healthy_workers']}"
        )
        return

    workload = status["workload"]
    rps = float(status["rps"])

    df = pd.read_csv(POLICY_FILE)

    row = find_policy_row(
        df=df,
        workload=workload,
        rps=rps,
        current_topology=current_topology,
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

    print(
        f"Observed workload:       {workload}"
    )

    print(
        f"Observed RPS:            {rps}"
    )

    print(
        f"Median prompt tokens:    "
        f"{status['median_prompt_tokens']}"
    )

    print(
        f"Median max tokens:       "
        f"{status['median_max_tokens']}"
    )

    print(
        f"Current topology:        "
        f"{current_topology}"
    )

    print(
        f"Matched characterized:   "
        f"{row['arrival_rate_rps']} RPS"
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
        f"Break-even:              "
        f"{row['throughput_break_even_sec']} sec"
    )

    print(
        f"Expected phase duration: "
        f"{args.expected_duration_sec} sec"
    )

    print()

    if should_switch:
        print(
            "DECISION: SWITCH -> "
            f"{row['target_topology']}"
        )
    else:
        print("DECISION: STAY")

    print(f"REASON:   {reason}")
    print("=" * 72)


if __name__ == "__main__":
    main()
