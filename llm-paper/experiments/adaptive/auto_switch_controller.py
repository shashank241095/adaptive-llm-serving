#!/usr/bin/env python3

import argparse
import csv
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd


PROJECT = Path("/workspace/llm-paper")

STATUS_URL = (
    "http://127.0.0.1:8000/adaptive/status"
)

POLICY_FILE = (
    PROJECT
    / "analysis/adaptive_policy/"
      "switch_aware_policy.csv"
)


RUNTIME_SWITCH_FILE = (
    PROJECT
    / "analysis/adaptive_policy/"
      "adaptive_switches.csv"
)

DECISION_FILE = (
    PROJECT
    / "analysis/adaptive_policy/"
      "controller_decisions.csv"
)

SWITCH_SCRIPT = (
    PROJECT
    / "experiments/adaptive/"
      "runtime_switch.py"
)


def infer_topology(workers):
    workers = set(workers)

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


def effective_switch_cost(
    from_topology,
    to_topology,
    profiled_cost,
):
    """
    Conservative online cost estimate.

    Start from characterization cost.
    As real switches are observed, never assume a
    transition is cheaper than the slowest successful
    runtime observation seen so far.
    """

    if not RUNTIME_SWITCH_FILE.exists():
        return profiled_cost

    try:
        history = pd.read_csv(
            RUNTIME_SWITCH_FILE
        )

        rows = history[
            (
                history["from_topology"]
                == from_topology
            )
            &
            (
                history["to_topology"]
                == to_topology
            )
        ].copy()

        if "success" in rows.columns:
            rows = rows[
                rows["success"]
                .astype(str)
                .str.lower()
                .isin(["true", "1"])
            ]

        if rows.empty:
            return profiled_cost

        runtime_cost = float(
            rows[
                "total_switch_sec"
            ].max()
        )

        return max(
            profiled_cost,
            runtime_cost,
        )

    except Exception:
        return profiled_cost


def get_status():
    response = httpx.get(
        STATUS_URL,
        timeout=5,
    )

    response.raise_for_status()

    return response.json()


def policy_row(
    df,
    workload,
    rps,
    current_topology,
):
    rows = df[
        (df["workload"] == workload)
        & (
            df["current_topology"]
            == current_topology
        )
    ].copy()

    if rows.empty:
        raise RuntimeError(
            "No policy rows for "
            f"{workload}/{current_topology}"
        )

    rows["distance"] = (
        rows["arrival_rate_rps"]
        - rps
    ).abs()

    return rows.sort_values(
        "distance"
    ).iloc[0]


def save_decision(result):
    DECISION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = DECISION_FILE.exists()

    with DECISION_FILE.open(
        "a",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result.keys(),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(result)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected-duration-sec",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--safety-factor",
        type=float,
        default=1.25,
    )

    parser.add_argument(
        "--confirmations",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--poll-sec",
        type=float,
        default=5,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    df = pd.read_csv(POLICY_FILE)

    confirmed = 0
    previous_signature = None
    stable_status = None
    current_topology = None

    print()
    print("=" * 72)
    print("AUTO ADAPTIVE CONTROLLER")
    print("=" * 72)

    while confirmed < args.confirmations:

        status = get_status()

        topology = infer_topology(
            status.get(
                "healthy_workers",
                [],
            )
        )

        valid = (
            status.get("ready") is True
            and status.get("idle_sec", 999) < 2
            and status.get(
                "median_prompt_tokens"
            ) is not None
            and topology is not None
            and status.get("workload") is not None
        )

        if not valid:
            confirmed = 0
            previous_signature = None

            print(
                "Waiting for stable observation..."
            )

            time.sleep(args.poll_sec)
            continue

        signature = (
            topology,
            status["workload"],
            round(
                float(status["rps"]) / 2
            ) * 2,
        )

        if signature == previous_signature:
            confirmed += 1
        else:
            confirmed = 1
            previous_signature = signature

        stable_status = status
        current_topology = topology

        print(
            f"confirmation "
            f"{confirmed}/{args.confirmations}: "
            f"{topology}, "
            f"{status['workload']}, "
            f"{status['rps']} RPS"
        )

        if confirmed < args.confirmations:
            time.sleep(args.poll_sec)

    workload = stable_status["workload"]
    rps = float(stable_status["rps"])

    row = policy_row(
        df,
        workload,
        rps,
        current_topology,
    )

    target = row["target_topology"]
    reason = row["decision_reason"]

    matched_rps = float(
        row["arrival_rate_rps"]
    )

    profiled_switch_cost = float(
        row["switch_cost_sec"]
    )

    switch_cost = effective_switch_cost(
        current_topology,
        target,
        profiled_switch_cost,
    )

    goodput_gain = float(
        row["goodput_gain_rps"]
    )

    profiled_break_even = float(
        row[
            "throughput_break_even_sec"
        ]
    )

    # Break-even is proportional to reconfiguration
    # cost under the same current/target goodput.
    if (
        reason == "goodput_gain"
        and math.isfinite(
            profiled_break_even
        )
        and profiled_switch_cost > 0
    ):
        break_even = (
            profiled_break_even
            * switch_cost
            / profiled_switch_cost
        )
    else:
        break_even = (
            profiled_break_even
        )

    should_switch = False
    decision_reason = reason
    required_duration = math.inf

    if target == current_topology:
        decision_reason = "already_best"

    elif reason == "goodput_gain":

        required_duration = max(
            break_even
            * args.safety_factor,

            switch_cost
            * args.safety_factor,
        )

        should_switch = (
            args.expected_duration_sec
            >= required_duration
        )

        if not should_switch:
            decision_reason = (
                "phase_too_short"
            )

    elif reason == "latency_gain_only":
        # Conservative for first real run.
        decision_reason = (
            "latency_only_auto_switch_disabled"
        )

    else:
        decision_reason = (
            "negligible_gain"
        )

    print()
    print("-" * 72)

    print(
        "Observed workload:      ",
        workload,
    )

    print(
        "Observed RPS:           ",
        round(rps, 2),
    )

    print(
        "Current topology:       ",
        current_topology,
    )

    print(
        "Matched policy RPS:     ",
        matched_rps,
    )

    print(
        "Target topology:        ",
        target,
    )

    print(
        "Policy reason:          ",
        reason,
    )

    print(
        "Switch cost:            ",
        switch_cost,
    )

    print(
        "Goodput gain:           ",
        goodput_gain,
    )

    print(
        "Break-even:             ",
        break_even,
    )

    if math.isfinite(required_duration):
        print(
            "Required duration:      ",
            round(required_duration, 2),
        )

    print(
        "Expected duration:      ",
        args.expected_duration_sec,
    )

    print("-" * 72)

    if should_switch:
        print(
            "DECISION: SWITCH ->",
            target,
        )
    else:
        print("DECISION: STAY")

    print(
        "REASON:",
        decision_reason,
    )

    decision_record = {
        "timestamp":
            datetime.now().isoformat(),

        "workload":
            workload,

        "observed_rps":
            round(rps, 3),

        "matched_rps":
            matched_rps,

        "current_topology":
            current_topology,

        "target_topology":
            target,

        "switch_cost_sec":
            switch_cost,

        "goodput_gain_rps":
            goodput_gain,

        "break_even_sec":
            break_even,

        "required_duration_sec":
            (
                round(required_duration, 3)
                if math.isfinite(
                    required_duration
                )
                else "inf"
            ),

        "expected_duration_sec":
            args.expected_duration_sec,

        "decision":
            (
                "SWITCH"
                if should_switch
                else "STAY"
            ),

        "reason":
            decision_reason,

        "executed":
            bool(
                should_switch
                and args.execute
            ),
    }

    save_decision(
        decision_record
    )

    if should_switch and args.execute:

        print()
        print(
            "EXECUTING REAL SWITCH..."
        )

        command = [
            sys.executable,
            str(SWITCH_SCRIPT),
            "--from-topology",
            current_topology,
            "--to-topology",
            target,
        ]

        result = subprocess.run(
            command
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Runtime switch failed."
            )

        print()
        print(
            "AUTO SWITCH SUCCESSFUL"
        )

    elif should_switch:
        print()
        print(
            "Dry-run only. "
            "Use --execute for real switch."
        )


if __name__ == "__main__":
    main()
