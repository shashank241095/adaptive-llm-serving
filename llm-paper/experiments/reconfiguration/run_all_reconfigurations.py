#!/usr/bin/env python3

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path("/workspace/llm-paper")
MEASURE_SCRIPT = PROJECT / "experiments/reconfiguration/measure_reconfiguration.py"

TRANSITIONS = [
    ("four_replicas", "two_tp2"),
    ("two_tp2", "four_replicas"),
    ("four_replicas", "tp4"),
    ("tp4", "four_replicas"),
    ("two_tp2", "tp4"),
    ("tp4", "two_tp2"),
]


def run_transition(
    args,
    from_topology,
    to_topology,
    run_number,
):
    print()
    print("=" * 72)
    print(
        f"RUN {run_number}: "
        f"{from_topology} -> {to_topology}"
    )
    print("=" * 72)

    command = [
        sys.executable,
        str(MEASURE_SCRIPT),

        "--from-topology",
        from_topology,

        "--to-topology",
        to_topology,

        "--stabilize-seconds",
        str(args.stabilize_seconds),

        "--health-timeout",
        str(args.health_timeout),

        "--gateway-timeout",
        str(args.gateway_timeout),

        "--gpu-clear-timeout",
        str(args.gpu_clear_timeout),
    ]

    result = subprocess.run(
        command,
        cwd=PROJECT,
    )

    if result.returncode != 0:
        print()
        print(
            f"FAILED: "
            f"{from_topology} -> {to_topology}"
        )
        return False

    print()
    print(
        f"Completed: "
        f"{from_topology} -> {to_topology}"
    )
    return True


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repetitions per directed transition. Start with 1.",
    )

    parser.add_argument(
        "--stabilize-seconds",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--cooldown-seconds",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--health-timeout",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--gateway-timeout",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--gpu-clear-timeout",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue to later transitions if one transition fails.",
    )

    args = parser.parse_args()

    if not MEASURE_SCRIPT.exists():
        raise RuntimeError(
            f"Measurement script not found: {MEASURE_SCRIPT}"
        )

    total = len(TRANSITIONS) * args.runs

    completed = 0
    failed = 0
    experiment_number = 0

    print()
    print("=" * 72)
    print("RECONFIGURATION EXPERIMENT")
    print("=" * 72)
    print(f"Transitions: {len(TRANSITIONS)}")
    print(f"Runs per transition: {args.runs}")
    print(f"Total experiments: {total}")

    for run_number in range(1, args.runs + 1):
        print()
        print("#" * 72)
        print(
            f"REPETITION {run_number} "
            f"OF {args.runs}"
        )
        print("#" * 72)

        for from_topology, to_topology in TRANSITIONS:
            experiment_number += 1

            print()
            print(
                f"Experiment "
                f"{experiment_number}/{total}"
            )

            success = run_transition(
                args,
                from_topology,
                to_topology,
                run_number,
            )

            if success:
                completed += 1
            else:
                failed += 1

                if not args.continue_on_failure:
                    print()
                    print("Stopping after failure.")
                    print(
                        "Use --continue-on-failure "
                        "only if you intentionally want that behavior."
                    )
                    sys.exit(1)

            if experiment_number < total:
                print()
                print(
                    f"Cooling down "
                    f"{args.cooldown_seconds}s..."
                )
                time.sleep(args.cooldown_seconds)

    print()
    print("=" * 72)
    print("EXPERIMENT COMPLETE")
    print("=" * 72)
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(
        "Results: "
        "/workspace/llm-paper/analysis/reconfiguration/"
        "reconfiguration_runs.csv"
    )


if __name__ == "__main__":
    main()
