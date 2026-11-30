#!/usr/bin/env python3

import argparse
import asyncio
import csv
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx


PROJECT = Path("/workspace/llm-paper")

# This file is also launched directly as a child process.
# In that case Python puts experiments/adaptive on sys.path,
# not the repository root. Add the project root explicitly
# so imports such as experiments.characterization.* work.
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
THIS_SCRIPT = PROJECT / "experiments/adaptive/run_validation_suite.py"

CONTROLLER = (
    PROJECT /
    "experiments/adaptive/auto_switch_controller.py"
)

SWITCHER = (
    PROJECT /
    "experiments/adaptive/runtime_switch.py"
)

STATUS_URL = "http://127.0.0.1:8000/adaptive/status"
GENERATE_URL = "http://127.0.0.1:8000/generate"


TOPOLOGIES = {
    "four_replicas": {8101, 8102, 8103, 8104},
    "two_tp2": {8102, 8103},
    "tp4": {8102},
}


# ---------------------------------------------------------
# These are controller-validation scenarios.
#
# Actual traffic duration only needs to be long enough for
# the topology switch + post-switch traffic.
#
# expected_duration_sec is the workload phase duration
# known by the controller and is what drives break-even.
# ---------------------------------------------------------

SCENARIOS = [

    # -------------------------------------------------
    # A: TP4 -> four_replicas would be beneficial,
    # but expected phase is too short after using the
    # observed runtime switch cost.
    # Controller MUST STAY.
    # -------------------------------------------------
    {
        "name": "tp4_long_short_20_stay_600",
        "start_topology": "tp4",
        "workload": "long_short",
        "rps": 20.0,
        "traffic_duration_sec": 240,
        "expected_duration_sec": 600,
        "expected_target": "tp4",
        "pre_controller_sec": 90,
    },

    # -------------------------------------------------
    # B: Same workload, longer phase.
    # Controller MUST SWITCH.
    # -------------------------------------------------
    {
        "name": "tp4_long_short_20_switch_1200",
        "start_topology": "tp4",
        "workload": "long_short",
        "rps": 20.0,
        "traffic_duration_sec": 700,
        "expected_duration_sec": 1200,
        "expected_target": "four_replicas",
        "pre_controller_sec": 90,
    },

    # -------------------------------------------------
    # C: four_replicas -> two_tp2 is beneficial,
    # but 1200 sec is below conservative break-even.
    # Controller MUST STAY.
    # -------------------------------------------------
    {
        "name": "four_short_short_60_stay_1200",
        "start_topology": "four_replicas",
        "workload": "short_short",
        "rps": 60.0,
        "traffic_duration_sec": 240,
        "expected_duration_sec": 1200,
        "expected_target": "four_replicas",
        "pre_controller_sec": 90,
    },

    # -------------------------------------------------
    # D: Same workload, sufficiently long phase.
    # Controller MUST SWITCH.
    # -------------------------------------------------
    {
        "name": "four_short_short_60_switch_2400",
        "start_topology": "four_replicas",
        "workload": "short_short",
        "rps": 60.0,
        "traffic_duration_sec": 750,
        "expected_duration_sec": 2400,
        "expected_target": "two_tp2",
        "pre_controller_sec": 90,
    },
]


def port_healthy(port):
    try:
        r = httpx.get(
            f"http://127.0.0.1:{port}/health",
            timeout=2.0,
        )

        return r.status_code == 200

    except Exception:
        return False


def detect_topology():

    healthy = {
        p
        for p in [8101, 8102, 8103, 8104]
        if port_healthy(p)
    }

    for topology, ports in TOPOLOGIES.items():

        if healthy == ports:
            return topology

    return None


def wait_for_topology(
    expected=None,
    timeout=700,
):

    start = time.time()

    while time.time() - start < timeout:

        topology = detect_topology()

        if expected is None:

            if topology is not None:
                return topology

        elif topology == expected:
            return topology

        time.sleep(2)

    return None


def run_logged(command, log_path):

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with log_path.open("w") as log:

        process = subprocess.Popen(
            command,
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:

            print(
                line,
                end="",
                flush=True,
            )

            log.write(line)
            log.flush()

        return process.wait()


def ensure_topology(
    desired,
    log_path,
):

    current = wait_for_topology()

    print(
        "Current topology:",
        current,
    )

    if current is None:
        raise RuntimeError(
            "Cannot determine current topology."
        )

    if current == desired:

        print(
            "Already on required topology:",
            desired,
        )

        return

    print(
        f"SETUP SWITCH: "
        f"{current} -> {desired}"
    )

    rc = run_logged(
        [
            sys.executable,
            str(SWITCHER),
            "--from-topology",
            current,
            "--to-topology",
            desired,
        ],
        log_path,
    )

    if rc != 0:

        raise RuntimeError(
            "Setup topology switch failed."
        )

    result = wait_for_topology(
        desired
    )

    if result != desired:

        raise RuntimeError(
            f"Expected {desired}, "
            f"detected {result}"
        )


def observer_request_count():

    try:

        r = httpx.get(
            STATUS_URL,
            timeout=5,
        )

        r.raise_for_status()

        return int(
            r.json().get(
                "requests",
                0,
            )
        )

    except Exception:
        return -1


def wait_for_clean_observer():

    print()
    print(
        "Waiting for previous "
        "60-second observer window to clear..."
    )

    start = time.time()

    while time.time() - start < 80:

        count = observer_request_count()

        if count == 0:

            print(
                "Observer window clean."
            )

            return

        print(
            f"Observer still contains "
            f"{count} requests..."
        )

        time.sleep(5)

    raise RuntimeError(
        "Observer window did not clear."
    )


def make_prompt(workload):

    from transformers import AutoTokenizer

    from experiments.characterization.run_characterization import (
        make_exact_prompt,
        chat_token_count,
    )

    target_prompt_tokens = (
        2048
        if workload.startswith("long_")
        else 128
    )

    max_tokens = (
        500
        if workload.endswith("_long")
        else 100
    )

    print(
        f"Building exact "
        f"{target_prompt_tokens}-token prompt..."
    )

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-8B"
    )

    prompt = make_exact_prompt(
        tokenizer,
        target_prompt_tokens,
        seed=20261123,
    )

    actual = chat_token_count(
        tokenizer,
        prompt,
    )

    if actual != target_prompt_tokens:
        raise RuntimeError(
            f"Prompt mismatch: "
            f"target={target_prompt_tokens}, "
            f"actual={actual}"
        )

    print(
        f"Exact prompt ready: "
        f"{actual} tokens"
    )

    return prompt, max_tokens


async def load_main(args):

    prompt, max_tokens = make_prompt(
        args.workload
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = int(
        args.rps *
        args.duration_sec
    )

    start_perf = time.perf_counter()
    start_epoch = time.time()

    pending = set()

    stats = {
        "200": 0,
        "429": 0,
        "other": 0,
        "exception": 0,
    }

    successful_latencies = []

    limits = httpx.Limits(
        max_connections=512,
        max_keepalive_connections=256,
    )

    timeout = httpx.Timeout(120.0)

    print()
    print("=" * 72)

    print(
        f"WORKLOAD: {args.workload}"
    )

    print(
        f"RPS: {args.rps}"
    )

    print(
        f"Duration: "
        f"{args.duration_sec}s"
    )

    print(
        f"Total offered requests: "
        f"{total}"
    )

    print("=" * 72)

    with output.open(
        "w",
        newline="",
        buffering=1,
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "request_id",
                "scheduled_sec",
                "send_sec",
                "finish_sec",
                "send_epoch",
                "finish_epoch",
                "latency_ms",
                "status_code",
                "success",
                "error",
            ],
        )

        writer.writeheader()

        async with httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
        ) as client:

            async def send_one(
                request_id,
                scheduled_sec,
            ):

                send_perf = (
                    time.perf_counter()
                )

                send_epoch = time.time()

                status_code = None
                error = ""

                try:

                    response = await client.post(
                        GENERATE_URL,
                        json={
                            "prompt": prompt,
                            "max_tokens":
                                max_tokens,
                            "benchmark": True,
                        },
                    )

                    status_code = (
                        response.status_code
                    )

                except Exception as exc:

                    error = (
                        type(exc).__name__
                    )

                finish_perf = (
                    time.perf_counter()
                )

                finish_epoch = time.time()

                latency_ms = (
                    finish_perf
                    - send_perf
                ) * 1000

                if status_code == 200:

                    stats["200"] += 1

                    successful_latencies.append(
                        latency_ms
                    )

                elif status_code == 429:

                    stats["429"] += 1

                elif status_code is None:

                    stats[
                        "exception"
                    ] += 1

                else:

                    stats[
                        "other"
                    ] += 1

                writer.writerow({
                    "request_id":
                        request_id,

                    "scheduled_sec":
                        round(
                            scheduled_sec,
                            4,
                        ),

                    "send_sec":
                        round(
                            send_perf
                            - start_perf,
                            4,
                        ),

                    "finish_sec":
                        round(
                            finish_perf
                            - start_perf,
                            4,
                        ),

                    "send_epoch":
                        round(
                            send_epoch,
                            6,
                        ),

                    "finish_epoch":
                        round(
                            finish_epoch,
                            6,
                        ),

                    "latency_ms":
                        round(
                            latency_ms,
                            3,
                        ),

                    "status_code":
                        status_code,

                    "success":
                        status_code == 200,

                    "error":
                        error,
                })

            for request_id in range(
                total
            ):

                scheduled = (
                    request_id /
                    args.rps
                )

                delay = (
                    start_perf
                    + scheduled
                    - time.perf_counter()
                )

                if delay > 0:

                    await asyncio.sleep(
                        delay
                    )

                task = (
                    asyncio.create_task(
                        send_one(
                            request_id,
                            scheduled,
                        )
                    )
                )

                pending.add(task)

                task.add_done_callback(
                    pending.discard
                )

            if pending:

                await asyncio.gather(
                    *list(pending),
                    return_exceptions=True,
                )

    elapsed = (
        time.perf_counter()
        - start_perf
    )

    summary = {
        "workload":
            args.workload,

        "target_rps":
            args.rps,

        "duration_sec":
            args.duration_sec,

        "start_epoch":
            start_epoch,

        "total_requests":
            total,

        "success_200":
            stats["200"],

        "rejected_429":
            stats["429"],

        "other_status":
            stats["other"],

        "exceptions":
            stats["exception"],

        "elapsed_sec":
            round(
                elapsed,
                3,
            ),
    }

    if successful_latencies:

        ordered = sorted(
            successful_latencies
        )

        p95_index = int(
            0.95 *
            (len(ordered) - 1)
        )

        summary[
            "p50_latency_ms"
        ] = round(
            statistics.median(
                successful_latencies
            ),
            3,
        )

        summary[
            "p95_latency_ms"
        ] = round(
            ordered[p95_index],
            3,
        )

    summary_path = (
        output.with_suffix(
            ".summary.json"
        )
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print(
        "WORKLOAD COMPLETE"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


def save_suite_row(
    csv_path,
    row,
):

    exists = csv_path.exists()

    with csv_path.open(
        "a",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=row.keys(),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def run_scenario(
    scenario,
    run_dir,
    summary_csv,
):

    name = scenario["name"]

    scenario_dir = (
        run_dir / name
    )

    scenario_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("#" * 72)
    print(
        f"SCENARIO: {name}"
    )
    print("#" * 72)

    ensure_topology(
        scenario[
            "start_topology"
        ],
        scenario_dir
        / "setup_switch.log",
    )

    wait_for_clean_observer()

    request_csv = (
        scenario_dir
        / "requests.csv"
    )

    traffic_log = (
        scenario_dir
        / "traffic.log"
    )

    print()
    print("Starting traffic...")

    traffic_log_handle = (
        traffic_log.open("w")
    )

    traffic_process = (
        subprocess.Popen(
            [
                sys.executable,
                str(THIS_SCRIPT),

                "--load-only",

                "--workload",
                scenario[
                    "workload"
                ],

                "--rps",
                str(
                    scenario["rps"]
                ),

                "--duration-sec",
                str(
                    scenario[
                        "traffic_duration_sec"
                    ]
                ),

                "--output",
                str(request_csv),
            ],
            cwd=PROJECT,
            stdout=traffic_log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    )

    # -------------------------------------------------
    # Wait until the workload is genuinely visible.
    # Prompt construction/tokenizer loading happens
    # inside the child before requests begin.
    # -------------------------------------------------

    print()
    print(
        "Waiting for live workload observation..."
    )

    observation_start = time.time()
    status = None

    while time.time() - observation_start < 180:

        if traffic_process.poll() is not None:

            traffic_log_handle.close()

            raise RuntimeError(
                "Traffic generator exited early "
                f"with rc={traffic_process.returncode}. "
                f"See {traffic_log}"
            )

        try:

            status = httpx.get(
                STATUS_URL,
                timeout=5,
            ).json()

            if (
                status.get("ready") is True
                and status.get("workload")
                    == scenario["workload"]
                and status.get("rps", 0)
                    >= scenario["rps"] * 0.80
            ):
                break

        except Exception:
            pass

        time.sleep(2)

    else:

        raise RuntimeError(
            "Live observer never became ready."
        )

    print()
    print("Observer ready:")
    print(
        json.dumps(
            status,
            indent=2,
        )
    )

    # -------------------------------------------------
    # Collect a real steady-state baseline BEFORE the
    # controller is allowed to make a decision.
    # -------------------------------------------------

    baseline_sec = scenario.get(
        "pre_controller_sec",
        90,
    )

    print()
    print(
        f"Collecting {baseline_sec}s "
        f"steady-state baseline..."
    )

    time.sleep(
        baseline_sec
    )

    if traffic_process.poll() is not None:

        traffic_log_handle.close()

        raise RuntimeError(
            "Traffic ended before controller launch."
        )

    print()
    print(
        "Launching controller..."
    )

    controller_log = (
        scenario_dir
        / "controller.log"
    )

    controller_rc = run_logged(
        [
            sys.executable,
            str(CONTROLLER),

            "--expected-duration-sec",
            str(
                scenario[
                    "expected_duration_sec"
                ]
            ),

            "--confirmations",
            "3",

            "--poll-sec",
            "5",

            "--execute",
        ],
        controller_log,
    )

    print()
    print(
        "Controller finished:",
        controller_rc,
    )

    print(
        "Traffic remains active "
        "for post-switch measurement."
    )

    while (
        traffic_process.poll()
        is None
    ):

        topology = (
            detect_topology()
        )

        print(
            "traffic active | "
            "topology =",
            topology,
            flush=True,
        )

        time.sleep(30)

    traffic_log_handle.close()

    traffic_rc = (
        traffic_process.returncode
    )

    final_topology = (
        wait_for_topology()
    )

    row = {
        "scenario":
            name,

        "start_topology":
            scenario[
                "start_topology"
            ],

        "workload":
            scenario[
                "workload"
            ],

        "rps":
            scenario["rps"],

        "traffic_duration_sec":
            scenario[
                "traffic_duration_sec"
            ],

        "expected_duration_sec":
            scenario[
                "expected_duration_sec"
            ],

        "expected_target":
            scenario[
                "expected_target"
            ],

        "final_topology":
            final_topology,

        "controller_rc":
            controller_rc,

        "traffic_rc":
            traffic_rc,

        "success":
            (
                controller_rc == 0
                and traffic_rc == 0
                and final_topology
                == scenario[
                    "expected_target"
                ]
            ),
    }

    save_suite_row(
        summary_csv,
        row,
    )

    print()
    print(
        "SCENARIO RESULT:"
    )

    print(
        json.dumps(
            row,
            indent=2,
        )
    )

    if not row["success"]:

        raise RuntimeError(
            f"Scenario failed: "
            f"{name}"
        )


def suite_main():

    if not CONTROLLER.exists():

        raise RuntimeError(
            f"Missing {CONTROLLER}"
        )

    if not SWITCHER.exists():

        raise RuntimeError(
            f"Missing {SWITCHER}"
        )

    timestamp = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    run_dir = (
        PROJECT
        / "results/adaptive_validation"
        / timestamp
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_csv = (
        run_dir
        / "suite_summary.csv"
    )

    print()
    print("=" * 72)
    print(
        "ADAPTIVE VALIDATION SUITE"
    )
    print("=" * 72)

    print(
        "Initial topology:",
        wait_for_topology(),
    )

    print(
        "Results directory:",
        run_dir,
    )

    for scenario in SCENARIOS:

        run_scenario(
            scenario,
            run_dir,
            summary_csv,
        )

    print()
    print("=" * 72)
    print(
        "ALL SCENARIOS COMPLETE"
    )
    print("=" * 72)

    print(
        "Suite summary:",
        summary_csv,
    )

    print(
        "Controller decisions:",
        PROJECT
        / "analysis/adaptive_policy/"
          "controller_decisions.csv",
    )

    print(
        "Runtime switches:",
        PROJECT
        / "analysis/adaptive_policy/"
          "adaptive_switches.csv",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--load-only",
        action="store_true",
    )

    parser.add_argument(
        "--workload",
    )

    parser.add_argument(
        "--rps",
        type=float,
    )

    parser.add_argument(
        "--duration-sec",
        type=float,
    )

    parser.add_argument(
        "--output",
    )

    args = parser.parse_args()

    if args.load_only:

        asyncio.run(
            load_main(args)
        )

    else:

        suite_main()


if __name__ == "__main__":
    main()
