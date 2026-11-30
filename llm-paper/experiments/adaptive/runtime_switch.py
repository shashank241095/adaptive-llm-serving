#!/usr/bin/env python3

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

PROJECT = Path("/workspace/llm-paper")
sys.path.insert(0, str(PROJECT))

from experiments.reconfiguration.measure_reconfiguration import (
    stop_vllm,
    wait_for_gpu_clear,
    start_topology,
    wait_until_healthy,
    direct_inference,
    gateway_inference,
    close_logs,
    port_healthy,
)

STATUS_URL = "http://127.0.0.1:8000/adaptive/status"

OUTPUT_FILE = (
    PROJECT
    / "analysis/adaptive_policy/adaptive_switches.csv"
)

EXPECTED_PORTS = {
    "four_replicas": {8101, 8102, 8103, 8104},
    "two_tp2": {8102, 8103},
    "tp4": {8102},
}

EXPECTED_WORKERS = {
    "four_replicas": {
        "worker-0",
        "worker-1",
        "worker-2",
        "worker-3",
    },
    "two_tp2": {
        "worker-1",
        "worker-2",
    },
    "tp4": {
        "worker-1",
    },
}


def infer_direct_topology():
    healthy = {
        port
        for port in [8101, 8102, 8103, 8104]
        if port_healthy(port)
    }

    for topology, ports in EXPECTED_PORTS.items():
        if healthy == ports:
            return topology

    return None


def gateway_workers():
    try:
        response = httpx.get(
            STATUS_URL,
            timeout=5,
        )
        response.raise_for_status()

        return set(
            response.json().get(
                "healthy_workers",
                [],
            )
        )

    except Exception:
        return set()


def wait_gateway_topology(
    topology,
    timeout=60,
):
    expected = EXPECTED_WORKERS[topology]

    start = time.perf_counter()

    while time.perf_counter() - start < timeout:

        if gateway_workers() == expected:
            return True

        time.sleep(2)

    return False


def save_result(result):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = OUTPUT_FILE.exists()

    with OUTPUT_FILE.open(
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


def rollback(topology, run_id):
    print()
    print("Attempting rollback ->", topology)

    stop_vllm()
    wait_for_gpu_clear(60)

    processes = start_topology(
        topology,
        run_id + "_rollback",
    )

    if not wait_until_healthy(
        topology,
        600,
    ):
        print("ROLLBACK FAILED: topology health")
        return False

    ok, _ = direct_inference(topology)

    if not ok:
        print("ROLLBACK FAILED: inference")
        return False

    if not wait_gateway_topology(
        topology,
        90,
    ):
        print("ROLLBACK FAILED: gateway")
        return False

    close_logs(processes)

    print("Rollback successful.")
    return True


def switch(
    from_topology,
    to_topology,
):
    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    detected = infer_direct_topology()

    print()
    print("=" * 72)
    print("RUNTIME TOPOLOGY SWITCH")
    print("=" * 72)
    print("Expected current:", from_topology)
    print("Detected current:", detected)
    print("Target:", to_topology)

    if detected != from_topology:
        raise RuntimeError(
            "Refusing switch: actual topology "
            f"is {detected}, expected {from_topology}"
        )

    if from_topology == to_topology:
        raise RuntimeError(
            "Source and target are identical."
        )

    t0 = time.perf_counter()

    target_processes = []

    try:
        print()
        print(
            f"SWITCHING: {from_topology} "
            f"-> {to_topology}"
        )

        stop_vllm()

        if not wait_for_gpu_clear(60):
            raise RuntimeError(
                "Old topology did not release GPUs."
            )

        t_stopped = time.perf_counter()

        target_processes = start_topology(
            to_topology,
            run_id + "_target",
        )

        t_launched = time.perf_counter()

        print(
            "Waiting for target model health..."
        )

        if not wait_until_healthy(
            to_topology,
            600,
        ):
            raise RuntimeError(
                "Target topology failed health."
            )

        t_health = time.perf_counter()

        ok, direct_latency = direct_inference(
            to_topology
        )

        if not ok:
            raise RuntimeError(
                "Target direct inference failed."
            )

        t_direct = time.perf_counter()

        print(
            "Waiting for gateway topology state..."
        )

        if not wait_gateway_topology(
            to_topology,
            90,
        ):
            raise RuntimeError(
                "Gateway did not converge "
                "to target topology."
            )

        t_gateway_topology = time.perf_counter()

        gateway_ok, gateway_latency = (
            gateway_inference()
        )

        if not gateway_ok:
            raise RuntimeError(
                "Gateway inference failed "
                "after switch."
            )

        t_done = time.perf_counter()

        result = {
            "timestamp":
                datetime.now().isoformat(),

            "from_topology":
                from_topology,

            "to_topology":
                to_topology,

            "shutdown_sec":
                round(t_stopped - t0, 3),

            "launch_dispatch_sec":
                round(t_launched - t_stopped, 3),

            "model_health_sec":
                round(t_health - t_launched, 3),

            "direct_inference_sec":
                round(direct_latency, 3),

            "direct_service_ready_sec":
                round(t_direct - t0, 3),

            "gateway_topology_ready_sec":
                round(
                    t_gateway_topology - t0,
                    3,
                ),

            "gateway_inference_sec":
                round(gateway_latency, 3),

            "total_switch_sec":
                round(t_done - t0, 3),

            "success": True,
        }

        save_result(result)

        print()
        print("=" * 72)
        print("SWITCH COMPLETE")
        print("=" * 72)

        for key, value in result.items():
            print(f"{key}: {value}")

        return result

    except Exception as error:

        print()
        print(
            "SWITCH FAILED:",
            str(error),
        )

        rollback(
            from_topology,
            run_id,
        )

        raise

    finally:
        close_logs(
            target_processes
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--from-topology",
        choices=EXPECTED_PORTS.keys(),
        required=True,
    )

    parser.add_argument(
        "--to-topology",
        choices=EXPECTED_PORTS.keys(),
        required=True,
    )

    args = parser.parse_args()

    switch(
        args.from_topology,
        args.to_topology,
    )


if __name__ == "__main__":
    main()
