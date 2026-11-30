#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODEL = "Qwen/Qwen3-8B"
SERVED_MODEL = "qwen3-8b"

PROJECT = Path("/workspace/llm-paper")
VLLM_BIN = PROJECT / ".venv/bin/vllm"
HF_HOME = "/workspace/huggingface"
VLLM_CACHE = "/workspace/vllm-cache"

GATEWAY_URL = "http://127.0.0.1:8000/generate"
OUTPUT_FILE = PROJECT / "analysis/reconfiguration/reconfiguration_runs.csv"
LOG_DIR = Path("/workspace/reconfig_logs")

TOPOLOGIES = {
    "four_replicas": [
        {"gpus": "0", "port": 8101, "tp": 1},
        {"gpus": "1", "port": 8102, "tp": 1},
        {"gpus": "2", "port": 8103, "tp": 1},
        {"gpus": "3", "port": 8104, "tp": 1},
    ],
    "two_tp2": [
        {"gpus": "0,1", "port": 8102, "tp": 2},
        {"gpus": "2,3", "port": 8103, "tp": 2},
    ],
    "tp4": [
        {"gpus": "0,1,2,3", "port": 8102, "tp": 4},
    ],
}


def run(command, *, capture_output=True, timeout=None):
    return subprocess.run(
        command,
        text=True,
        capture_output=capture_output,
        timeout=timeout,
    )


def stop_vllm():
    run(["pkill", "-TERM", "-f", "[v]llm serve"])


def gpu_processes_running():
    result = run([
        "nvidia-smi",
        "--query-compute-apps=pid",
        "--format=csv,noheader",
    ])
    return bool(result.stdout.strip())


def wait_for_gpu_clear(timeout=60):
    start = time.perf_counter()

    while time.perf_counter() - start < timeout:
        if not gpu_processes_running():
            return True
        time.sleep(1)

    return False


def start_topology(topology, run_id):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    processes = []

    for instance in TOPOLOGIES[topology]:
        env = os.environ.copy()
        env["HF_HOME"] = HF_HOME
        env["VLLM_CACHE_ROOT"] = VLLM_CACHE
        env["CUDA_VISIBLE_DEVICES"] = instance["gpus"]

        port = instance["port"]
        tp = instance["tp"]

        log_path = LOG_DIR / f"{run_id}_{topology}_{port}.log"
        log_file = open(log_path, "w")

        command = [
            str(VLLM_BIN),
            "serve",
            MODEL,
            "--host", "0.0.0.0",
            "--port", str(port),
            "--served-model-name", SERVED_MODEL,
            "--max-model-len", "8192",
            "--tensor-parallel-size", str(tp),
            "--safetensors-load-strategy", "prefetch",
            "--enable-per-request-metrics",
            "--no-enable-prefix-caching",
            "--generation-config", "vllm",
        ]

        process = subprocess.Popen(
            command,
            cwd=PROJECT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

        processes.append((process, log_file, log_path))

    return processes


def port_healthy(port):
    result = run([
        "curl", "-sf", "--max-time", "2",
        f"http://127.0.0.1:{port}/health",
    ])
    return result.returncode == 0


def topology_healthy(topology):
    return all(
        port_healthy(instance["port"])
        for instance in TOPOLOGIES[topology]
    )


def wait_until_healthy(topology, timeout=600):
    start = time.perf_counter()

    while time.perf_counter() - start < timeout:
        if topology_healthy(topology):
            return True
        time.sleep(1)

    return False


def direct_inference(topology):
    port = TOPOLOGIES[topology][0]["port"]

    payload = json.dumps({
        "model": SERVED_MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Explain distributed systems in one sentence.",
            }
        ],
        "max_tokens": 20,
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
    })

    start = time.perf_counter()

    result = run([
        "curl", "-sS",
        "--max-time", "180",
        "-o", "/tmp/reconfig_direct_response.json",
        "-w", "%{http_code}",
        "-H", "Content-Type: application/json",
        "-d", payload,
        f"http://127.0.0.1:{port}/v1/chat/completions",
    ])

    latency = time.perf_counter() - start
    success = result.returncode == 0 and result.stdout.strip() == "200"

    return success, latency


def gateway_inference():
    payload = json.dumps({
        "prompt": "Explain distributed systems in one sentence.",
        "max_tokens": 20,
        "benchmark": True,
    })

    start = time.perf_counter()

    result = run([
        "curl", "-sS",
        "--max-time", "180",
        "-o", "/tmp/reconfig_gateway_response.json",
        "-w", "%{http_code}",
        "-H", "Content-Type: application/json",
        "-d", payload,
        GATEWAY_URL,
    ])

    latency = time.perf_counter() - start
    success = result.returncode == 0 and result.stdout.strip() == "200"

    return success, latency


def wait_for_gateway_ready(timeout=60):
    start = time.perf_counter()

    while time.perf_counter() - start < timeout:
        success, latency = gateway_inference()
        if success:
            return True, latency
        time.sleep(1)

    return False, None


def save_result(result):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    exists = OUTPUT_FILE.exists()

    with OUTPUT_FILE.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=result.keys())

        if not exists:
            writer.writeheader()

        writer.writerow(result)


def close_logs(processes):
    for _, log_file, _ in processes:
        try:
            log_file.close()
        except Exception:
            pass


def run_experiment(args):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    print()
    print("=" * 72)
    print(f"Preparing source topology: {args.from_topology}")
    print("=" * 72)

    stop_vllm()

    if not wait_for_gpu_clear(args.gpu_clear_timeout):
        raise RuntimeError("GPU processes did not terminate before source startup.")

    source_processes = start_topology(
        args.from_topology,
        run_id + "_source",
    )

    print("Waiting for source topology health...")

    if not wait_until_healthy(
        args.from_topology,
        args.health_timeout,
    ):
        close_logs(source_processes)
        raise RuntimeError("Source topology never became healthy.")

    success, _ = direct_inference(args.from_topology)

    if not success:
        close_logs(source_processes)
        raise RuntimeError("Source topology direct inference failed.")

    gateway_ok, _ = wait_for_gateway_ready(args.gateway_timeout)

    if not gateway_ok:
        close_logs(source_processes)
        raise RuntimeError("Gateway never recognized the source topology.")

    print(f"{args.from_topology} ready through gateway.")
    print(f"Stabilizing for {args.stabilize_seconds}s...")
    time.sleep(args.stabilize_seconds)

    print()
    print("=" * 72)
    print(f"SWITCH: {args.from_topology} -> {args.to_topology}")
    print("=" * 72)

    # -----------------------------------------------------
    # Reconfiguration timing begins here.
    # -----------------------------------------------------
    t0 = time.perf_counter()

    stop_vllm()

    if not wait_for_gpu_clear(args.gpu_clear_timeout):
        close_logs(source_processes)
        raise RuntimeError("Old topology did not release GPUs.")

    t_old_stopped = time.perf_counter()

    t_launch_start = time.perf_counter()
    target_processes = start_topology(
        args.to_topology,
        run_id + "_target",
    )
    t_launch_complete = time.perf_counter()

    print(f"Waiting for {args.to_topology} health...")

    if not wait_until_healthy(
        args.to_topology,
        args.health_timeout,
    ):
        close_logs(source_processes)
        close_logs(target_processes)
        raise RuntimeError("Target topology never became healthy.")

    t_healthy = time.perf_counter()

    direct_success, direct_latency = direct_inference(args.to_topology)
    t_direct_ready = time.perf_counter()

    if not direct_success:
        close_logs(source_processes)
        close_logs(target_processes)
        raise RuntimeError("First direct target inference failed.")

    print("Target vLLM healthy. Waiting for gateway to recognize it...")

    gateway_success, gateway_latency = wait_for_gateway_ready(
        args.gateway_timeout
    )
    t_gateway_ready = time.perf_counter()

    if not gateway_success:
        close_logs(source_processes)
        close_logs(target_processes)
        raise RuntimeError("Gateway never recognized target topology.")

    result = {
        "timestamp": datetime.now().isoformat(),
        "from_topology": args.from_topology,
        "to_topology": args.to_topology,

        # Old topology shutdown + GPU release.
        "old_shutdown_sec": round(t_old_stopped - t0, 3),

        # Time required simply to dispatch the new vLLM processes.
        "launch_dispatch_sec": round(
            t_launch_complete - t_launch_start,
            3,
        ),

        # New vLLM /health readiness, measured from launch start.
        "model_health_ready_sec": round(
            t_healthy - t_launch_start,
            3,
        ),

        # First real request sent directly to the new vLLM server.
        "direct_first_inference_latency_sec": round(
            direct_latency,
            3,
        ),

        # From beginning of switch until direct inference completed.
        "direct_service_ready_sec": round(
            t_direct_ready - t0,
            3,
        ),

        # Latency of the first successful request through the gateway.
        "gateway_first_inference_latency_sec": round(
            gateway_latency,
            3,
        ),

        # This is the most useful end-to-end switch cost:
        # from stopping the old topology until traffic works via gateway.
        "total_reconfiguration_sec": round(
            t_gateway_ready - t0,
            3,
        ),
    }

    print()
    print("=" * 72)
    print("RESULT")
    print("=" * 72)

    for key, value in result.items():
        print(f"{key}: {value}")

    save_result(result)

    print()
    print(f"Saved -> {OUTPUT_FILE}")

    close_logs(source_processes)
    close_logs(target_processes)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--from-topology",
        choices=TOPOLOGIES.keys(),
        required=True,
    )

    parser.add_argument(
        "--to-topology",
        choices=TOPOLOGIES.keys(),
        required=True,
    )

    parser.add_argument(
        "--stabilize-seconds",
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

    args = parser.parse_args()

    if args.from_topology == args.to_topology:
        raise ValueError("Source and target topology must be different.")

    if not VLLM_BIN.exists():
        raise RuntimeError(f"vLLM executable not found: {VLLM_BIN}")

    os.chdir(PROJECT)

    run_experiment(args)


if __name__ == "__main__":
    main()
