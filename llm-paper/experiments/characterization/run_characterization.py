#!/usr/bin/env python3

import argparse
import asyncio
import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
GATEWAY_URL = "http://127.0.0.1:8000/generate"
RESULTS_ROOT = Path("results/final_blackwell/characterization")

PILOT_WORKLOADS = {
    "short_short": {"prompt_tokens": 128, "max_tokens": 100, "arrival_rates": [20, 25, 30, 35, 40]},
    "long_short": {"prompt_tokens": 2048, "max_tokens": 100, "arrival_rates": [5, 10, 15, 20, 25, 30, 35]},
    "short_long": {"prompt_tokens": 128, "max_tokens": 500, "arrival_rates": [3, 5, 8, 10, 12]},
    "long_long": {"prompt_tokens": 2048, "max_tokens": 500, "arrival_rates": [2, 4, 6, 8]},
}

SCOUT_WORKLOADS = {
    "short_short": {"prompt_tokens": 128, "max_tokens": 100, "arrival_rates": [20, 30, 40, 50, 60, 80]},
    "long_short": {"prompt_tokens": 2048, "max_tokens": 100, "arrival_rates": [5, 10, 15, 20, 25, 35, 45]},
    "short_long": {"prompt_tokens": 128, "max_tokens": 500, "arrival_rates": [3, 5, 8, 10, 12, 16]},
    "long_long": {"prompt_tokens": 2048, "max_tokens": 500, "arrival_rates": [2, 4, 6, 8, 10, 12]},
}

SENTENCES = [
    "Distributed systems coordinate independent components while preserving availability and correctness.",
    "Kafka partitions provide ordered logs and consumer groups divide partition ownership across consumers.",
    "Backpressure prevents overloaded services from accepting more work than they can process safely.",
    "Replication improves availability while introducing consistency and coordination tradeoffs during failures.",
    "Schedulers balance throughput latency fairness and resource utilization under changing request demand.",
    "Queueing delay grows rapidly when offered load approaches the effective service capacity of a system.",
    "Tensor parallel inference splits model computation across devices and introduces communication between ranks.",
    "Independent replicas increase request level parallelism while duplicating model weights across accelerators.",
    "Admission control protects latency objectives by rejecting excess work before queues become unbounded.",
    "Health checks and retries improve availability but must avoid retry storms during partial failures.",
    "Tail latency matters because user visible performance is often dominated by slow requests.",
    "GPU serving performance depends on prompt length output length batching memory pressure and communication.",
]

FILLERS = [
    " system", " data", " queue", " model", " worker", " request", " token", " cache",
    " graph", " node", " service", " state", " latency", " throughput", " routing", " scheduler",
    " replica", " partition", " network", " compute", " memory", " metric", " health", " retry",
    " load", " batch", " inference", " control", " response", " a", " b", " c", " d", ".", ",", ";", "\n",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = max(0, min(len(values) - 1, math.ceil(q * len(values)) - 1))
    return values[idx]


def r2(value):
    return None if value is None else round(float(value), 2)


def chat_token_count(tokenizer, content):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # Qwen tokenizer returns a BatchEncoding.
    ids = result["input_ids"]

    return len(ids)

def make_exact_prompt(tokenizer, target_tokens, seed):
    prefix = f"Request {seed}:"

    fillers = [
        " x",
        " a",
        " data",
        " request",
        " system",
    ]

    best_prompt = None
    best_diff = float("inf")
    best_count = None

    for filler in fillers:
        for n in range(0, target_tokens * 3):
            prompt = prefix + (filler * n)
            count = chat_token_count(tokenizer, prompt)

            diff = abs(count - target_tokens)

            if diff < best_diff:
                best_diff = diff
                best_prompt = prompt
                best_count = count

            if diff == 0:
                return prompt

            # Counts only grow from here for this filler.
            if count > target_tokens + 5:
                break

    if best_prompt is not None:
        print(
            f"WARNING: requested {target_tokens} tokens, "
            f"using {best_count} tokens"
        )
        return best_prompt

    raise RuntimeError(
        f"Could not construct prompt near {target_tokens} tokens"
    )

def build_prompt_pool(tokenizer, target_tokens, size, seed):
    print(f"Building {size} exact {target_tokens}-token prompts...")
    prompts = []
    for i in range(size):
        prompt = make_exact_prompt(tokenizer, target_tokens, seed + i)
        actual = chat_token_count(tokenizer, prompt)
        if actual != target_tokens:
            raise RuntimeError(f"Prompt mismatch: target={target_tokens}, actual={actual}")
        prompts.append(prompt)
    print(f"Prompt pool ready: {target_tokens} tokens x {size}")
    return prompts


def backend_payload(data):
    if not isinstance(data, dict):
        return {}, "unknown"
    worker_id = data.get("worker_id", "unknown")
    for key in ("response", "result", "backend_response", "data"):
        if isinstance(data.get(key), dict):
            return data[key], worker_id
    return data, worker_id


async def send_request(client, url, request_id, prompt, max_tokens, target_time, benchmark_start):
    loop = asyncio.get_running_loop()
    delay = target_time - loop.time()
    if delay > 0:
        await asyncio.sleep(delay)

    dispatch_time = loop.time()
    start = time.perf_counter()
    row = {
        "request_id": request_id,
        "target_send_offset_ms": (target_time - benchmark_start) * 1000,
        "dispatch_lag_ms": (dispatch_time - target_time) * 1000,
        "status_code": None,
        "success": False,
        "e2e_latency_ms": None,
        "finish_offset_ms": None,
        "worker_id": None,
        "prompt_tokens_actual": None,
        "completion_tokens_actual": None,
        "total_tokens_actual": None,
        "ttft_ms": None,
        "generation_time_ms": None,
        "queue_time_ms": None,
        "mean_itl_ms": None,
        "backend_tokens_per_second": None,
        "error_type": None,
        "error_message": None,
    }

    try:
        response = await client.post(url, json={"prompt": prompt, "max_tokens": max_tokens, "benchmark": True})
        row["status_code"] = response.status_code
        row["e2e_latency_ms"] = (time.perf_counter() - start) * 1000
        row["finish_offset_ms"] = (loop.time() - benchmark_start) * 1000

        if response.status_code != 200:
            row["error_type"] = f"HTTP_{response.status_code}"
            row["error_message"] = response.text[:500]
            return row

        data = response.json()
        backend, worker_id = backend_payload(data)
        usage = backend.get("usage") or data.get("usage") or {}
        metrics = backend.get("metrics") or data.get("metrics") or {}

        row["success"] = True
        row["worker_id"] = worker_id
        row["prompt_tokens_actual"] = usage.get("prompt_tokens")
        row["completion_tokens_actual"] = usage.get("completion_tokens")
        row["total_tokens_actual"] = usage.get("total_tokens")
        row["ttft_ms"] = metrics.get("time_to_first_token_ms")
        row["generation_time_ms"] = metrics.get("generation_time_ms")
        row["queue_time_ms"] = metrics.get("queue_time_ms")
        row["mean_itl_ms"] = metrics.get("mean_itl_ms")
        row["backend_tokens_per_second"] = metrics.get("tokens_per_second")
        return row
    except Exception as exc:
        row["e2e_latency_ms"] = (time.perf_counter() - start) * 1000
        row["finish_offset_ms"] = (loop.time() - benchmark_start) * 1000
        row["error_type"] = type(exc).__name__
        row["error_message"] = str(exc)[:500]
        return row


async def warmup(client, url, prompts, max_tokens, count):
    for i in range(count):
        response = await client.post(
            url,
            json={"prompt": prompts[i % len(prompts)], "max_tokens": min(max_tokens, 32), "benchmark": True},
        )
        if response.status_code != 200:
            raise RuntimeError(f"Gateway warmup failed: HTTP {response.status_code}: {response.text[:500]}")


def summarize(args, workload_name, workload, arrival_rate, rows, elapsed):
    success = [r for r in rows if r["success"]]
    rejected = sum(r["status_code"] == 429 for r in rows)
    failures = Counter(r["error_type"] for r in rows if r["error_type"])
    workers = Counter(r["worker_id"] for r in success if r["worker_id"])

    def vals(name):
        return [r[name] for r in success if r[name] is not None]

    e2e = vals("e2e_latency_ms")
    ttft = vals("ttft_ms")
    itl = vals("mean_itl_ms")
    queue = vals("queue_time_ms")
    gen = vals("generation_time_ms")
    tps = vals("backend_tokens_per_second")
    prompt_actual = vals("prompt_tokens_actual")
    completion_actual = vals("completion_tokens_actual")
    dispatch = [r["dispatch_lag_ms"] for r in rows if r["dispatch_lag_ms"] is not None]

    total = len(rows)
    ok = len(success)
    return {
        "timestamp_utc": utc_now(),
        "topology": args.topology,
        "trial": args.trial,
        "workload": workload_name,
        "prompt_tokens_target": workload["prompt_tokens"],
        "max_output_tokens": workload["max_tokens"],
        "arrival_rate_rps": arrival_rate,
        "test_duration_sec": args.duration,
        "requests_generated": total,
        "successful_requests": ok,
        "rejected_429": rejected,
        "other_failures": total - ok - rejected,
        "failure_types": json.dumps(failures, sort_keys=True),
        "admission_rate_percent": r2(100 * ok / total if total else 0),
        "successes_per_offer_window_rps": r2(ok / args.duration),
        "drain_adjusted_throughput_rps": r2(ok / elapsed if elapsed else 0),
        "total_benchmark_time_sec": r2(elapsed),
        "p50_e2e_ms": r2(percentile(e2e, 0.50)),
        "p95_e2e_ms": r2(percentile(e2e, 0.95)),
        "p99_e2e_ms": r2(percentile(e2e, 0.99)),
        "p50_ttft_ms": r2(percentile(ttft, 0.50)),
        "p95_ttft_ms": r2(percentile(ttft, 0.95)),
        "p99_ttft_ms": r2(percentile(ttft, 0.99)),
        "p50_mean_itl_ms": r2(percentile(itl, 0.50)),
        "p95_mean_itl_ms": r2(percentile(itl, 0.95)),
        "p99_mean_itl_ms": r2(percentile(itl, 0.99)),
        "p95_queue_ms": r2(percentile(queue, 0.95)),
        "p95_generation_ms": r2(percentile(gen, 0.95)),
        "median_backend_output_tps": r2(percentile(tps, 0.50)),
        "prompt_tokens_min": min(prompt_actual) if prompt_actual else None,
        "prompt_tokens_max": max(prompt_actual) if prompt_actual else None,
        "completion_tokens_min": min(completion_actual) if completion_actual else None,
        "completion_tokens_max": max(completion_actual) if completion_actual else None,
        "p99_dispatch_lag_ms": r2(percentile(dispatch, 0.99)),
        "worker_distribution": json.dumps(workers, sort_keys=True),
        "per_request_metrics_coverage_percent": r2(100 * len(ttft) / ok if ok else 0),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def completed_points(path):
    result = set()
    if not path.exists():
        return result
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            result.add((row["workload"], float(row["arrival_rate_rps"])))
    return result


def workloads_for(args):
    if args.rates_file:
        with Path(args.rates_file).open() as f:
            return json.load(f)
    return PILOT_WORKLOADS if args.profile == "pilot" else SCOUT_WORKLOADS


def ordered_rates(rates, order, seed):
    rates = list(rates)
    if order == "desc":
        rates.reverse()
    elif order == "shuffle":
        random.Random(seed).shuffle(rates)
    return rates


async def run_point(args, client, prompt_pool, workload_name, workload, arrival_rate, out_dir):
    total_requests = int(round(arrival_rate * args.duration))
    print("\n" + "=" * 78)
    print(f"{args.topology} | trial={args.trial} | {workload_name} | {arrival_rate:g} req/s")
    print("=" * 78)
    print(f"prompt={workload['prompt_tokens']} exact chat tokens | output={workload['max_tokens']} | requests={total_requests}")

    await warmup(client, args.gateway_url, prompt_pool, workload["max_tokens"], args.warmup_requests)
    await asyncio.sleep(2)

    loop = asyncio.get_running_loop()
    start = loop.time()
    tasks = []
    for request_id in range(total_requests):
        target = start + request_id / arrival_rate
        tasks.append(asyncio.create_task(send_request(
            client, args.gateway_url, request_id,
            prompt_pool[request_id % len(prompt_pool)], workload["max_tokens"], target, start
        )))

    rows = await asyncio.gather(*tasks)
    elapsed = loop.time() - start
    summary = summarize(args, workload_name, workload, arrival_rate, rows, elapsed)

    raw_path = out_dir / "raw" / f"{workload_name}__{arrival_rate:g}rps.csv"
    write_csv(raw_path, rows)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"raw -> {raw_path}")
    return summary


async def main_async(args):
    workloads = workloads_for(args)
    out_dir = Path(args.results_root) / args.topology / f"trial_{args.trial:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    done = completed_points(summary_path) if args.resume else set()

    print("Loading Qwen tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    targets = sorted({int(w["prompt_tokens"]) for w in workloads.values()})
    pools = {
        target: build_prompt_pool(tokenizer, target, args.prompt_pool_size, args.seed + i * 100000)
        for i, target in enumerate(targets)
    }

    metadata = {
        "timestamp_utc": utc_now(), "model": args.model, "topology": args.topology,
        "trial": args.trial, "profile": args.profile, "gateway_url": args.gateway_url,
        "duration_seconds": args.duration, "cooldown_seconds": args.cooldown,
        "prompt_pool_size": args.prompt_pool_size, "warmup_requests": args.warmup_requests,
        "rate_order": args.rate_order, "seed": args.seed, "python": sys.version,
        "platform": platform.platform(), "hostname": platform.node(), "git_commit": git_commit(),
        "workloads": workloads,
        "required_gateway_benchmark_behavior": {
            "temperature": 0.0, "ignore_eos": True, "n": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }
    with (out_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    timeout = httpx.Timeout(args.timeout, connect=5.0, pool=args.timeout)
    limits = httpx.Limits(max_connections=args.max_connections, max_keepalive_connections=args.max_keepalive_connections)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for workload_index, (name, workload) in enumerate(workloads.items()):
            rates = ordered_rates(workload["arrival_rates"], args.rate_order, args.seed + args.trial * 1000 + workload_index)
            for rate_index, rate in enumerate(rates):
                key = (name, float(rate))
                if key in done:
                    print(f"SKIP completed: {name} {rate} rps")
                    continue

                summary = await run_point(args, client, pools[int(workload["prompt_tokens"])], name, workload, float(rate), out_dir)
                append_csv(summary_path, summary)

                # Hard-stop if the backend exposes usage and the workload is not exact.
                if summary["prompt_tokens_min"] is not None:
                    if summary["prompt_tokens_min"] != workload["prompt_tokens"] or summary["prompt_tokens_max"] != workload["prompt_tokens"]:
                        raise RuntimeError("Actual prompt token count differs from target. Stop the run.")
                if summary["completion_tokens_min"] is not None:
                    if summary["completion_tokens_min"] != workload["max_tokens"] or summary["completion_tokens_max"] != workload["max_tokens"]:
                        raise RuntimeError("Actual output token count differs from target. Ensure gateway benchmark mode uses ignore_eos=True.")
                if summary["per_request_metrics_coverage_percent"] == 0:
                    print("WARNING: no vLLM per-request metrics. Start vLLM with --enable-per-request-metrics and preserve metrics in gateway response.")

                if rate_index < len(rates) - 1:
                    print(f"Cooling down {args.cooldown}s...")
                    await asyncio.sleep(args.cooldown)

    print("\n" + "=" * 78)
    print("CHARACTERIZATION COMPLETE")
    print("=" * 78)
    print(f"summary -> {summary_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Final LLM topology characterization driver")
    p.add_argument("--topology", required=True, choices=["four_replicas", "two_tp2", "tp4"])
    p.add_argument("--trial", type=int, default=1)
    p.add_argument("--profile", choices=["scout", "pilot"], default="scout")
    p.add_argument("--rates-file", help="Optional JSON workload/rate file; overrides --profile")
    p.add_argument("--gateway-url", default=GATEWAY_URL)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--duration", type=int, default=30)
    p.add_argument("--cooldown", type=int, default=15)
    p.add_argument("--prompt-pool-size", type=int, default=32)
    p.add_argument("--warmup-requests", type=int, default=8)
    p.add_argument("--rate-order", choices=["asc", "desc", "shuffle"], default="asc")
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--max-connections", type=int, default=1024)
    p.add_argument("--max-keepalive-connections", type=int, default=512)
    p.add_argument("--results-root", default=str(RESULTS_ROOT))
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
