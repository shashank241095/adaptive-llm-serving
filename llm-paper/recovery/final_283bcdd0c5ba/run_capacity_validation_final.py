import sys; sys.path.insert(0, "/workspace/llm-paper")
import asyncio
import csv
import json
import time
import traceback
import httpx
import subprocess
from pathlib import Path
from transformers import AutoTokenizer

from experiments.final_comparison import run_policy_trial as r
from experiments.final_comparison import run_policy_trial_v2 as v2

OUT = Path("/workspace/llm-paper/results/capacity_283bcdd0c5ba")
DURATION = 180

WORKLOADS = [
    ("short_short", 60, 128, 100),
    ("short_long", 16, 128, 500)
]

# Extend worker startup timeout to 30 minutes.
original_wait_direct = r.wait_direct

def extended_wait_direct(topology, timeout=1800):
    return original_wait_direct(
        topology, timeout=max(timeout, 1800)
    )

r.wait_direct = extended_wait_direct

def wait_ready(topology, timeout=1800):

    expected = (
        {"worker-1", "worker-2"}
        if topology == "two_tp2"
        else {"worker-0", "worker-1", "worker-2", "worker-3"}
    )

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        try:
            status = httpx.get(
                "http://localhost:8000/adaptive/status",
                timeout=5
            ).json()

            if (
                set(status["healthy_workers"]) == expected
                and r.detect_topology() == topology
            ):
                print("READY:", topology, flush=True)
                return

        except Exception as e:
            print("Readiness retry:", str(e), flush=True)

        print("Waiting for", topology, flush=True)
        time.sleep(15)

    raise RuntimeError(f"{topology} readiness timeout")


async def preflight(tokenizer, prompt, output_tokens):

    deadline = time.monotonic() + 300

    async with httpx.AsyncClient(timeout=90) as client:

        while time.monotonic() < deadline:

            try:
                t = asyncio.get_running_loop().time()

                probe = await asyncio.wait_for(
                    v2.one_request(
                        client, -1, prompt,
                        output_tokens, t, t
                    ),
                    timeout=min(
                        90, max(1, deadline-time.monotonic())
                    )
                )

                code = probe.get("status_code")

                if code == 200:

                    expected = r.chat_token_count(
                        tokenizer, prompt
                    )

                    assert probe["prompt_tokens"] == expected, probe
                    assert probe["completion_tokens"] == output_tokens, probe

                    return

                if code not in (
                    None, 0, 429, 500, 502, 503, 504
                ):
                    raise RuntimeError(probe)

                print(
                    "Preflight retry, HTTP:", code,
                    flush=True
                )

            except (httpx.RequestError, TimeoutError) as e:
                print("Preflight retry:", str(e), flush=True)

            await asyncio.sleep(5)

    raise RuntimeError("Preflight timeout")


async def main():

    # Prevent overwriting existing experiments.
    OUT.mkdir(parents=True, exist_ok=False)

    print("CAPACITY VALIDATION STARTED", flush=True)

    # Preserve hardware information for the paper.
    with open(OUT / "gpu_info.txt", "w") as f:
        subprocess.run(
            ["nvidia-smi", "-q"],
            stdout=f, stderr=subprocess.STDOUT
        )

    with open(OUT / "gpu_topology.txt", "w") as f:
        subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            stdout=f, stderr=subprocess.STDOUT
        )

    await asyncio.to_thread(wait_ready, "two_tp2")

    print("Preparing prompt pools", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-8B"
    )

    pools = {}
    prompt_counts = {}
    summaries = []

    for workload, rate, p, o in WORKLOADS:

        pools[workload] = [
            r.make_exact_prompt(tokenizer, p, i)
            for i in range(32)
        ]

        counts = {
            r.chat_token_count(tokenizer, x)
            for x in pools[workload]
        }

        assert all(abs(x-p) <= 2 for x in counts), counts

        prompt_counts[workload] = counts

        print("Prompt pool:", workload, counts, flush=True)

    for topology in ["two_tp2", "four_replicas"]:

        if topology == "four_replicas":

            print("SWITCHING TO:", topology, flush=True)

            started = time.monotonic()

            await asyncio.to_thread(
                r.ensure_topology,
                topology,
                OUT / "switches.csv"
            )

            await asyncio.to_thread(wait_ready, topology)

            elapsed = time.monotonic() - started

            (OUT / "measured_switch.json").write_text(
                json.dumps({
                    "from": "two_tp2",
                    "to": "four_replicas",
                    "elapsed_sec": elapsed
                }, indent=2)
            )

            print("SWITCH COMPLETE:", elapsed, flush=True)

        for workload, rate, p, o in WORKLOADS:

            await asyncio.to_thread(wait_ready, topology)

            # Retry temporary failures before starting traffic.
            await preflight(
                tokenizer,
                pools[workload][0],
                o
            )

            print(
                "PREFLIGHT PASSED:",
                topology, workload,
                flush=True
            )

            phase = {
                "name": workload,
                "workload": workload,
                "rps": rate,
                "duration_sec": DURATION,
                "prompt_tokens": p,
                "max_tokens": o
            }

            path = OUT / (
                f"{topology}_{workload}_{rate}_requests.csv"
            )

            print(
                "RUNNING:", topology, workload, rate,
                flush=True
            )

            # Do not retry rejected benchmark requests.
            await v2.traffic(
                phase, pools[workload], path
            )

            with open(path) as f:
                rows = list(csv.DictReader(f))

            successful = [
                x for x in rows
                if x["status_code"] == "200"
            ]

            rejected = sum(
                x["status_code"] == "429" for x in rows
            )

            failures = len(rows)-len(successful)-rejected

            invalid_tokens = sum(
                int(float(x.get("prompt_tokens") or -1))
                not in prompt_counts[workload]
                or int(float(x.get("completion_tokens") or -1)) != o
                for x in successful
            )

            steady = [
                x for x in successful
                if 60 <= float(x["finish_sec"]) < 150
            ]

            elapsed = max(
                (float(x["finish_sec"]) for x in rows),
                default=0
            )

            valid = (
                len(rows) == rate * DURATION
                and len(successful) > 0
                and invalid_tokens == 0
            )

            result = {
                "topology": topology,
                "workload": workload,
                "arrival_rps": rate,
                "duration_sec": DURATION,
                "requests": len(rows),
                "successful": len(successful),
                "rejected_429": rejected,
                "failures": failures,
                "invalid_tokens": invalid_tokens,
                "offer_rps": round(
                    len(successful)/DURATION, 3
                ),
                "drain_rps": round(
                    len(successful)/elapsed, 3
                ) if elapsed else 0,
                "steady_rps": round(
                    len(steady)/90, 3
                ),
                "valid": valid
            }

            summaries.append(result)

            # Save after every measurement.
            with open(OUT / "summary.csv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(result)
                )
                writer.writeheader()
                writer.writerows(summaries)

            print("RESULT:", json.dumps(result), flush=True)

            if failures:
                print(
                    "WARNING: unexpected request failures:",
                    failures, flush=True
                )

            if not valid:
                raise RuntimeError(
                    "Measurement failed integrity checks"
                )

    print("ALL CAPACITY EXPERIMENTS COMPLETE", flush=True)


try:
    asyncio.run(main())

except Exception:
    traceback.print_exc()
    print("EXPERIMENT STOPPED. Existing results preserved.", flush=True)
    raise
