import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path

from experiments.final_comparison import run_policy_trial as r

DURATION = 240
START = 90
END = 210

OUT = Path("results/steady_state_validation") / (
    datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=True)


async def main():

    r.ensure_gateway()

    tokenizer = r.AutoTokenizer.from_pretrained(r.MODEL)

    pools = {}

    for workload in ["short_short", "long_short"]:

        tokens, _ = r.TOKENS[workload]

        pools[workload] = [
            r.make_exact_prompt(tokenizer, tokens, i)
            for i in range(32)
        ]

        assert {
            r.chat_token_count(tokenizer, p)
            for p in pools[workload]
        } == {tokens}

    current = r.detect_topology()

    order = ["four_replicas", "two_tp2"]

    if current == "two_tp2":
        order.reverse()

    print("Current topology:", current)
    print("Execution order:", order)

    summaries = []

    for topology in order:

        print("\nSETTING UP:", topology)

        await asyncio.to_thread(
            r.ensure_topology,
            topology,
            OUT / "switches.csv"
        )

        for workload, rate in [
            ("short_short", 60),
            ("long_short", 20)
        ]:

            print(
                "\nRUNNING:",
                topology,
                workload,
                rate,
                "RPS"
            )

            p, o = r.TOKENS[workload]

            phase = {
                "workload": workload,
                "rps": rate,
                "duration_sec": DURATION,
                "prompt_tokens": p,
                "max_tokens": o
            }

            path = OUT / (
                f"{topology}_{workload}_{rate}_requests.csv"
            )

            rows = await r.traffic(
                phase,
                pools[workload],
                path
            )

            successful = [
                x for x in rows
                if x.get("status_code") == 200
            ]

            steady = [
                x for x in successful
                if START <= float(x["finish_sec"]) < END
            ]

            elapsed = max(
                float(x["finish_sec"]) for x in rows
            )

            rejected = sum(
                x.get("status_code") == 429
                for x in rows
            )

            result = {
                "topology": topology,
                "workload": workload,
                "arrival_rps": rate,
                "duration_sec": DURATION,
                "requests": len(rows),
                "successful": len(successful),
                "rejected_429": rejected,
                "failures": len(rows) - len(successful) - rejected,
                "offer_rps": round(
                    len(successful) / DURATION, 3
                ),
                "drain_rps": round(
                    len(successful) / elapsed, 3
                ),
                "steady_rps": round(
                    len(steady) / (END - START), 3
                )
            }

            summaries.append(result)

            with open(OUT / "summary.csv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=list(result)
                )
                writer.writeheader()
                writer.writerows(summaries)

            print("RESULT:", result, flush=True)

    print("\nVALIDATION COMPLETE")
    print("Results:", OUT)


if __name__ == "__main__":
    asyncio.run(main())
