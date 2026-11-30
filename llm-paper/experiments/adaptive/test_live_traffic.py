import asyncio
import time
import httpx

URL = "http://127.0.0.1:8000/generate"
RATE = 10
DURATION = 30


async def send(client, i):
    payload = {
        "prompt": f"Request {i}: explain caching briefly.",
        "max_tokens": 100,
        "benchmark": True,
    }

    try:
        r = await client.post(URL, json=payload)
        return r.status_code
    except Exception:
        return -1


async def main():
    async with httpx.AsyncClient(timeout=120) as client:
        tasks = []
        start = time.perf_counter()

        for i in range(RATE * DURATION):
            target = start + i / RATE

            delay = target - time.perf_counter()

            if delay > 0:
                await asyncio.sleep(delay)

            tasks.append(
                asyncio.create_task(
                    send(client, i)
                )
            )

        results = await asyncio.gather(*tasks)

    print("requests:", len(results))
    print("200:", results.count(200))
    print("429:", results.count(429))


asyncio.run(main())
