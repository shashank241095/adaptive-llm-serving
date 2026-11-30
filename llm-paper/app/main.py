from contextlib import asynccontextmanager
import asyncio
import threading
import time

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.adaptive_observer import AdaptiveObserver

from app.scheduler import (
    RoundRobinScheduler,
    LeastActiveScheduler
)


MAX_OUTSTANDING_REQUESTS = 256
MAX_ACTIVE_INFERENCE = 128

SCHEDULER_TYPE = "round-robin"


if SCHEDULER_TYPE == "round-robin":
    scheduler = RoundRobinScheduler()
else:
    scheduler = LeastActiveScheduler()


adaptive_observer = AdaptiveObserver(window_sec=60)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    benchmark: bool = False


def health_check_loop():

    while True:

        scheduler.check_workers_health()

        for worker in scheduler.workers:

            print(
                worker.worker_id,
                "healthy =",
                worker.healthy
            )

        time.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Shared async HTTP client used by all
    # requests going from gateway -> vLLM.
    app.state.http_client = httpx.AsyncClient(

        timeout=httpx.Timeout(
            120.0
        ),

        limits=httpx.Limits(
            max_connections=200,
            max_keepalive_connections=100
        )
    )

    # Maximum 128 requests can actively
    # enter the inference path.
    app.state.inference_semaphore = (
        asyncio.Semaphore(
            MAX_ACTIVE_INFERENCE
        )
    )

    # Maximum total requests inside
    # the gateway = 256.
    app.state.outstanding_requests = 0

    app.state.admission_lock = (
        asyncio.Lock()
    )

    # Background health-check thread.
    thread = threading.Thread(
        target=health_check_loop,
        daemon=True
    )

    thread.start()

    # Startup complete.
    yield

    # Shutdown cleanup.
    await app.state.http_client.aclose()


app = FastAPI(
    lifespan=lifespan
)


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/adaptive/status")
def adaptive_status():

    status = adaptive_observer.status()

    status["healthy_workers"] = [
        worker.worker_id
        for worker in scheduler.workers
        if worker.healthy
    ]

    return status


@app.post("/generate")
async def generate(
    request: GenerateRequest
):

    start_time = time.perf_counter()

    observation_id = (
        adaptive_observer.record_arrival(
            request.prompt,
            request.max_tokens,
        )
    )

    # ---------------------------------
    # Admission control
    #
    # At most 256 requests may exist
    # inside the gateway at once.
    # ---------------------------------

    async with app.state.admission_lock:

        if (
            app.state.outstanding_requests
            >= MAX_OUTSTANDING_REQUESTS
        ):

            raise HTTPException(
                status_code=429,
                detail=(
                    "Inference service overloaded"
                )
            )

        app.state.outstanding_requests += 1


    try:

        # ---------------------------------
        # Backpressure
        #
        # At most 128 requests actively
        # enter inference.
        #
        # Requests 129-256 wait here.
        # ---------------------------------

        async with app.state.inference_semaphore:

            total_workers = len(
                scheduler.workers
            )

            # ---------------------------------
            # Retry across available workers.
            #
            # We are KEEPING this behavior
            # unchanged for this experiment.
            # ---------------------------------

            for _ in range(
                total_workers
            ):

                # Important:
                # worker may never get assigned
                # if get_next_worker() fails.
                worker = None

                try:

                    worker = (
                        scheduler
                        .get_next_worker()
                    )

                    response = (
                        await worker.generate(
                        request.prompt,
                        request.max_tokens,
                        request.benchmark,
                        app.state.http_client
                        )
                    )

                    latency_ms = (
                        time.perf_counter()
                        - start_time
                    ) * 1000

                    response["worker_id"] = worker.worker_id

                    response[
                        "latency_ms"
                    ] = round(
                        latency_ms,
                        2
                    )

                    usage = response.get(
                        "usage",
                        {}
                    )

                    adaptive_observer.record_completion(
                        observation_id,
                        usage.get("prompt_tokens"),
                    )

                    return response

                except Exception:

                    # Try another healthy
                    # worker if possible.
                    continue

                finally:

                    # Only release if a worker
                    # was actually selected.
                    if worker is not None:

                        scheduler.release_worker(
                            worker
                        )

            # If every worker attempt failed,
            # return a controlled 503 instead
            # of an uncaught HTTP 500.
            raise HTTPException(
                status_code=503,
                detail=(
                    "All workers unavailable"
                )
            )

    finally:

        # Request is finished regardless of:
        # - success
        # - 503
        # - exception
        #
        # Free one admission slot.

        async with app.state.admission_lock:

            app.state.outstanding_requests -= 1