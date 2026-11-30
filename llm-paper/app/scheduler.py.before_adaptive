import os
import threading
from threading import Lock

from app.worker import Worker


def create_workers():

    worker_urls = [
        url.strip()
        for url in os.environ[
            "WORKER_URLS"
        ].split(",")
        if url.strip()
    ]

    return [
        Worker(
            worker_id=f"worker-{i}",
            url=url,
            model="qwen3-8b"
        )
        for i, url in enumerate(
            worker_urls
        )
    ]


class RoundRobinScheduler:

    def __init__(self):

        self.workers = create_workers()

        self.current_index = 0

        self.lock = Lock()


    def release_worker(
        self,
        worker
    ):
        pass


    def get_next_worker(self):

        with self.lock:

            total_workers = len(
                self.workers
            )

            for _ in range(
                total_workers
            ):

                worker = self.workers[
                    self.current_index
                ]

                self.current_index = (
                    self.current_index + 1
                ) % total_workers

                if worker.healthy:
                    return worker

        raise Exception(
            "No healthy workers available"
        )


    def check_workers_health(self):

        for worker in self.workers:
            worker.check_health()


class LeastActiveScheduler:

    def __init__(self):

        self.workers = create_workers()

        self.active_requests = {
            worker.worker_id: 0
            for worker in self.workers
        }

        self.lock = threading.Lock()


    def get_next_worker(self):

        with self.lock:

            healthy_workers = [
                worker
                for worker in self.workers
                if worker.healthy
            ]

            if not healthy_workers:
                raise Exception(
                    "No healthy workers available"
                )

            worker = min(
                healthy_workers,
                key=lambda w:
                    self.active_requests[
                        w.worker_id
                    ]
            )

            self.active_requests[
                worker.worker_id
            ] += 1

            return worker


    def release_worker(
        self,
        worker
    ):

        with self.lock:

            self.active_requests[
                worker.worker_id
            ] -= 1


    def check_workers_health(self):

        for worker in self.workers:
            worker.check_health()