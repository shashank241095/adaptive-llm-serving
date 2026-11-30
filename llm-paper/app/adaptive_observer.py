import statistics
import threading
import time
from collections import deque


class AdaptiveObserver:

    def __init__(
        self,
        window_sec=60,
        prompt_threshold=1024,
        output_threshold=300,
        min_ready_sec=10,
        min_ready_requests=20,
    ):
        self.window_sec = window_sec
        self.prompt_threshold = prompt_threshold
        self.output_threshold = output_threshold
        self.min_ready_sec = min_ready_sec
        self.min_ready_requests = min_ready_requests

        self.events = deque()
        self.events_by_id = {}
        self.next_id = 0
        self.lock = threading.Lock()

    def _estimate_prompt_tokens(self, prompt):
        # Coarse fallback only.
        # Our current workload classes are far apart:
        # ~128 vs ~2048 tokens.
        return max(1, len(prompt.split()) + 10)

    def _cleanup(self, now):
        cutoff = now - self.window_sec

        while self.events and self.events[0]["timestamp"] < cutoff:
            event = self.events.popleft()
            self.events_by_id.pop(
                event["request_id"],
                None,
            )

    def record_arrival(self, prompt, max_tokens):
        now = time.time()

        with self.lock:
            self._cleanup(now)

            request_id = self.next_id
            self.next_id += 1

            event = {
                "request_id": request_id,
                "timestamp": now,
                "prompt_tokens":
                    self._estimate_prompt_tokens(prompt),
                "prompt_tokens_exact": False,
                "max_tokens": int(max_tokens),
            }

            self.events.append(event)
            self.events_by_id[request_id] = event

            return request_id

    def record_completion(
        self,
        request_id,
        actual_prompt_tokens,
    ):
        if actual_prompt_tokens is None:
            return

        with self.lock:
            event = self.events_by_id.get(request_id)

            if event is None:
                return

            event["prompt_tokens"] = int(
                actual_prompt_tokens
            )

            event["prompt_tokens_exact"] = True

    def status(self):
        now = time.time()

        with self.lock:
            self._cleanup(now)

            events = list(self.events)

        if not events:
            return {
                "ready": False,
                "window_sec": self.window_sec,
                "requests": 0,
                "rps": 0.0,
                "observed_span_sec": 0.0,
                "median_prompt_tokens": None,
                "median_max_tokens": None,
                "workload": None,
                "exact_prompt_fraction": 0.0,
            }

        first_timestamp = events[0]["timestamp"]
        last_timestamp = events[-1]["timestamp"]

        observed_span = min(
            self.window_sec,
            max(now - first_timestamp, 1.0),
        )

        arrival_span = max(
            last_timestamp - first_timestamp,
            1.0,
        )

        if len(events) > 1:
            rps = (
                (len(events) - 1)
                / arrival_span
            )
        else:
            rps = 0.0

        idle_sec = max(
            0.0,
            now - last_timestamp,
        )

        prompt_tokens = [
            event["prompt_tokens"]
            for event in events
        ]

        output_tokens = [
            event["max_tokens"]
            for event in events
        ]

        exact_count = sum(
            1
            for event in events
            if event["prompt_tokens_exact"]
        )

        median_prompt = statistics.median(
            prompt_tokens
        )

        median_output = statistics.median(
            output_tokens
        )

        prompt_class = (
            "short"
            if median_prompt < self.prompt_threshold
            else "long"
        )

        output_class = (
            "short"
            if median_output < self.output_threshold
            else "long"
        )

        workload = (
            f"{prompt_class}_{output_class}"
        )

        ready = (
            observed_span >= self.min_ready_sec
            and len(events) >= self.min_ready_requests
        )

        return {
            "ready": ready,
            "window_sec": self.window_sec,
            "requests": len(events),
            "rps": round(rps, 2),
            "observed_span_sec":
                round(observed_span, 2),
            "arrival_span_sec":
                round(arrival_span, 2),
            "idle_sec":
                round(idle_sec, 2),
            "median_prompt_tokens":
                round(median_prompt, 2),
            "median_max_tokens":
                round(median_output, 2),
            "workload": workload,
            "exact_prompt_fraction":
                round(exact_count / len(events), 3),
        }
