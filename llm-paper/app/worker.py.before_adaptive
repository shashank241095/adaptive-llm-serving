import httpx


class Worker:

    def __init__(
        self,
        worker_id: str,
        url: str,
        model: str
    ):
        self.worker_id = worker_id
        self.url = url
        self.model = model

        self.healthy = True
        self.health_failures = 0
        self.health_failure_threshold = 3


    def check_health(self):

        try:

            response = httpx.get(
                f"{self.url}/health",
                timeout=10.0
            )

            if response.status_code == 200:
                self.health_failures = 0
                self.healthy = True
            else:
                self.health_failures += 1

        except Exception:
            self.health_failures += 1


        if (
            self.health_failures
            >= self.health_failure_threshold
        ):
            self.healthy = False


    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        benchmark: bool,
        client: httpx.AsyncClient
    ):

        payload = {
            "model": self.model,

            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            "max_tokens": max_tokens,

            "temperature": 0.0,

            "n": 1,

            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }

        # For paper experiments,
        # force exactly max_tokens output tokens.
        if benchmark:
            payload["ignore_eos"] = True


        response = await client.post(
            f"{self.url}/v1/chat/completions",
            json=payload
        )

        response.raise_for_status()

        # IMPORTANT:
        # Return FULL vLLM response.
        #
        # This preserves:
        # - usage
        # - metrics
        # - choices
        # etc.
        data = response.json()

        data["worker_id"] = self.worker_id

        return data