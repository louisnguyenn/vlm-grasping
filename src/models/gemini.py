import os
import re
import time

from google import genai
from google.genai import errors
from dotenv import load_dotenv
from PIL import Image

from src.models.base import BaseVLM, InferenceResult


class GeminiVLM(BaseVLM):

    def __init__(
        self,
        model=None,
        min_request_interval=15.0,
        max_retries=4,
        initial_backoff=5.0
    ):
        load_dotenv()

        self.model = model or os.environ["GEMINI_MODEL"]

        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"]
        )

        if min_request_interval < 0:
            raise ValueError(
                "Request interval cannot be negative"
            )

        if max_retries < 0:
            raise ValueError(
                "Maximum retries cannot be negative"
            )

        if initial_backoff <= 0:
            raise ValueError(
                "Initial backoff must be positive"
            )

        self.min_request_interval = min_request_interval
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff

        self.last_request_time = None

        self.model_config = {
            "min_request_interval": min_request_interval,
            "max_retries": max_retries,
            "initial_backoff": initial_backoff
        }

    def wait_for_rate_limit(self):
        """Enforce minimum spacing between API requests."""

        if self.last_request_time is None:
            return

        elapsed = (
            time.monotonic() - self.last_request_time
        )

        wait_time = max(
            0.0,
            self.min_request_interval - elapsed
        )

        if wait_time > 0:

            print(
                f"  Rate limiter: waiting "
                f"{wait_time:.1f}s",
                flush=True
            )

            time.sleep(wait_time)

    @staticmethod
    def extract_retry_delay(error):
        """Extract the retry delay from a Gemini error."""

        message = str(error)

        patterns = [
            r"Please retry in\s+([\d.]+)s",
            r"""['"]retryDelay['"]\s*:\s*['"]([\d.]+)s"""
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                message,
                flags=re.IGNORECASE
            )

            if match:
                return float(match.group(1))

        return None

    def calculate_retry_delay(self, error, attempt):
        """Determine the wait before the next attempt."""

        backoff = (
            self.initial_backoff * (2 ** attempt)
        )

        server_delay = self.extract_retry_delay(error)

        if error.code == 429:

            # Use a conservative fallback when Gemini
            # does not provide a retry delay.
            if server_delay is None:
                server_delay = 60.0

            return max(
                backoff,
                server_delay + 1.0
            )

        return max(
            backoff,
            server_delay or 0.0
        )

    def predict(
        self,
        image: Image.Image,
        prompt: str
    ) -> InferenceResult:

        total_start = time.perf_counter()

        for attempt in range(self.max_retries + 1):

            self.wait_for_rate_limit()

            self.last_request_time = time.monotonic()

            start_time = time.perf_counter()

            try:

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[image, prompt]
                )

                latency = (
                    time.perf_counter() - start_time
                )

                usage = getattr(
                    response,
                    "usage_metadata",
                    None
                )

                return InferenceResult(
                    model=self.model,
                    raw_response=response.text or "",
                    latency_sec=latency,

                    input_tokens=getattr(
                        usage,
                        "prompt_token_count",
                        None
                    ),

                    output_tokens=getattr(
                        usage,
                        "candidates_token_count",
                        None
                    ),

                    thinking_tokens=getattr(
                        usage,
                        "thoughts_token_count",
                        None
                    ),

                    total_tokens=getattr(
                        usage,
                        "total_token_count",
                        None
                    ),

                    model_config={
                        **self.model_config,
                        "api_attempts": attempt + 1,
                        "retry_count": attempt,
                        "total_inference_sec": (
                            time.perf_counter() - total_start
                        )
                    }
                )

            except errors.APIError as error:

                retryable = error.code in {
                    429,
                    500,
                    502,
                    503,
                    504
                }

                if not retryable:
                    raise

                if attempt >= self.max_retries:
                    raise

                delay = self.calculate_retry_delay(
                    error,
                    attempt
                )

                if delay > 300:
                    print(
                        f"  API requires a {delay:.1f}s wait. "
                        "Stopping inference. Resume later.",
                        flush=True
                    )

                    raise

                print(
                    f"  API error {error.code} | "
                    f"Retry {attempt + 1}/"
                    f"{self.max_retries} | "
                    f"Waiting {delay:.1f}s",
                    flush=True
                )

                time.sleep(delay)
