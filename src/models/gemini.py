import os
import time

from google import genai
from dotenv import load_dotenv
from PIL import Image

from src.models.base import BaseVLM, InferenceResult


class GeminiVLM(BaseVLM):

    def __init__(self, model=None):
        load_dotenv()

        self.model = model or os.environ["GEMINI_MODEL"]

        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"]
        )

        self.model_config = {}

    def predict(
        self,
        image: Image.Image,
        prompt: str
    ) -> InferenceResult:

        start_time = time.perf_counter()

        response = self.client.models.generate_content(
            model=self.model,
            contents=[image, prompt]
        )

        latency = time.perf_counter() - start_time

        usage = getattr(response, "usage_metadata", None) # retrieve usage metadata

        return InferenceResult(
            model=self.model,
            raw_response=response.text or "",
            latency_sec=latency,

            input_tokens=getattr(
                usage, "prompt_token_count", None
            ),

            output_tokens=getattr(
                usage, "candidates_token_count", None
            ),

            thinking_tokens=getattr(
                usage, "thoughts_token_count", None
            ),

            total_tokens=getattr(
                usage, "total_token_count", None
            ),

            model_config=self.model_config.copy()
        )
