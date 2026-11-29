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

        return InferenceResult(
            model=self.model,
            raw_response=response.text or "",
            latency_sec=latency
        )
    