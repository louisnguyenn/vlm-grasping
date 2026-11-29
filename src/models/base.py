from abc import ABC, abstractmethod
from dataclasses import dataclass
from PIL import Image


@dataclass
class InferenceResult:
    model: str
    raw_response: str
    latency_sec: float


class BaseVLM(ABC):

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        prompt: str
    ) -> InferenceResult:
        pass
    