
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from PIL import Image


@dataclass
class InferenceResult:
    model: str
    raw_response: str
    latency_sec: float

    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None

    model_config: dict = field(default_factory=dict)


class BaseVLM(ABC):

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        prompt: str
    ) -> InferenceResult:

        pass
