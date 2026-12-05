
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from src.models.gemini import GeminiVLM


def main():

    image_path = Path(
        "data/cornell/04/pcd0401r.png"
    )

    assert image_path.exists(), (
        f"Image not found: {image_path}"
    )

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    prompt = (
        "Identify the object in this image. "
        "Return only the object name."
    )

    model = GeminiVLM()

    print("Running inference metadata test...")
    print(f"Model: {model.model}")
    print(f"Image: {image_path}")
    print(f"Image dimensions: {image.size}")

    result = model.predict(image, prompt)

    print("\nInference result:")

    print(
        json.dumps(
            asdict(result),
            indent=4
        )
    )

    assert result.model == model.model
    assert result.raw_response.strip()
    assert result.latency_sec > 0

    token_fields = [
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "total_tokens"
    ]

    for field in token_fields:

        value = getattr(result, field)

        assert value is None or (
            type(value) is int and value >= 0
        ), f"Invalid token count: {field}"

    if all(
        getattr(result, field) is None
        for field in token_fields
    ):
        print(
            "\nWarning: No token metadata available."
        )

    print("\nAll inference metadata tests passed.")


if __name__ == "__main__":
    main()
