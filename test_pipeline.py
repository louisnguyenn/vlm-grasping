import json

from PIL import Image

from src.dataset import CornellDataset
from src.models.gemini import GeminiVLM
from src.prompts import load_prompt
from src.prediction import standardize_prediction


dataset = CornellDataset("data/cornell")

sample = dataset[0]

image = Image.open(
    sample["image_path"]
).convert("RGB")

model = GeminiVLM()

prompt_id = "P4"

prompt = load_prompt(
    prompt_id,
    image.width,
    image.height
)

result = model.predict(image, prompt)

print(f"Model: {result.model}")
print(f"Image ID: {sample['image_id']}")
print(f"Prompt strategy: {prompt_id}")

print("\nRaw response:")
print(result.raw_response)

print(f"\nLatency: {result.latency_sec:.2f} seconds")

record = {
    "image_id": sample["image_id"],
    "image_width": image.width,
    "image_height": image.height,
    "model": result.model,
    "prompt_id": prompt_id,
    "trial": 1,
    "latency_sec": result.latency_sec
}

try:
    prediction = standardize_prediction(
        raw_response=result.raw_response,
        prompt_id=prompt_id,
        image_width=image.width,
        image_height=image.height
    )

    record.update(prediction)

    record["valid"] = True

except (ValueError, KeyError, TypeError) as error:

    record["valid"] = False
    record["error"] = str(error)
    record["grasp"] = None

print("\nStandardized prediction:")
print(json.dumps(record, indent=4))
