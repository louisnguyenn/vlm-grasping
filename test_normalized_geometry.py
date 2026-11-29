import os
import time
import json

from src.parser import parse_response
from google import genai
from dotenv import load_dotenv
from PIL import Image

from src.dataset import CornellDataset


load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

model = os.environ["GEMINI_MODEL"]

dataset = CornellDataset("data/cornell")

sample = dataset[0]

image = Image.open(
    sample["image_path"]
).convert("RGB")

prompt = """
You are a robotic grasp planning system.

Analyze the provided RGB image and predict
one stable top-down parallel-jaw grasp.

Coordinate conventions:
- Use normalized coordinates from 0 to 1000.
- Origin is the top-left corner.
- Positive x points right.
- Positive y points down.
- The bottom-right image boundary is (1000, 1000).
- Do not convert coordinates into pixels.
- Angle is measured clockwise from the positive
  x-axis to the gripper closing axis.
- Angle must be between -90 and 90 degrees.
- Width is the distance between opposing jaws,
  expressed in units of 1/1000 of the image width.
- Height is the length of the jaw contact region,
  expressed in units of 1/1000 of the image width.

Return one numerical value for each parameter.
Do not return ranges.

Return only a JSON object in this format:

{
    "object": "object name",
    "grasp": {
        "x_norm": 0.0,
        "y_norm": 0.0,
        "angle_deg": 0.0,
        "width_norm": 0.0,
        "height_norm": 0.0
    },
    "reasoning": "brief grasp justification"
}

The numerical values above are placeholders.
Determine the actual values from the image.
"""

print(f"Model: {model}")
print(f"Image ID: {sample['image_id']}")
print(f"Image path: {sample['image_path']}")
print(f"Image dimensions: {image.size}")

start_time = time.perf_counter()

response = client.models.generate_content(
    model=model,
    contents=[image, prompt]
)

elapsed_time = time.perf_counter() - start_time

print("\nModel response:")
print(response.text)

print(f"\nRequest latency: {elapsed_time:.2f} seconds")

prediction = parse_response(response.text)

grasp = prediction["grasp"]

converted_grasp = {
    "x": grasp["x_norm"] / 1000 * image.width,
    "y": grasp["y_norm"] / 1000 * image.height,
    "angle_deg": grasp["angle_deg"],
    "width_px": (
        grasp["width_norm"] / 1000 * image.width
    ),
    "height_px": (
        grasp["height_norm"] / 1000 * image.width
    )
}

print("\nConverted grasp:")
print(json.dumps(converted_grasp, indent=4))
