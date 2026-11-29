from pathlib import Path


PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"

PROMPT_FILES = {
    "P1": "p1_basic.txt",
    "P2": "p2_structured_pixel.txt",
    "P3": "p3_normalized_geometry.txt",
    "P4": "p4_normalized_contacts.txt"
}


def load_prompt(prompt_id, image_width, image_height):

    prompt_id = prompt_id.upper()

    if prompt_id not in PROMPT_FILES:
        raise ValueError(
            f"Unknown prompt strategy: {prompt_id}"
        )

    path = PROMPT_DIR / PROMPT_FILES[prompt_id]

    prompt = path.read_text(encoding="utf-8")

    prompt = prompt.replace(
        "{image_width}", str(image_width)
    )

    prompt = prompt.replace(
        "{image_height}", str(image_height)
    )

    return prompt
