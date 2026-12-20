import json

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROMPT_DIR = PROJECT_ROOT / "prompts"

CONFIG_DIR = PROJECT_ROOT / "configs"

MATRIX_PATH = CONFIG_DIR / "prompt_matrix.json"

COMMON_OUTPUT_PATH = PROMPT_DIR / "common_output.txt"

MULTI_GRASP_OUTPUT_PATH = (
    PROMPT_DIR / "multi_grasp_output.txt"
)

# Legacy prompting strategies
PROMPT_FILES = {
    "P1": "p1_basic.txt",
    "P2": "p2_structured_pixel.txt",
    "P3": "p3_normalized_geometry.txt",
    "P4": "p4_normalized_contacts.txt"
}

LEGACY_OUTPUT_FORMATS = {
    "P1": "unstructured",
    "P2": "pixel_geometry",
    "P3": "normalized_geometry",
    "P4": "normalized_contacts"
}

OBJECT_NAMES = {
    "cup": "cup",
    "mango": "mango",
    "scissor": "pair of scissors",
    "spatula": "spatula"
}

def normalize_object_name(object_name):
    """Convert a dataset label into natural language."""

    if not isinstance(object_name, str):
        raise ValueError("Object name must be a string")

    object_name = object_name.strip().lower()

    if not object_name:
        raise ValueError("Object name cannot be empty")

    return OBJECT_NAMES.get(
        object_name,
        object_name.replace("_", " ")
    )

def validate_grasp_count(grasp_count):
    # validate the requested number of grasps
    if type(grasp_count) is not int:
        raise ValueError(
            "Grasp count must be an integer"
        )

    if grasp_count < 1:
        raise ValueError(
            "Grasp count must be at leat 1"
        )

    return grasp_count

def load_prompt_matrix():
    """Load and validate experimental prompt configurations."""

    matrix = json.loads(
        MATRIX_PATH.read_text(encoding="utf-8")
    )

    if not isinstance(matrix, dict):
        raise ValueError("Prompt matrix must be a dictionary")

    for prompt_id, config in matrix.items():

        if prompt_id != prompt_id.upper():
            raise ValueError(
                f"Prompt ID must be uppercase: {prompt_id}"
            )

        if prompt_id in PROMPT_FILES:
            raise ValueError(
                f"Duplicate legacy prompt ID: {prompt_id}"
            )

        if not isinstance(config, dict):
            raise ValueError(
                f"Invalid configuration: {prompt_id}"
            )

        category = config.get("category")

        if not isinstance(category, str) or not category.strip():
            raise ValueError(
                f"Missing category: {prompt_id}"
            )

        instructions = config.get("instructions")

        if not isinstance(instructions, list) or not instructions:
            raise ValueError(
                f"Missing instructions: {prompt_id}"
            )

        for instruction in instructions:

            if not isinstance(instruction, str):
                raise ValueError(
                    f"Invalid instruction: {prompt_id}"
                )

            if not instruction.strip():
                raise ValueError(
                    f"Empty instruction: {prompt_id}"
                )

        if config.get("output_format") != "four_corners":
            raise ValueError(
                f"Unsupported output format: {prompt_id}"
            )

        if not any(
            "{object_name}" in instruction
            for instruction in instructions
        ):
            raise ValueError(
                f"Missing object placeholder: {prompt_id}"
            )

    return matrix

def get_prompt_ids():
    """Return all supported prompt strategies."""

    matrix = load_prompt_matrix()

    return list(PROMPT_FILES) + list(matrix)

def get_prompt_config(prompt_id):
    """Return metadata for a prompting strategy."""

    prompt_id = prompt_id.upper()

    if prompt_id in PROMPT_FILES:

        return {
            "category": "preliminary",
            "output_format": LEGACY_OUTPUT_FORMATS[prompt_id]
        }

    matrix = load_prompt_matrix()

    if prompt_id not in matrix:
        raise ValueError(
            f"Unknown prompt strategy: {prompt_id}"
        )

    return matrix[prompt_id]

def load_prompt(
    prompt_id,
    image_width,
    image_height,
    object_name=None,
    grasp_count=1
):
    """Construct a complete prompt for VLM inference."""

    prompt_id = prompt_id.upper()

    grasp_count = validate_grasp_count(
        grasp_count
    )

    if prompt_id in PROMPT_FILES:

        if grasp_count != 1:

            raise ValueError(
                "Legacy prompts only support one grasp"
            )

        path = PROMPT_DIR / PROMPT_FILES[prompt_id]

        prompt = path.read_text(encoding="utf-8")

    else:

        config = get_prompt_config(prompt_id)

        instructions = "\n".join(
            config["instructions"]
        )

        if object_name is None:

            raise ValueError(
                f"{prompt_id} requires an object name"
            )

        object_name = normalize_object_name(
            object_name
        )

        instructions = instructions.replace(
            "{object_name}",
            object_name
        )

        if grasp_count == 1:

            output_path = COMMON_OUTPUT_PATH

        else:

            instructions = instructions.replace(
                "Generate a grasp for",
                f"Generate {grasp_count} distinct grasps for",
                1
            )

            output_path = MULTI_GRASP_OUTPUT_PATH

        common_output = output_path.read_text(
            encoding="utf-8"
        )

        prompt = (
            instructions
            + "\n\n"
            + common_output
        )

    prompt = prompt.replace(
        "{image_width}", str(image_width)
    )

    prompt = prompt.replace(
        "{image_height}", str(image_height)
    )

    prompt = prompt.replace(
        "{grasp_count}", str(grasp_count)
    )

    return prompt
