
from src.prompts import (
    load_prompt_matrix,
    get_prompt_ids,
    get_prompt_config,
    load_prompt,
    COMMON_OUTPUT_PATH,
    PROMPT_DIR,
    PROMPT_FILES
)


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

SPOON_PROMPTS = [
    "SP01",
    "SP02",
    "SP03",
    "SP04"
]


def main():

    # Test 1: Configuration loading

    matrix = load_prompt_matrix()

    for prompt_id in SPOON_PROMPTS:
        assert prompt_id in matrix

    print("Prompt matrix loading tests passed.")

    # Test 2: Prompt discovery

    prompt_ids = get_prompt_ids()

    for prompt_id in (
        "P1", "P2", "P3", "P4",
        *SPOON_PROMPTS
    ):
        assert prompt_id in prompt_ids

    assert len(prompt_ids) == len(set(prompt_ids))

    print("Prompt discovery tests passed.")

    # Test 3: Metadata retrieval

    for prompt_id in SPOON_PROMPTS:

        config = get_prompt_config(prompt_id)

        assert config["category"] == "cumulative"

        assert config["output_format"] == "four_corners"

    assert (
        get_prompt_config("P4")["output_format"]
        == "normalized_contacts"
    )

    print("Prompt metadata tests passed.")

    # Test 4: Cumulative instruction consistency

    for index, prompt_id in enumerate(
        SPOON_PROMPTS
    ):

        current = matrix[prompt_id]["instructions"]

        assert len(current) == index + 1

        if index > 0:

            previous = matrix[
                SPOON_PROMPTS[index - 1]
            ]["instructions"]

            assert current[:-1] == previous

    print("Cumulative instruction tests passed.")

    # Test 5: Common output specification

    expected_output = (
        COMMON_OUTPUT_PATH
        .read_text(encoding="utf-8")
        .replace("{image_width}", "640")
        .replace("{image_height}", "480")
    )

    for prompt_id in SPOON_PROMPTS:

        prompt = load_prompt(
            prompt_id,
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

        assert prompt.endswith(expected_output)

        instructions = matrix[prompt_id]["instructions"]

        assert prompt.startswith(
            "\n".join(instructions) + "\n\n"
        )

    print("Common output consistency tests passed.")

    # Test 6: Image dimension substitution

    prompt = load_prompt(
        "SP01",
        1280,
        720
    )

    assert "1280 pixels wide" in prompt
    assert "720 pixels high" in prompt

    assert "{image_width}" not in prompt
    assert "{image_height}" not in prompt

    print("Image dimension substitution tests passed.")

    # Test 7: Legacy prompt compatibility

    for prompt_id, filename in PROMPT_FILES.items():

        expected = (
            (PROMPT_DIR / filename)
            .read_text(encoding="utf-8")
            .replace("{image_width}", "640")
            .replace("{image_height}", "480")
        )

        actual = load_prompt(
            prompt_id,
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

        assert actual == expected

    print("Legacy prompt compatibility tests passed.")

    # Test 8: Unknown prompt rejection

    try:

        load_prompt(
            "UNKNOWN",
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

    except ValueError:

        print("Unknown prompt rejection passed.")

    else:

        raise AssertionError(
            "Unknown prompt was accepted"
        )

    # Display generated prompts

    for prompt_id in SPOON_PROMPTS:

        print("\n" + "=" * 60)

        print(f"Generated prompt: {prompt_id}")

        print("=" * 60)

        print(
            load_prompt(
                prompt_id,
                IMAGE_WIDTH,
                IMAGE_HEIGHT
            )
        )

    print("\nAll prompt matrix tests passed.")


if __name__ == "__main__":
    main()
