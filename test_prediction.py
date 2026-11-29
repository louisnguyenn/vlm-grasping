import json

from src.prediction import standardize_prediction

responses = {
    "P2": {
        "object": "remote control",
        "grasp": {
            "x": 442,
            "y": 306,
            "angle_deg": 3,
            "width_px": 65,
            "height_px": 30
        }
    },

    "P3": {
        "object": "remote control",
        "grasp": {
            "x_norm": 442,
            "y_norm": 638,
            "angle_deg": 3,
            "width_norm": 70,
            "height_norm": 40
        }
    },

    "P4": {
        "object": "remote control",
        "grasp": {
            "center": {
                "x": 440,
                "y": 638
            },
            "contact_1": {
                "x": 409,
                "y": 638
            },
            "contact_2": {
                "x": 471,
                "y": 638
            }
        }
    }
}


for prompt_id, response in responses.items():

    result = standardize_prediction(
        raw_response=json.dumps(response),
        prompt_id=prompt_id,
        image_width=640,
        image_height=480
    )

    print(f"\n{prompt_id} standardized prediction:")

    print(json.dumps(result, indent=4))

    if prompt_id == "P3":
        assert abs(result["grasp"]["x"] - 282.88) < 1e-6
        assert abs(result["grasp"]["width_px"] - 44.8) < 1e-6

    if prompt_id == "P4":
        assert abs(result["grasp"]["x"] - 281.6) < 1e-6
        assert abs(result["grasp"]["width_px"] - 39.68) < 1e-6
        assert abs(result["center_error_px"]) < 1e-6

print("\nAll prediction tests passed.")
