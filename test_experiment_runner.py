
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from experiments.run_experiment import (
    select_samples,
    run_trial,
    calculate_summary
)

from src.dataset import CornellDataset
from src.models.base import InferenceResult


class MockVLM:

    def __init__(self, response, fail=False):

        self.model = "mock-model"
        self.model_config = {}
        self.response = response
        self.fail = fail

    def predict(self, image, prompt):

        if self.fail:
            raise RuntimeError(
                "Simulated API failure"
            )

        return InferenceResult(
            model=self.model,
            raw_response=self.response,
            latency_sec=1.5,
            input_tokens=100,
            output_tokens=20,
            thinking_tokens=30,
            total_tokens=150
        )


def main():

    with TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        for index in range(5):

            image_id = f"pcd{index:04d}"

            image = Image.new(
                "RGB",
                (640, 480),
                "white"
            )

            image.save(
                root / f"{image_id}r.png"
            )

            (root / f"{image_id}cpos.txt").write_text(
                "100 100\n"
                "100 120\n"
                "140 120\n"
                "140 100\n"
            )

        dataset = CornellDataset(root)

        # Test reproducible sampling

        first = select_samples(
            dataset, 3, 42
        )

        second = select_samples(
            dataset, 3, 42
        )

        assert first == second
        assert len(first) == 3

        print("Reproducible sampling tests passed.")

        # Test explicit image selection

        selected = select_samples(
            dataset,
            1,
            42,
            image_ids=["pcd0002"]
        )

        assert len(selected) == 1
        assert selected[0]["image_id"] == "pcd0002"

        print("Explicit image selection tests passed.")

        sample = selected[0]

        # Test valid P4 prediction

        response = """
        {
            "object": "test object",
            "grasp": {
                "center": {"x": 500, "y": 500},
                "contact_1": {"x": 450, "y": 500},
                "contact_2": {"x": 550, "y": 500}
            },
            "reasoning": "Test grasp"
        }
        """

        model = MockVLM(response)

        successful = run_trial(
            model, sample, "P4", 1
        )

        assert successful["status"] == "success"
        assert successful["valid"] is True
        assert successful["total_tokens"] == 150
        assert successful["grasp"]["x"] == 320.0
        assert successful["grasp"]["width_px"] == 64.0

        print("Successful prediction tests passed.")

        # Test invalid prediction

        invalid = run_trial(
            MockVLM("Invalid JSON"),
            sample,
            "P4",
            1
        )

        assert invalid["status"] == "invalid_prediction"
        assert invalid["valid"] is False

        print("Invalid prediction tests passed.")

        # Test P1 response

        unstructured = run_trial(
            MockVLM("Grasp near the center."),
            sample,
            "P1",
            1
        )

        assert unstructured["status"] == "unstructured"
        assert unstructured["valid"] is None

        print("Unstructured response tests passed.")

        # Test empty response

        empty = run_trial(
            MockVLM(""),
            sample,
            "P4",
            1
        )

        assert empty["status"] == "empty_response"
        assert empty["valid"] is False

        print("Empty response tests passed.")

        # Test API failure

        failed = run_trial(
            MockVLM("", fail=True),
            sample,
            "P4",
            1
        )

        assert failed["status"] == "inference_error"
        assert failed["valid"] is None

        print("Inference error tests passed.")

        # Test summary statistics

        records = [
            successful,
            invalid,
            unstructured,
            empty,
            failed
        ]

        summary = calculate_summary(
            records,
            batch_time=10.0
        )

        assert summary["total_trials"] == 5
        assert summary["status_counts"]["success"] == 1
        assert summary["total_tokens"] == 600
        assert summary["mean_latency_sec"] == 1.5
        assert summary["token_observations"] == 4

        print("Summary statistics tests passed.")

        print("\nAll experiment runner tests passed.")


if __name__ == "__main__":
    main()
