import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from src.dataset import (
    CornellDataset,
    CuratedCornellDataset
)


class TestCuratedCornellDataset(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.create_sample("scissors", "pcd0248")
        self.create_sample("scissors", "pcd0249")
        self.create_sample("mango", "pcd0300")
        self.create_sample("cups", "pcd0400")

    def tearDown(self):

        self.temp_dir.cleanup()

    def create_sample(self, object_name, image_id):

        object_dir = self.root / object_name

        object_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        suffixes = [
            "r.png",
            "cpos.txt",
            "cneg.txt",
            "d.tiff"
        ]

        for suffix in suffixes:

            path = object_dir / f"{image_id}{suffix}"

            path.touch()

    def test_dataset_length(self):

        dataset = CuratedCornellDataset(self.root)

        self.assertEqual(len(dataset), 4)

    def test_object_names(self):

        dataset = CuratedCornellDataset(self.root)

        self.assertEqual(
            dataset.get_object_names(),
            ["cups", "mango", "scissors"]
        )

    def test_object_counts(self):

        dataset = CuratedCornellDataset(self.root)

        self.assertEqual(
            dataset.get_object_counts(),
            {
                "cups": 1,
                "mango": 1,
                "scissors": 2
            }
        )

    def test_filter_by_object(self):

        dataset = CuratedCornellDataset(self.root)

        samples = dataset.get_samples_by_object(
            "scissors"
        )

        self.assertEqual(len(samples), 2)

        for sample in samples:

            self.assertEqual(
                sample["object_name"],
                "scissors"
            )

    def test_sample_metadata(self):

        dataset = CuratedCornellDataset(self.root)

        sample = dataset.get_samples_by_object(
            "scissors"
        )[0]

        self.assertEqual(
            sample["image_id"],
            "pcd0248"
        )

        self.assertEqual(
            sample["object_name"],
            "scissors"
        )

        self.assertTrue(
            sample["negative_annotation_path"].is_file()
        )

        self.assertTrue(
            sample["depth_path"].is_file()
        )

    def test_missing_positive_annotation(self):

        image_path = (
            self.root
            / "scissors"
            / "pcd9999r.png"
        )

        image_path.touch()

        dataset = CuratedCornellDataset(self.root)

        self.assertEqual(len(dataset), 4)

        self.assertIn(
            image_path,
            dataset.missing_annotations
        )

    def test_missing_optional_files(self):

        object_dir = self.root / "spatula"
        object_dir.mkdir()

        (object_dir / "pcd0500r.png").touch()
        (object_dir / "pcd0500cpos.txt").touch()

        dataset = CuratedCornellDataset(self.root)

        sample = dataset.get_samples_by_object(
            "spatula"
        )[0]

        self.assertIsNone(
            sample["negative_annotation_path"]
        )

        self.assertIsNone(
            sample["depth_path"]
        )

    def test_unknown_object(self):

        dataset = CuratedCornellDataset(self.root)

        self.assertEqual(
            dataset.get_samples_by_object("unknown"),
            []
        )

    def test_missing_object_folder(self):

        (self.root / "pcd9998r.png").touch()
        (self.root / "pcd9998cpos.txt").touch()

        with self.assertRaises(ValueError):

            CuratedCornellDataset(self.root)

    def test_backward_compatibility(self):

        dataset = CornellDataset(self.root)

        self.assertEqual(len(dataset), 4)

        self.assertNotIn(
            "object_name",
            dataset[0]
        )


if __name__ == "__main__":

    unittest.main()
    