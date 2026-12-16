import argparse

from src.dataset import CuratedCornellDataset


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="data/curated"
    )

    args = parser.parse_args()

    dataset = CuratedCornellDataset(args.dataset)

    print("\nCurated Cornell Dataset")
    print("=" * 40)

    print(f"Total usable images: {len(dataset)}")

    print(
        f"Object categories: "
        f"{len(dataset.get_object_names())}"
    )

    print("\nImages per object:")

    for object_name, count in (
        dataset.get_object_counts().items()
    ):

        print(f"  {object_name}: {count}")

    print(
        f"\nMissing positive annotations: "
        f"{len(dataset.missing_annotations)}"
    )

    missing_depth = sum(
        sample["depth_path"] is None
        for sample in dataset.samples
    )

    missing_negative = sum(
        sample["negative_annotation_path"] is None
        for sample in dataset.samples
    )

    print(f"Missing depth images: {missing_depth}")

    print(
        f"Missing negative annotations: "
        f"{missing_negative}"
    )

    print("\nExample samples:")

    for object_name in dataset.get_object_names():

        sample = dataset.get_samples_by_object(
            object_name
        )[0]

        print(
            f"\n{object_name}: "
            f"{sample['image_id']}"
        )

        for key, value in sample.items():

            print(f"  {key}: {value}")


if __name__ == "__main__":

    main()
    