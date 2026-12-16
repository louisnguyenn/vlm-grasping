from pathlib import Path

class CornellDataset:

    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)

        if not self.root_dir.is_dir():
            raise FileNotFoundError(self.root_dir)

        self.samples = []
        self.missing_annotations = []

        self._load_samples()

    def _load_samples(self):
        image_paths = sorted(
            self.root_dir.rglob("*r.png")
        )

        for image_path in image_paths:
            image_id = image_path.stem[:-1]

            annotation_path = image_path.with_name(
                f"{image_id}cpos.txt"
            )

            if not annotation_path.is_file():
                self.missing_annotations.append(image_path)
                continue

            self.samples.append({
                "image_id": image_id,
                "image_path": image_path,
                "annotation_path": annotation_path
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
class CuratedCornellDataset(CornellDataset):

    def __init__(self, root_dir):
        super().__init__(root_dir)

        self._add_object_metadata()

    def _add_object_metadata(self):

        for sample in self.samples:

            image_path = sample["image_path"]
            image_id = sample["image_id"]

            relative_path = image_path.relative_to(
                self.root_dir
            )

            if len(relative_path.parts) < 2:
                raise ValueError(
                    f"Image is not inside an object folder: "
                    f"{image_path}"
                )

            object_name = relative_path.parts[0]

            negative_annotation_path = image_path.with_name(
                f"{image_id}cneg.txt"
            )

            depth_path = image_path.with_name(
                f"{image_id}d.tiff"
            )

            sample["object_name"] = object_name

            sample["negative_annotation_path"] = (
                negative_annotation_path
                if negative_annotation_path.is_file()
                else None
            )

            sample["depth_path"] = (
                depth_path
                if depth_path.is_file()
                else None
            )

    def get_object_names(self):

        return sorted({
            sample["object_name"]
            for sample in self.samples
        })

    def get_samples_by_object(self, object_name):

        return [
            sample
            for sample in self.samples
            if sample["object_name"] == object_name
        ]

    def get_object_counts(self):

        return {
            object_name: len(
                self.get_samples_by_object(object_name)
            )
            for object_name in self.get_object_names()
        }
    