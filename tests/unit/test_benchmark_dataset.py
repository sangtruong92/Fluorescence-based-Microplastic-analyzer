import tempfile
import unittest
from pathlib import Path

from src.analysis.benchmark_dataset import (
    load_yolo_class_names,
    read_ground_truth_text,
    resolve_benchmark_image_folder,
)


class BenchmarkDatasetTests(unittest.TestCase):
    def test_selecting_yolo_dataset_root_uses_test_split(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory) / "dataset"
            test_images = dataset / "images" / "test"
            test_images.mkdir(parents=True)
            (test_images / "sample.png").touch()
            (dataset / "microplastic.yaml").write_text(
                "names: [Microbead/Pellet]\n", encoding="utf-8"
            )

            image_folder, is_test_split = resolve_benchmark_image_folder(dataset)

            self.assertEqual(image_folder, test_images)
            self.assertTrue(is_test_split)

    def test_top_level_folder_requires_unambiguous_dataset(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for name in ("first", "second"):
                dataset = root / name
                test_images = dataset / "images" / "test"
                test_images.mkdir(parents=True)
                (test_images / "sample.png").touch()
                (dataset / "microplastic.yaml").write_text(
                    "names: [Microbead/Pellet]\n", encoding="utf-8"
                )

            image_folder, is_test_split = resolve_benchmark_image_folder(root)

            self.assertIsNone(image_folder)
            self.assertFalse(is_test_split)

    def test_load_class_names_from_yolo_dataset_config(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Path(temporary_directory)
            (dataset / "microplastic.yaml").write_text(
                "names:\n  0: Microbead/Pellet\n  1: Fiber/Filament\n",
                encoding="utf-8",
            )

            self.assertEqual(
                load_yolo_class_names(dataset),
                ["Microbead/Pellet", "Fiber/Filament"],
            )

    def test_read_legacy_windows_encoded_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "ground_truth.txt"
            path.write_bytes("Area: 12.0 px²\n".encode("cp1252"))

            self.assertEqual(read_ground_truth_text(path), "Area: 12.0 px²\n")


if __name__ == "__main__":
    unittest.main()
