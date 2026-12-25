import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.analysis.benchmark_batch import load_benchmark_images

GROUND_TRUTH = "Total Particles: 1\n\nParticle 1:\n  Shape: Fiber\n  Color: Yellow\n{box}  Area: 72.00 px2\n"


class BenchmarkLoadingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _image(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.zeros((100, 200, 3), dtype=np.uint8))

    def _text(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_yolo_dataset_uses_test_split_and_label_boxes(self):
        self._image("images/train/a.png")
        self._image("images/test/b.png")
        self._text("ground_truth/test/b_groundtruth.txt", GROUND_TRUTH.format(box=""))
        self._text("labels/test/b.txt", "1 0.5 0.5 0.1 0.2\n")
        self._text("microplastic.yaml", "names: [Microbead/Pellet, Fiber/Filament, Irregular]\n")

        images = load_benchmark_images(self.root)

        self.assertEqual([image["name"] for image in images], ["b"])
        self.assertIsNone(images[0]["ground_truth_error"])
        np.testing.assert_allclose(images[0]["ground_truth_data"][0]["bbox_xywh"], [90, 40, 20, 20])

    def test_plain_folder_with_neighbouring_ground_truth(self):
        self._image("a.jpg")
        self._text("a_groundtruth.txt", GROUND_TRUTH.format(box="  Bounding Box: (10, 20, 30, 40)\n"))
        images = load_benchmark_images(self.root)
        self.assertEqual(images[0]["ground_truth"], 1)

    def test_missing_ground_truth_is_recorded(self):
        self._image("a.png")
        images = load_benchmark_images(self.root)
        self.assertEqual(images[0]["ground_truth_error"], "ground-truth file was not found")


if __name__ == "__main__":
    unittest.main()
