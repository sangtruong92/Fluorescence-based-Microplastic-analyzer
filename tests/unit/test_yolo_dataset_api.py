import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import storage
from api.routers import generate
from src.analysis.benchmark_batch import load_benchmark_images

PARAMS = {"num_particles": 3, "image_width": 320, "image_height": 240}


class YoloDatasetApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        app = FastAPI()
        app.include_router(generate.router)
        self.client = TestClient(app)

    def _export(self, **body):
        started = self.client.post("/api/generate/yolo-dataset", json={
            "train_images": 2, "val_images": 1, "test_images": 2, "params": PARAMS, **body,
        })
        self.assertEqual(started.status_code, 202, started.text)
        # The test client runs background tasks before it returns.
        return self.client.get(f"/api/generate/yolo-dataset/{started.json()['job_id']}").json()

    def test_dataset_in_a_folder_with_accents_can_be_benchmarked(self):
        target = self.root / "Vi nhựa đề tài"
        target.mkdir()
        job = self._export(output_dir=str(target))
        self.assertEqual(job["status"], "done", job["error"])
        self.assertEqual(job["result"]["exported"], {"train": 2, "val": 1, "test": 2})

        dataset = Path(job["result"]["output_dir"])
        self.assertEqual(dataset.parent.resolve(), target.resolve())
        self.assertEqual(len(list(dataset.glob("images/*/*.png"))), 5)
        self.assertEqual(len(list(dataset.glob("labels/*/*.txt"))), 5)
        config = yaml.safe_load((dataset / "microplastic.yaml").read_text(encoding="utf-8"))
        self.assertTrue(Path(config["train"]).is_dir())

        images = load_benchmark_images(dataset)
        self.assertEqual([image["ground_truth"] for image in images], [3, 3])

    def test_default_folder(self):
        with mock.patch.object(storage, "DATASETS_DIR", self.root / "data"):
            job = self._export()
        self.assertEqual(Path(job["result"]["output_dir"]).parent.resolve(), (self.root / "data").resolve())

    def test_unusable_targets_are_rejected(self):
        for body in ({"output_dir": str(self.root / "missing")}, {"output_dir": "relative"}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/api/generate/yolo-dataset", json=body).status_code, 400)
        response = self.client.post("/api/generate/yolo-dataset", json={"dataset_name": "../outside"})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
