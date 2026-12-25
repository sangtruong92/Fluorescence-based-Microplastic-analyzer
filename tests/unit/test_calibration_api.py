import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import storage
from api.routers import calibration
from src.core.calibration import CameraCalibration


class CalibrationApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "app" / "calibration.json"
        patcher = mock.patch.object(storage, "CALIBRATION_FILE", self.file)
        patcher.start()
        self.addCleanup(patcher.stop)
        app = FastAPI()
        app.include_router(calibration.router)
        self.client = TestClient(app)

    def test_reference_object(self):
        response = self.client.post("/api/calibration", json={
            "method": "reference", "reference_size_um": 100, "measured_pixels": 50,
        })
        self.assertEqual(response.json()["um_per_pixel_x"], 2)

    def test_visible_width(self):
        response = self.client.post("/api/calibration", json={
            "method": "fov", "fov_width_mm": 2.56, "fov_height_mm": 1.44,
            "image_width_px": 1280, "image_height_px": 720,
        })
        self.assertAlmostEqual(response.json()["um_per_pixel_x"], 2)
        self.assertAlmostEqual(response.json()["um_per_pixel_y"], 2)

    def test_unusable_values_are_rejected(self):
        for field, value in (("measured_pixels", 0), ("measured_pixels", -5), ("reference_size_um", 0)):
            body = {"method": "reference", "reference_size_um": 100, "measured_pixels": 50, field: value}
            with self.subTest(field=field, value=value):
                self.assertEqual(self.client.post("/api/calibration", json=body).status_code, 422)

    def test_sizes_are_converted(self):
        response = self.client.post("/api/calibration/convert", json={
            "um_per_pixel_x": 2, "um_per_pixel_y": 2, "features": [{"area": 100, "perimeter": 40}, {}],
        })
        feature, empty = response.json()["features"]
        self.assertEqual((feature["area_um2"], feature["perimeter_um"]), (400, 80))
        self.assertAlmostEqual(feature["diameter_um"], 2 * math.sqrt(400 / math.pi))
        self.assertEqual(empty, {})

    def test_size_categories(self):
        category = CameraCalibration(1.0).get_size_category
        for diameter, name in ((0.99, "Nanoplastic"), (1, "Small"), (9.9, "Small"), (99.9, "Small"), (100, "Medium")):
            with self.subTest(diameter=diameter):
                self.assertTrue(category(diameter).startswith(name))

    def test_calibration_is_remembered_until_removed(self):
        self.assertIsNone(self.client.get("/api/calibration/saved").json()["calibration"])
        saved = {"um_per_pixel_x": 2.5, "um_per_pixel_y": 2.4, "image_width": 1280, "image_height": 720}
        self.assertEqual(self.client.put("/api/calibration/saved", json=saved).status_code, 200)
        self.assertEqual(self.client.get("/api/calibration/saved").json()["calibration"], saved)
        for _ in range(2):   # removing twice is fine
            self.assertEqual(self.client.delete("/api/calibration/saved").status_code, 200)
        self.assertIsNone(self.client.get("/api/calibration/saved").json()["calibration"])

    def test_damaged_file_counts_as_not_calibrated(self):
        self.file.parent.mkdir()
        for content in ("{broken", '{"um_per_pixel_x": 0, "um_per_pixel_y": 1}', "[]"):
            self.file.write_text(content, encoding="utf-8")
            with self.subTest(content=content):
                self.assertIsNone(self.client.get("/api/calibration/saved").json()["calibration"])


if __name__ == "__main__":
    unittest.main()
