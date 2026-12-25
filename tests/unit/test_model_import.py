import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from api import main, model_registry

BINARY = {"content-type": "application/octet-stream"}


class ModelImportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for target in (model_registry, main):
            patcher = mock.patch.object(target, "IMPORT_DIR", self.folder)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.registry = model_registry.ModelRegistry()
        self.registry._models = {}
        patcher = mock.patch.object(main, "registry", self.registry)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Not used as a context manager, so the startup preload does not run.
        self.client = TestClient(main.app, base_url="http://127.0.0.1")

    def send(self, filename="best.pt", headers=BINARY, yolo=None):
        yolo = yolo or mock.Mock(return_value=SimpleNamespace(task="detect"))
        with mock.patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=yolo)}):
            return self.client.post(
                "/api/models/import", params={"filename": filename}, content=b"weights", headers=headers
            )

    def test_import_stores_and_activates_model(self):
        response = self.send("my model.pt")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"active_model": "my_model"})
        self.assertEqual((self.folder / "my_model" / "best.pt").read_bytes(), b"weights")
        self.assertEqual(self.registry.active_name, "my_model")
        self.assertEqual(list(self.folder.glob("importing_*")), [])

    def test_same_filename_does_not_overwrite(self):
        self.assertEqual(self.send().json()["active_model"], "best")
        self.assertEqual(self.send().json()["active_model"], "best_2")

    def test_filename_cannot_leave_model_folder(self):
        name = self.send("../../evil.pt").json()["active_model"]
        self.assertTrue((self.folder / name / "best.pt").is_file())

    def test_unusable_files_leave_nothing_behind(self):
        unreadable = mock.Mock(side_effect=RuntimeError("bad file"))
        classifier = mock.Mock(return_value=SimpleNamespace(task="classify"))
        for yolo in (unreadable, classifier):
            self.assertEqual(self.send(yolo=yolo).status_code, 400)
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertIsNone(self.registry.active_name)

    def test_requests_a_foreign_website_could_send_are_refused(self):
        self.assertEqual(self.send(headers={"content-type": "text/plain"}).status_code, 415)
        self.assertEqual(self.send(headers={**BINARY, "host": "evil.example"}).status_code, 403)
        self.assertEqual(self.send("model.onnx").status_code, 400)


if __name__ == "__main__":
    unittest.main()
