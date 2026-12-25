import tempfile
import unittest
from pathlib import Path
from unittest import mock

from api import storage
from api.routers.camera import CameraSettings, get_settings, put_settings


class CameraSettingsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "app" / "camera_settings.json"
        patcher = mock.patch.object(storage, "CAMERA_SETTINGS_FILE", self.file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_settings_are_kept_per_camera(self):
        put_settings(CameraSettings(camera="usb:A", settings={"exposureMode": "manual", "iso": 200}))
        put_settings(CameraSettings(camera="usb:B", settings={"brightness": 0.5}))
        self.assertEqual(get_settings("usb:A")["settings"], {"exposureMode": "manual", "iso": 200})
        self.assertEqual(get_settings("usb:B")["settings"], {"brightness": 0.5})
        self.assertEqual(get_settings("usb:C")["settings"], {})

    def test_damaged_file_is_ignored(self):
        self.file.parent.mkdir()
        self.file.write_text("{broken", encoding="utf-8")
        self.assertEqual(get_settings("usb:A")["settings"], {})


if __name__ == "__main__":
    unittest.main()
