import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "raspberry_pi"))

from camera_controls import active_controls, clean_saved, clean_value, describe_controls  # noqa: E402
from camera_server import CameraService  # noqa: E402

CONTROLS = {
    "AeEnable": (False, True, None),
    "AwbEnable": (False, True, None),
    "ExposureTime": (100, 1_000_000, None),
    "AnalogueGain": (1.0, 22.0, 1.0),
    "Brightness": (-1.0, 1.0, 0.0),
    "Contrast": ([1, 2], [3, 4], 1.0),   # some drivers report lists
}


class FakePicamera2:
    """Behaves like Picamera2 where it matters: a mode change resets the controls."""

    camera_controls = CONTROLS
    camera_properties = {"Model": "imx500"}
    sensor_resolution = (4056, 3040)

    def __init__(self):
        self.active = {}
        self.still_controls = None
        self.fail_capture = False
        self.closed = False

    def create_preview_configuration(self, main, controls):
        return {"kind": "preview", "main": main, "controls": dict(controls)}

    def create_still_configuration(self, main, controls):
        return {"kind": "still", "main": main, "controls": dict(controls)}

    def configure(self, configuration):
        self.active = dict(configuration["controls"])
        self.mode = configuration["kind"]

    switch_mode = configure

    def set_controls(self, controls):
        self.active.update(controls)

    def capture_metadata(self):
        return {"ExposureTime": 8_000, "AnalogueGain": 2.0}

    def capture_file(self, output, format):
        output.write(b"preview")

    def switch_mode_and_capture_file(self, configuration, output, format):
        self.configure(configuration)
        if self.fail_capture:
            raise RuntimeError("capture failed")
        self.still_controls = dict(self.active)
        self.still_size = configuration["main"]["size"]
        output.write(b"still")

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        self.closed = True


class CameraControlTests(unittest.TestCase):
    def test_only_usable_controls_are_described(self):
        names = [item["name"] for item in describe_controls(CONTROLS, {})]
        self.assertEqual(names, ["AeEnable", "AwbEnable", "ExposureTime", "AnalogueGain", "Brightness"])

    def test_values_are_limited_to_the_camera_range(self):
        self.assertEqual(clean_value(CONTROLS, "ExposureTime", 5), 100)
        self.assertEqual(clean_value(CONTROLS, "Brightness", 9), 1.0)

    def test_invalid_values_are_rejected(self):
        for name, value in (("ExposureTime", float("nan")), ("AeEnable", 1), ("Contrast", 1.0), ("Other", 1)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                clean_value(CONTROLS, name, value)

    def test_unusable_saved_settings_are_dropped(self):
        self.assertEqual(clean_saved(CONTROLS, {"Brightness": 0.5, "LensPosition": 2}), {"Brightness": 0.5})
        self.assertEqual(clean_saved(CONTROLS, ["not a mapping"]), {})

    def test_manual_exposure_is_not_sent_during_auto_exposure(self):
        self.assertEqual(active_controls({"AeEnable": True, "ExposureTime": 500}), {"AeEnable": True})


class CameraServiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = Path(folder.name) / "settings.json"
        self.camera = FakePicamera2()
        self.service = CameraService(lambda: self.camera, self.settings)

    def test_picture_uses_full_resolution_and_chosen_settings(self):
        self.service.start()
        self.service.set_control("AeEnable", False)
        self.service.set_control("ExposureTime", 20_000)
        self.assertEqual(self.service.capture(), b"still")
        self.assertEqual(self.camera.still_size, (4056, 3040))
        self.assertEqual(self.camera.still_controls, {"AeEnable": False, "ExposureTime": 20_000, "AnalogueGain": 2.0})
        self.assertEqual(self.camera.mode, "preview")
        self.assertEqual(self.camera.active["ExposureTime"], 20_000)

    def test_manual_exposure_starts_from_the_automatic_value(self):
        self.service.start()
        values = {item["name"]: item["value"] for item in self.service.set_control("AeEnable", False)}
        self.assertEqual((values["ExposureTime"], values["AnalogueGain"]), (8_000, 2.0))

    def test_preview_returns_after_a_failed_picture(self):
        self.service.start()
        self.camera.fail_capture = True
        with self.assertRaises(RuntimeError):
            self.service.capture()
        self.assertEqual(self.camera.mode, "preview")

    def test_settings_survive_a_restart(self):
        self.service.start()
        self.service.set_control("Brightness", 0.25)
        self.assertEqual(json.loads(self.settings.read_text(encoding="utf-8")), {"Brightness": 0.25})
        second = CameraService(FakePicamera2, self.settings)
        second.start()
        values = {item["name"]: item["value"] for item in second.controls()}
        self.assertEqual(values["Brightness"], 0.25)

    def test_missing_camera_is_reported(self):
        def no_camera():
            raise RuntimeError("no cameras available")

        service = CameraService(no_camera, self.settings)
        service.start()
        self.assertFalse(service.ready)
        with self.assertRaisesRegex(RuntimeError, "no cameras available"):
            service.capture()


if __name__ == "__main__":
    unittest.main()
