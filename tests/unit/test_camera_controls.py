import unittest

from src.gui.main_window import (
    _apply_automatic_shutter_speed,
    _apply_manual_shutter_speed,
    _camera_numeric_values,
    _camera_supports_exposure_mode,
    _configure_exposure_compensation_control,
    _manual_shutter_seconds,
    _normalize_camera_shutter_speeds,
)


class CameraControlValueTests(unittest.TestCase):
    def test_numeric_camera_options_ignore_compound_values(self):
        self.assertEqual(
            _camera_numeric_values([[100, 200], 400, None, 800], integer=True),
            [400, 800],
        )

    def test_non_numeric_camera_default_can_fall_back_to_supported_bound(self):
        self.assertEqual(_camera_numeric_values([[1, 2]], integer=True), [])

    def test_numeric_camera_options_reject_non_finite_values(self):
        self.assertEqual(
            _camera_numeric_values([1.5, float("inf"), float("nan")]),
            [1.5],
        )

    def test_qt_camera_list_and_continuous_flag_are_unpacked(self):
        qt_values = (
            [
                8192.0,
                4096.0,
                2048.0,
                1024.0,
                512.0,
                256.0,
                128.0,
                64.0,
                32.0,
                16.0,
                8.0,
                4.0,
                2.0,
            ],
            False,
        )
        speeds = _normalize_camera_shutter_speeds(qt_values)

        self.assertAlmostEqual(speeds[0], 1 / 8192)
        self.assertEqual(speeds[-1], 0.5)
        self.assertEqual(len(speeds), 13)
        self.assertEqual(
            _normalize_camera_shutter_speeds((qt_values[0], None)),
            speeds,
        )

    def test_typed_discrete_shutter_time_snaps_to_supported_seconds(self):
        speeds = [1 / 1000, 1 / 500, 1 / 250]

        self.assertEqual(
            _manual_shutter_seconds(1_800, speeds, continuous=False),
            1 / 500,
        )
        self.assertEqual(
            _manual_shutter_seconds(10, speeds, continuous=False),
            1 / 1000,
        )

    def test_typed_continuous_shutter_time_is_clamped_to_camera_range(self):
        speeds = [0.001, 0.1]

        self.assertEqual(
            _manual_shutter_seconds(20_000, speeds, continuous=True),
            0.02,
        )
        self.assertEqual(
            _manual_shutter_seconds(500_000, speeds, continuous=True),
            0.1,
        )

    def test_shutter_speed_switches_to_manual_exposure_before_applying(self):
        class FakeExposure:
            def __init__(self):
                self.calls = []

            def setExposureMode(self, mode):
                self.calls.append(("mode", mode))

            def setManualShutterSpeed(self, speed):
                self.calls.append(("manual_shutter", speed))

        exposure = FakeExposure()
        _apply_manual_shutter_speed(exposure, 0.012, manual_mode=1)

        self.assertEqual(
            exposure.calls,
            [
                ("mode", 1),
                ("manual_shutter", 0.012),
            ],
        )

    def test_automatic_exposure_uses_qt_no_argument_api(self):
        class FakeExposure:
            def __init__(self):
                self.calls = []

            def setExposureMode(self, mode):
                self.calls.append(("mode", mode))

            def setAutoShutterSpeed(self):
                self.calls.append(("auto_shutter",))

        exposure = FakeExposure()
        _apply_automatic_shutter_speed(exposure, automatic_mode=0)

        self.assertEqual(
            exposure.calls,
            [("mode", 0), ("auto_shutter",)],
        )

    def test_camera_exposure_capability_is_taken_from_qt_support_report(self):
        class FakeExposure:
            def isExposureModeSupported(self, mode):
                return mode == 1

        exposure = FakeExposure()

        self.assertTrue(_camera_supports_exposure_mode(exposure, 1))
        self.assertFalse(_camera_supports_exposure_mode(exposure, 0))

    def test_exposure_compensation_includes_minus_eight_ev(self):
        class FakeSpinBox:
            def __init__(self):
                self.range = None
                self.step = None

            def setRange(self, minimum, maximum):
                self.range = (minimum, maximum)

            def setSingleStep(self, step):
                self.step = step

        control = FakeSpinBox()
        _configure_exposure_compensation_control(control)

        self.assertEqual(control.range, (-8.0, 4.0))
        self.assertEqual(control.step, 0.25)


if __name__ == "__main__":
    unittest.main()
