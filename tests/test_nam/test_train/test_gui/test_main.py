# File: test_gui.py
# Created Date: Friday May 24th 2024
# Author: Steven Atkinson (steven@atkinson.mn)

import inspect
from types import SimpleNamespace

import pytest

tk = pytest.importorskip("tkinter")

from nam.train import gui  # noqa E402

# class TestPathButton(object):
#     def test_system_text_color(self):
#         """
#         Issue 428
#         """
#         top_level = tk.Toplevel()
#         label = tk.Label(master=top_level, text="My text", fg=gui._SYSTEM_TEXT_COLOR)
#         label.pack()


def test_get_current_version():
    """
    Make sure this at least runs!
    See #516
    """
    v = gui._get_current_version()


def test_gui_does_not_depend_on_core_architecture():
    source = inspect.getsource(gui)
    assert "_core.Architecture" not in source


def test_validate_all_data_reports_a_file_without_a_latency(mocker):
    """
    Such a file comes back without data checks or datasets
    """
    core = gui._core
    metadata = gui._metadata
    bad = core.DataValidationOutput(
        passed=False,
        passed_critical=False,
        sample_rate=core._SampleRateValidation(passed=True, input=48000, output=48000),
        length=core._LengthValidation(passed=True, delta_seconds=0.0),
        input_version="3.0.0",
        latency=metadata.Latency(
            manual=None,
            calibration=metadata.LatencyCalibration(
                algorithm_version=1,
                delays=[],
                safety_factor=1,
                recommended=None,
                warnings=metadata.LatencyCalibrationWarnings(
                    matches_lookahead=False,
                    disagreement_too_high=False,
                    not_detected=True,
                ),
            ),
        ),
        checks=None,
        pytorch=None,
    )
    good = SimpleNamespace(passed=True, passed_critical=True)
    mocker.patch.object(
        core, "validate_input", return_value=core.DataInputValidation(passed=True)
    )
    mocker.patch.object(core, "validate_data", side_effect=[bad, good])
    window = mocker.Mock()
    window.advanced_options.latency = None

    assert not gui.GUI._validate_all_data(window, "input.wav", ["bad.wav", "good.wav"])

    msg = window._wait_while_func.call_args.kwargs["msg"]
    assert "bad.wav" in msg
    assert "good.wav" not in msg
    assert "No response to the calibration blips" in msg
    assert "cannot ignore" in msg
    window._train2.assert_not_called()


if __name__ == "__main__":
    pytest.main()
