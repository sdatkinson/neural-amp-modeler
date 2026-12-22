# File: test_gui.py
# Created Date: Friday May 24th 2024
# Author: Steven Atkinson (steven@atkinson.mn)

import inspect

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


def test_validate_all_data_explains_unknown_latency_once(mocker):
    """
    Such files come back without data checks or datasets. A big batch of them mustn't
    make the dialog taller than the screen.
    """
    core = gui._core
    metadata = gui._metadata

    def unknown_latency(length_passed=True):
        return core.DataValidationOutput(
            passed=False,
            passed_critical=False,
            sample_rate=core._SampleRateValidation(
                passed=True, input=48000, output=48000
            ),
            length=core._LengthValidation(
                passed=length_passed, delta_seconds=0.0 if length_passed else 2.0
            ),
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

    bad = [f"bad_{i:02d}.wav" for i in range(12)]
    outputs = {name: unknown_latency() for name in bad}
    outputs["long.wav"] = unknown_latency(length_passed=False)
    outputs["good.wav"] = mocker.Mock(passed=True, passed_critical=True)
    mocker.patch.object(
        core, "validate_input", return_value=core.DataInputValidation(passed=True)
    )
    mocker.patch.object(
        core, "validate_data", side_effect=lambda _, path, __: outputs[path]
    )
    window = mocker.Mock()
    window.advanced_options.latency = None

    assert not gui.GUI._validate_all_data(window, "input.wav", list(outputs))

    msg = window._wait_while_func.call_args.kwargs["msg"]
    assert all(msg.count(name) == 1 for name in bad)
    assert msg.count('"Reamp latency"') == 1
    # One latency would apply to the whole batch, so don't suggest setting it here
    assert "train it on its own" in msg
    assert len(msg.splitlines()) < 30
    # Its other problem is still reported, above the shared explanation
    assert msg.count("long.wav") == 2
    assert msg.index("too different in length") < msg.index("No calibration blips")
    assert "good.wav" not in msg
    assert "cannot ignore" in msg
    window._train2.assert_not_called()


def test_get_current_version():
    """
    Make sure this at least runs!
    See #516
    """
    v = gui._get_current_version()


def test_gui_does_not_depend_on_core_architecture():
    source = inspect.getsource(gui)
    assert "_core.Architecture" not in source


if __name__ == "__main__":
    pytest.main()
