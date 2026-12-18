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


def test_get_current_version():
    """
    Make sure this at least runs!
    See #516
    """
    v = gui._get_current_version()


def test_gui_does_not_depend_on_core_architecture():
    source = inspect.getsource(gui)
    assert "_core.Architecture" not in source


def test_configured_defaults_reach_desktop_training(mocker, tmp_path):
    defaults = gui._settings.TrainerDefaults(
        input_audio=str(tmp_path / "input.wav"),
        train_destination=str(tmp_path),
        modeled_by="Capture Maker",
        reamp_send_level=-6.5,
        reamp_return_level=0.0,
        silent_run=True,
        save_esr_plot=False,
        epochs=12,
        reamp_latency=0,
        threshold_esr=0.01,
    )
    mocker.patch.object(gui._settings, "get_trainer_defaults", return_value=defaults)
    mocker.patch.object(gui.GUI, "_show_update_modal_if_update_available")
    train = mocker.patch.object(gui._core, "train")
    try:
        trainer = gui.GUI()
    except tk.TclError as error:
        if "display" in str(error):
            pytest.skip(f"Requires a Tk display: {error}")
        raise

    try:
        trainer._root.withdraw()
        assert not trainer.user_metadata_flag
        assert trainer._widgets[gui._GUIWidgets.TRAIN]["state"] == tk.DISABLED
        metadata_dialog = gui.UserMetadataGUI(trainer._resume, trainer)
        metadata_dialog._root.destroy(pressed_ok=True)
        output_audio = str(tmp_path / "output.wav")
        trainer._widgets[gui._GUIWidgets.OUTPUT_PATH]._path = (output_audio,)
        trainer._train2()
    finally:
        trainer._root.destroy()

    train.assert_called_once()
    args, kwargs = train.call_args
    assert args == (defaults.input_audio, output_audio, defaults.train_destination)
    assert kwargs["epochs"] == 12
    assert kwargs["latency"] == 0
    assert kwargs["threshold_esr"] == 0.01
    assert kwargs["silent"] is True
    assert kwargs["save_plot"] is False
    assert kwargs["user_metadata"].modeled_by == "Capture Maker"
    assert kwargs["user_metadata"].input_level_dbu == -6.5
    assert kwargs["user_metadata"].output_level_dbu == 0.0


@pytest.mark.parametrize("contents", [None, "not a WAV file"])
def test_desktop_reports_unreadable_input(mocker, tmp_path, contents):
    input_audio = tmp_path / "input.wav"
    if contents is not None:
        input_audio.write_text(contents)
    trainer = object.__new__(gui.GUI)
    show_error = mocker.patch.object(trainer, "_wait_while_func")

    assert not trainer._validate_all_data(str(input_audio), ())
    show_error.assert_called_once()
    assert "Could not read the input audio file" in show_error.call_args.args[1]


if __name__ == "__main__":
    pytest.main()
