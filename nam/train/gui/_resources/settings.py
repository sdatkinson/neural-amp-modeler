# File: settings.py
# Created Date: Tuesday May 14th 2024
# Author: Steven Atkinson (steven@atkinson.mn)

import json
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Optional

_THIS_DIR = Path(__file__).parent.resolve()
_SETTINGS_JSON_PATH = Path(_THIS_DIR, "settings.json")
_LAST_PATHS_KEY = "last_paths"
_TRAINER_DEFAULTS_KEY = "trainer_defaults"
_UPDATE_KEY = "update"
_NEWEST_AVAILABLE_VERSION_KEY = "newest_available_version"
_NEVER_SHOW_AGAIN_KEY = "never_show_again"


class PathKey(Enum):
    INPUT_FILE = "input_file"
    OUTPUT_FILE = "output_file"
    TRAINING_DESTINATION = "training_destination"


def get_last_path(
    path_key: PathKey, *, settings_path: Path = _SETTINGS_JSON_PATH
) -> Optional[Path]:
    s = _get_settings(settings_path) or {}
    if _LAST_PATHS_KEY not in s:
        return None
    last_path = s[_LAST_PATHS_KEY].get(path_key.value)
    if last_path is None:
        return None
    assert isinstance(last_path, str)
    return Path(last_path)


def set_last_path(
    path_key: PathKey, path: Path, *, settings_path: Path = _SETTINGS_JSON_PATH
):
    s = _get_settings(settings_path)
    if s is None:
        return
    if _LAST_PATHS_KEY not in s:
        s[_LAST_PATHS_KEY] = {}
    s[_LAST_PATHS_KEY][path_key.value] = str(path)
    _write_settings(s, settings_path=settings_path)


@dataclass(frozen=True)
class TrainerDefaults:
    input_audio: Optional[str] = None
    train_destination: Optional[str] = None
    modeled_by: Optional[str] = None
    reamp_send_level: Optional[float] = None
    reamp_return_level: Optional[float] = None
    silent_run: bool = False
    save_esr_plot: bool = True
    epochs: Optional[int] = None
    reamp_latency: Optional[int] = None
    threshold_esr: Optional[float] = None


def get_trainer_defaults(*, settings_path: Path = _SETTINGS_JSON_PATH) -> TrainerDefaults:
    """Read valid startup defaults from the trainer's editable settings file."""
    settings = _get_settings(settings_path) or {}
    defaults = settings.get(_TRAINER_DEFAULTS_KEY)
    if not isinstance(defaults, dict):
        return TrainerDefaults()

    def existing_path(key, exists):
        value = defaults.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            path = settings_path.parent / Path(value).expanduser()
            return str(path.absolute()) if exists(path) else None
        except (OSError, RuntimeError, ValueError):
            return None

    def boolean(key, fallback):
        value = defaults.get(key)
        return value if isinstance(value, bool) else fallback

    def number(key):
        value = defaults.get(key)
        if type(value) not in (int, float):
            return None
        try:
            value = float(value)
        except OverflowError:
            return None
        return value if isfinite(value) else None

    modeled_by = defaults.get("modeled_by")
    epochs = defaults.get("epochs")
    latency = defaults.get("reamp_latency")
    threshold = number("threshold_esr")
    return TrainerDefaults(
        input_audio=existing_path("input_audio", Path.is_file),
        train_destination=existing_path("train_destination", Path.is_dir),
        modeled_by=(modeled_by.strip() or None) if isinstance(modeled_by, str) else None,
        reamp_send_level=number("reamp_send_level"),
        reamp_return_level=number("reamp_return_level"),
        silent_run=boolean("silent_run", False),
        save_esr_plot=boolean("save_esr_plot", True),
        epochs=epochs if type(epochs) is int and epochs > 0 else None,
        reamp_latency=latency if type(latency) is int else None,
        threshold_esr=threshold if threshold is not None and threshold >= 0 else None,
    )


def get_update_settings(*, settings_path: Path = _SETTINGS_JSON_PATH) -> dict:
    """
    Return update-related settings: newest_available_version (str or None),
    never_show_again (bool).
    """
    s = _get_settings(settings_path) or {}
    update = s.get(_UPDATE_KEY) or {}
    return {
        _NEWEST_AVAILABLE_VERSION_KEY: update.get(_NEWEST_AVAILABLE_VERSION_KEY),
        _NEVER_SHOW_AGAIN_KEY: bool(update.get(_NEVER_SHOW_AGAIN_KEY, False)),
    }


def set_update_settings(
    newest_available_version: Optional[str] = None,
    never_show_again: Optional[bool] = None,
    *,
    settings_path: Path = _SETTINGS_JSON_PATH,
):
    """
    Update one or more update settings. Pass None for a key to leave it unchanged.
    """
    s = _get_settings(settings_path)
    if s is None:
        return
    if _UPDATE_KEY not in s:
        s[_UPDATE_KEY] = {}
    if newest_available_version is not None:
        s[_UPDATE_KEY][_NEWEST_AVAILABLE_VERSION_KEY] = newest_available_version
    if never_show_again is not None:
        s[_UPDATE_KEY][_NEVER_SHOW_AGAIN_KEY] = never_show_again
    _write_settings(s, settings_path=settings_path)


def _get_settings(settings_path: Path = _SETTINGS_JSON_PATH) -> Optional[dict]:
    """Return an empty dict for a missing file and None for an unreadable file."""
    try:
        with settings_path.open(encoding="utf-8") as fp:
            settings = json.load(fp)
        if not isinstance(settings, dict):
            raise ValueError("Expected a JSON object")
        return settings
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        print(f"Could not read NAM settings at {settings_path}: {error}")
        return None


class _WriteSettings(object):
    def __init__(self):
        self._oserror = False

    def __call__(self, *args, **kwargs):
        if self._oserror:
            return
        # Try-catch for Issue 448
        try:
            return _write_settings_unsafe(*args, **kwargs)
        except OSError as e:
            if "Read-only filesystem" in str(e):
                print(
                    "Failed to write settings--NAM appears to be installed to a "
                    "read-only filesystem. This is discouraged; consider installing to "
                    "a location with user-level access."
                )
                self._oserror = True
            else:
                raise e


_write_settings = _WriteSettings()


def _write_settings_unsafe(obj: dict, settings_path: Path = _SETTINGS_JSON_PATH):
    with open(settings_path, "w") as fp:
        json.dump(obj, fp, indent=4)
