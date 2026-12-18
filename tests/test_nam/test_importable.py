# File: test_importable.py
# Created Date: Sunday December 12th 2021
# Author: Steven Atkinson (steven@atkinson.mn)

import subprocess
import sys

import pytest


def test_importable():
    import nam  # noqa F401


def test_importable_without_tkinter():
    """
    Headless environments (e.g. cloud training images) may not have tkinter. Everything
    except the GUI trainer should still work there.
    """
    code = "\n".join(
        [
            "import sys",
            "sys.modules['tkinter'] = None  # Makes `import tkinter` raise ImportError",
            "import nam",
            "import nam.cli",
            "import nam.train.core",
            "import nam.train.full",
            "nam.train.core._nasty_checks_modal()  # Falls back to printing",
        ]
    )
    subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    pytest.main()
