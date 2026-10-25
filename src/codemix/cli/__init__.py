"""`codemix` command-line entry point (`codemix = "codemix.cli:app"`).

The app and its command table are in `app.py`; each `*_cmds` module holds one area's
commands. Importing `app` here rebinds `codemix.cli.app` from the submodule to the Typer app.
"""

from codemix.cli.app import app

__all__ = ["app"]
