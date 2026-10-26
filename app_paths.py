"""Keep packaged game data outside the application bundle."""
import os
from pathlib import Path
import sys


def data_directory(source_file):
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        directory = base / "AlphaGoStyleGomoku"
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    return Path(source_file).resolve().parent
