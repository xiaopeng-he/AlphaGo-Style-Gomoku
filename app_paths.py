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


def install_model_directory():
    """The common model installation folder for portable and source launches."""
    appdata = os.environ.get("LOCALAPPDATA")
    if appdata:
        return Path(appdata) / "AlphaGoStyleGomoku" / "models"
    return data_directory(__file__) / "models"
