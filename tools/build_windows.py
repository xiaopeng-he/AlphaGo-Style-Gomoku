"""Build a self-contained Windows x64 folder and downloadable ZIP."""
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAME = "AlphaGoStyleGomoku"
VERSION = "3.0.0"


def main():
    if sys.platform != "win32" or platform.architecture()[0] != "64bit":
        raise SystemExit("Build on 64-bit Windows with 64-bit CPython.")
    python_license = next((p for p in (
        Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE_PYTHON.txt"
    ) if p.is_file()), None)
    if python_license is None:
        raise SystemExit("Cannot locate the CPython license in the build environment.")
    dist = ROOT / "dist"
    bundle = dist / NAME
    archive_base = dist / f"{NAME}-{VERSION}-Windows-x64"
    if bundle.exists() or Path(str(archive_base) + ".zip").exists():
        raise SystemExit("dist already contains a build. Move it aside before rebuilding.")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
        "--noupx", "--name", NAME, "--icon", str(ROOT / "assets" / "gomoku.ico"),
        "--version-file", str(ROOT / "packaging" / "windows_version.txt"),
        "--distpath", str(dist), "--workpath", str(ROOT / ".build" / "pyinstaller"),
        "--specpath", str(ROOT / ".build" / "spec"), str(ROOT / "main.py"),
    ], cwd=ROOT, check=True)
    shutil.copy2(ROOT / "LICENSE", bundle / "LICENSE.txt")
    shutil.copy2(ROOT / "packaging" / "使用说明.txt", bundle / "使用说明.txt")
    licenses = bundle / "licenses"
    licenses.mkdir()
    for package in ("numpy", "pygame"):
        distribution = importlib.metadata.distribution(package)
        for item in distribution.files or ():
            if item.name.lower().startswith(("license", "copying", "lgpl")):
                source = distribution.locate_file(item)
                if source.is_file():
                    target = licenses / package / item
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    shutil.copy2(python_license, licenses / "Python-LICENSE.txt")
    (bundle / "BUILD.txt").write_text(
        f"AlphaGo-Style Gomoku {VERSION}\nWindows x64\nPython {platform.python_version()}\n"
        + "".join(f"{p} {importlib.metadata.version(p)}\n" for p in ("numpy", "pygame", "pyinstaller")),
        encoding="utf-8")
    archive = Path(shutil.make_archive(str(archive_base), "zip", root_dir=dist, base_dir=NAME))
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    (dist / "SHA256SUMS.txt").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
    print(f"Created: {archive}\nSHA256: {checksum}")


if __name__ == "__main__":
    main()
