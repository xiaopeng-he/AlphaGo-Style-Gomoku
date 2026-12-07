"""Build a self-contained Windows x64 folder and downloadable ZIP."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAME = "AlphaGoStyleGomoku"
VERSION = "3.3.0"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models",
                        help="Light models for both rules and any exported Freestyle distilled models.")
    parser.add_argument("--with-max", action="store_true",
                        help="Include and validate freestyle-max.onnx for the highest difficulty.")
    parser.add_argument("--ort", choices=("auto", "cpu", "directml"), default="auto",
                        help="Use the ONNX Runtime already present in the build interpreter.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)
    if sys.platform != "win32" or platform.architecture()[0] != "64bit":
        raise SystemExit("Build on 64-bit Windows with 64-bit CPython.")
    python_license = next((p for p in (
        Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE_PYTHON.txt"
    ) if p.is_file()), None)
    if python_license is None:
        raise SystemExit("Cannot locate the CPython license in the build environment.")
    dist = args.output_dir.resolve()
    bundle = dist / NAME
    archive_base = dist / f"{NAME}-{VERSION}-Windows-x64"
    if bundle.exists() or Path(str(archive_base) + ".zip").exists():
        raise SystemExit("dist already contains a build. Move it aside before rebuilding.")
    try:
        import onnxruntime
    except ImportError as exc:
        raise SystemExit(f"The build interpreter could not import ONNX Runtime: {exc}") from exc
    providers = onnxruntime.get_available_providers()
    backend = args.ort
    if backend == "auto":
        backend = "directml" if "DmlExecutionProvider" in providers else "cpu"
    ort_package = "onnxruntime-directml" if backend == "directml" else "onnxruntime"
    if "CPUExecutionProvider" not in providers or (backend == "directml" and "DmlExecutionProvider" not in providers):
        raise SystemExit(f"The selected {backend} build requires its ONNX Runtime providers. Found: {providers}")
    dependencies = ["numpy", "pygame", ort_package]
    for package in (*dependencies, "pyinstaller"):
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise SystemExit(f"The build interpreter does not have distribution {package}.") from exc
    if backend == "cpu" and "DmlExecutionProvider" in providers:
        raise SystemExit("Use a CPU-only ONNX Runtime interpreter for --ort cpu.")
    model_files = []
    model_args = []
    sys.path.insert(0, str(ROOT))
    from model import DISTILLED_PROFILES, OnnxModel

    model_dir = args.models.resolve()
    for rules in ("freestyle", "renju"):
        path = model_dir / f"{rules}-light.onnx"
        if not path.is_file():
            raise SystemExit(f"Missing release weight {path}. Use --models to select the exported Light models.")
        OnnxModel(path, rules, "light", provider=backend)
        model_files.append(path)
        model_args.extend(("--add-data", f"{path}:models"))
    for slot, architecture in DISTILLED_PROFILES.items():
        path = model_dir / f"freestyle-{slot}.onnx"
        if path.is_file():
            OnnxModel(path, "freestyle", architecture, provider=backend)
            model_files.append(path)
            model_args.extend(("--add-data", f"{path}:models"))
    if args.with_max:
        path = model_dir / "freestyle-max.onnx"
        if not path.is_file():
            raise SystemExit(f"Missing Max model {path}. Choose the correct model directory.")
        OnnxModel(path, "freestyle", "max", provider=backend)
        model_files.append(path)
        model_args.extend(("--add-data", f"{path}:models"))
    model_args.extend(("--collect-binaries", "onnxruntime"))

    build_environment = os.environ.copy()
    base_prefix = Path(sys.base_prefix)
    conda_binaries = base_prefix / "Library" / "bin"
    if (base_prefix / "conda-meta").is_dir() and conda_binaries.is_dir():
        build_environment["PATH"] = os.pathsep.join((str(conda_binaries), build_environment.get("PATH", "")))
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
        "--noupx", "--name", NAME, "--icon", str(ROOT / "assets" / "gomoku.ico"),
        "--version-file", str(ROOT / "packaging" / "windows_version.txt"),
        "--distpath", str(dist), "--workpath", str(ROOT / ".build" / "pyinstaller"),
        "--specpath", str(ROOT / ".build" / "spec"), *model_args, str(ROOT / "main.py"),
    ], cwd=ROOT, check=True, env=build_environment)
    if backend == "directml" and not any(bundle.rglob("DirectML.dll")):
        raise SystemExit("The frozen DirectML variant is missing DirectML.dll.")
    shutil.copy2(ROOT / "LICENSE", bundle / "LICENSE.txt")
    shutil.copy2(ROOT / "packaging" / "使用说明.txt", bundle / "使用说明.txt")
    licenses = bundle / "licenses"
    licenses.mkdir()
    for package in dependencies:
        distribution = importlib.metadata.distribution(package)
        for item in distribution.files or ():
            if item.name.lower().startswith(("license", "copying", "lgpl", "thirdpartynotices")):
                source = distribution.locate_file(item)
                if source.is_file():
                    target = licenses / package / item
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    shutil.copy2(python_license, licenses / "Python-LICENSE.txt")
    (bundle / "BUILD.txt").write_text(
        f"AlphaGo-Style Gomoku {VERSION}\nWindows x64\nPython {platform.python_version()}\n"
        + f"ONNX Runtime providers: {', '.join(providers)}\n"
        + "".join(f"{p} {importlib.metadata.version(p)}\n" for p in (*dependencies, "pyinstaller"))
        + "".join(f"{path.name} SHA-256 {file_sha256(path)}\n" for path in model_files),
        encoding="utf-8")
    archive = Path(shutil.make_archive(str(archive_base), "zip", root_dir=dist, base_dir=NAME))
    checksum = file_sha256(archive)
    (dist / "SHA256SUMS.txt").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
    print(f"Created: {archive}\nSHA256: {checksum}")


if __name__ == "__main__":
    main()
