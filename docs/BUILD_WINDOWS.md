# Windows 构建与验证

发行目标为 Windows 10 / 11 x64，提供完整解压即可运行的 ZIP。构建使用独立虚拟环境，用户无需安装 Python。界面使用 Windows 自带的中文字体。

## 从源码运行

在项目根目录，用 Windows 的 64 位 CPython 创建环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

也可以双击 `run_gobang.bat`。启动器按项目 `.venv`、Conda 和 PATH 顺序查找同时具有 pygame、NumPy 和 ONNX Runtime 的 Python。将导出的 `freestyle-light.onnx` 和 `renju-light.onnx` 放入项目的 `models/` 文件夹，便可直接切换规则和使用预训练权重。

3.3.0 的公开发行附件提供已导出的权重。完整解压对应版本 ZIP 后，可将 `AlphaGoStyleGomoku\_internal\models` 中的 ONNX 文件复制到源码的 `models` 文件夹，并用包内 `BUILD.txt` 核对各文件的 SHA-256。

## 构建下载包

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\build_windows.py --ort cpu --with-max
```

3.3.0 生成 `dist/AlphaGoStyleGomoku-3.3.0-Windows-x64.zip` 和 `dist/SHA256SUMS.txt`。ZIP 内包含 EXE、`_internal` 运行依赖、模型、说明、版本信息和许可。两套规则的轻量权重为必需项，三份蒸馏权重存在时会被收录。`--with-max` 会校验并收录 `freestyle-max.onnx`。可用 `--models` 指定权重目录，用 `--output-dir` 指定新的构建目录。

使用 PyInstaller 的窗口模式和目录打包，运行时无需终端窗口。构建机制参见 [PyInstaller 官方说明](https://pyinstaller.org/en/stable/usage.html)。应用数据依据 [运行时路径说明](https://pyinstaller.org/en/stable/runtime-information.html) 与只读程序文件分离。

## 发行检查

1. 运行完整自动测试，核对战术、规则、两色交互、后台取消、报告和冻结程序的数据保存路径。
2. 将 ZIP 解压到不同目录，使用 EXE 启动；检查中文、玩家落子、AI 回应、悔棋、换色确认、模式切换及退出。
3. 检查程序在不含开发 Python 的 PATH 下仍可启动，核对数据写入 `%LOCALAPPDATA%\AlphaGoStyleGomoku`。
4. 核对 ZIP 无个人棋谱、旧缓存、虚拟环境和开发目录；下载后重算 SHA-256。
5. 上传源码和下载附件到现有仓库，读回默认分支及 Release，确认 README 中的下载链接实际可用。

v3 对照实验保留在 `benchmarks/`，条件和结果见 [引擎说明](ENGINE.md)。

## 构建支持 DirectML 的发行包

公开的 3.3.0 Windows x64 包使用 Python 3.9.13、NumPy 2.0.2、Pygame 2.6.1、ONNX Runtime DirectML 1.19.2 和 PyInstaller 6.22.3。在独立的 Windows x64 Python 环境中安装 DirectML 版 ONNX Runtime，再运行构建。DirectML 发行包包含 CPU 回退。

```powershell
python -m pip install numpy==2.0.2 pygame==2.6.1 onnxruntime-directml==1.19.2 pyinstaller==6.22.3 pyinstaller-hooks-contrib==2026.9
python tools/build_windows.py --ort directml --with-max --models PATH_TO_WEIGHTS --output-dir PATH_TO_NEW_OUTPUT
```

完整包需要 `freestyle-light.onnx`、`renju-light.onnx`、`freestyle-distilled-light.onnx`、`freestyle-distilled-pilot.onnx`、`freestyle-distilled-large.onnx`、`freestyle-max.onnx`。发行前核对 `BUILD.txt` 中的六份 SHA-256，并在隔离 PATH 与用户数据目录下启动从 ZIP 完整解压的 EXE，检查落子、续局和复盘。
