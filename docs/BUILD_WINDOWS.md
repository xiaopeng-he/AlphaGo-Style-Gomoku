# Windows 构建与验证

发行目标为 Windows 10 / 11 x64，提供完整解压即可运行的 ZIP。构建使用独立虚拟环境，用户无需安装 Python。界面使用 Windows 自带的微软雅黑/黑体。

## 从源码运行

在项目根目录，用 Windows 的 64 位 CPython 创建环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe main.py
```

也可以双击 `run_gobang.bat`，它优先寻找项目 `.venv`，随后检查已有的 Conda 和 PATH 环境。

## 构建下载包

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\build_windows.py
```

生成 `dist/AlphaGoStyleGomoku-3.0.0-Windows-x64.zip` 和 `dist/SHA256SUMS.txt`。ZIP 内包含 `AlphaGoStyleGomoku.exe`、`_internal` 运行依赖、使用说明、版本信息和许可。构建脚本检测到已有产物时停止；保留旧发行文件后再清理构建输出。

使用 PyInstaller 的窗口模式和目录打包，运行时无需终端窗口。构建机制参见 [PyInstaller 官方说明](https://pyinstaller.org/en/stable/usage.html)。应用数据依据 [运行时路径说明](https://pyinstaller.org/en/stable/runtime-information.html) 与只读程序文件分离。

## 发行检查

1. 运行完整自动测试，核对战术、规则、两色交互、后台取消、报告和冻结程序的数据保存路径。
2. 将 ZIP 解压到不同目录，使用 EXE 启动；检查中文、玩家落子、AI 回应、悔棋、换色确认、模式切换及退出。
3. 检查程序在不含开发 Python 的 PATH 下仍可启动，核对数据写入 `%LOCALAPPDATA%\AlphaGoStyleGomoku`。
4. 核对 ZIP 无个人棋谱、旧缓存、虚拟环境和开发目录；下载后重算 SHA-256。
5. 上传源码和下载附件到现有仓库，读回默认分支及 Release，确认 README 中的下载链接实际可用。

原有对照实验保留在 `benchmarks/`。本次调整的是发行和数据保存路径，未重新进行棋力对照。历史实验结果见 [引擎说明](ENGINE.md)。
