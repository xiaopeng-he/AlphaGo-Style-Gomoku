# 弈鉴 · 五子棋对弈与复盘

**[下载 Windows 3.4.0 便携版（64 位 ZIP，约 1.02 GB）](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/download/v3.4.0/AlphaGoStyleGomoku-3.4.0-Windows-x64.zip)**

适用于 Windows 10 和 Windows 11 的 x64 电脑。应用和模型随包提供，完整解压后即可离线对弈，无需安装 Python。[发行说明](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/tag/v3.4.0) · [SHA256SUMS.txt](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/download/v3.4.0/SHA256SUMS.txt)

1. 下载上方的 Windows ZIP，右键选择「全部解压缩」。
2. 打开解压后的 `AlphaGoStyleGomoku` 文件夹，双击 `AlphaGoStyleGomoku.exe`。保留 EXE 旁边的 `_internal` 文件夹和其余发行文件。
3. 在「对弈」页选择难度与执色即可落子；点右上「高级设置」可切换规则、思考时间、对弈模型与搜索调校。下到一半可以关闭软件，下次点「继续上局」恢复普通无计时人机局。

![弈鉴 Windows 3.4.0 实际对弈界面](assets/overview.png)

## 对弈、复盘和练习

- **下棋。** 支持 15×15 自由五子棋和国际连珠。自由五子棋连成五颗或更多同色棋子即获胜。国际连珠使用 Taraguchi-10 开局，包含换色和候选落子流程，并按连珠规则判断黑方禁手。
- **看建议。** 对弈时按 `H` 请求提示。点候选着可在棋盘上查看位置，按 `F` 切换专注棋盘。也可以悔棋或让电脑双方自对弈。
- **重看一局。** 在复盘页按 `A` 分析当前局面，点击「试走建议」可以另开分支。支持导入和导出 JSON 棋谱，也可导出 SGF。
- **练关键一步。** 人机局结束后，软件可从找出的关键失误生成实战题。进「实战题」可以查看原着、正解和练习进度。第一次接触连珠规则时，可以先做「闯关」练习。

## 模型和每手用时

自由五子棋的四档默认模型和神经模拟上限如下。便携包已包含这四个模型，以及自由五子棋和国际连珠各自的轻量权重。

| 难度 | 模型参数 | 默认神经模拟上限 |
| --- | ---: | ---: |
| 简单 | 约 7.8 万 | 32 |
| 中等 | 约 296 万 | 80 |
| 困难 | 约 2,835 万 | 384 |
| Max | 约 2.27 亿 | 512 |

「快速」「标准」「竞技」是每手用时预设，分别为 0.3、1.5 和 5 秒。「搜索调校」可调整每手时间、经典搜索深度、神经模拟上限和神经树深。模型可在 Windows 上使用 DirectML 或 CPU，使用自动选择时会优先尝试可用的 DirectML。

## 保存和升级

便携版把续局、棋谱、练习进度和设置保存在 `%LOCALAPPDATA%\AlphaGoStyleGomoku`。把这一路径粘贴到资源管理器地址栏即可打开。升级时把新版完整解压到新目录即可继续使用原有数据。换电脑时可另行备份和迁移用户目录。

需要核对 ZIP 时，在下载目录运行下面的命令，并将输出与发行页的 `SHA256SUMS.txt` 对照。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath '.\AlphaGoStyleGomoku-3.4.0-Windows-x64.zip'
```

## 开发与反馈

弈鉴由两人共同开发，桌面界面基于 Python、NumPy 和 Pygame，模型推理由 ONNX Runtime 加载。源代码采用 [MIT 许可](LICENSE)。

[从源码运行和打包](docs/BUILD_WINDOWS.md) · [引擎说明和实验记录](docs/ENGINE.md) · [更新记录](CHANGELOG.md) · [反馈问题](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/issues/new)
