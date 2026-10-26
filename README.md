<p align="center"><img src="assets/icon.png" width="88" alt="五子棋图标"></p>

<h1 align="center">五子棋 · 对弈工作台</h1>
<p align="center">AlphaGo-Style Gomoku · Windows 桌面对弈与棋局分析</p>

<p align="center">
  <a href="https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/latest"><img alt="最新版本" src="https://img.shields.io/github/v/release/xiaopeng-he/AlphaGo-Style-Gomoku?label=Download&color=007460"></a>
  <img alt="平台" src="https://img.shields.io/badge/Windows-10%20%2F%2011%20%C2%B7%20x64-0078D4">
  <a href="LICENSE"><img alt="MIT 许可" src="https://img.shields.io/badge/License-MIT-555555"></a>
</p>

打开就能下的一盘五子棋。你可以选择黑棋或白棋，与电脑对弈；也可以查看候选落点、局势变化和逐手棋谱，在沙盘中推演下一步。对局和分析在同一个窗口里，思考过程中也能悔棋、调整档位或开始新局。

**无需安装 Python，无需注册账号，断网也能玩。**

[下载软件](#下载软件) · [一分钟开始](#一分钟开始) · [功能介绍](#功能介绍) · [常见问题](#常见问题) · [更新记录](CHANGELOG.md) · [开发说明](docs/BUILD_WINDOWS.md)

## 下载软件

**普通用户下载下面的 Windows 压缩包即可。** 当前版本：**3.0.0**。

| 文件 | 下载入口 | 适合谁 |
| --- | --- | --- |
| **Windows 64 位版 · 推荐** | **[下载五子棋 ZIP](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/download/v3.0.0/AlphaGoStyleGomoku-3.0.0-Windows-x64.zip)** | Windows 10 / 11 的 x64 电脑，完整解压后双击运行 |
| 文件完整性校验 | [SHA256SUMS.txt](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/download/v3.0.0/SHA256SUMS.txt) | 需要核对下载完整性的用户 |

[查看最新版与发行说明](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/latest) · [下载遇到问题，提交反馈](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/issues/new)

> 点击上面的 **下载五子棋 ZIP**，不需要点击仓库的 `Code → Download ZIP`。后者下载的是开发源码。

## 一分钟开始

1. **下载并完整解压。** 右键下载的 ZIP，选择“全部解压缩”。
2. **双击启动。** 打开解压后的 `AlphaGoStyleGomoku` 文件夹，运行 **`AlphaGoStyleGomoku.exe`**。
3. **选好颜色，点击落子。** 默认你执黑先行，电脑执白。第一次体验建议点“快速”；想让电脑先下，就选择“黑棋 · 先手”。

请把 EXE 与旁边的 **`_internal` 文件夹**放在一起。可以为 EXE 创建桌面快捷方式，日后直接打开。

![五子棋对弈工作台实际界面](assets/overview.png)

*实际运行界面：左侧落子，右侧查看候选、棋谱和局势分析。窗口缩小时会切换为分页布局。*

## 功能介绍

### 和电脑下棋，也看懂下一步

电脑可以执黑或执白。每一步旁边都有候选点和分析结果，点击候选行可以在主棋盘上预览；“沙盘”提供独立的候选盘，方便对照思路。对局结束后保留终局棋盘，并自动生成 Markdown 棋谱报告。

### 按自己的节奏选择难度

| 档位 | 每步思考预算 | 建议用途 |
| --- | --- | --- |
| 快速 | 0.3 秒 | 熟悉操作、轻松对弈 |
| 标准 | 1.5 秒 | 日常对局 |
| 竞技 · 默认 | 5 秒 | 给电脑更多搜索时间 |

找到直接获胜或强制结果时，电脑会提前落子。档位控制搜索预算；人类回合的提示分析最多使用 1 秒，随时可以落子。

### 撤回、复盘与自我对弈

- **悔棋：** 思考时撤回刚下的一手，电脑回应后撤回整个回合。
- **棋谱：** 按回合显示黑白双方坐标，支持滚动查看；“序号”显示落子顺序。
- **换色与重开：** 有进行中的棋局时会先确认，取消后继续原局。
- **AI 自对弈：** 观看电脑双方对弈，随时暂停或继续。
- **调整窗口：** 最小支持 640×660，较窄窗口使用对局、分析、棋谱和沙盘分页。

| 操作 | 快捷键 |
| --- | --- |
| 悔棋 | `Backspace` |
| 新对局 | `N` |
| 自对弈暂停 / 继续 | `Space` |
| 取消确认 / 退出对局 | `Esc` |

## 规则与分析怎么看

采用 **15×15 自由五子棋**：黑先，横、竖或斜线连成至少五颗同色棋子即获胜，长连也算胜；没有三三、四四禁手，也不使用 Swap2 开局。

界面的“优势指数”是棋形评估的参考值，并非经过校准的胜率。候选里的 `<=` 表示评分上界，`--` 表示该局面尚未完成分析，“开局”表示开局策略结果。

项目沿用 AlphaGo-Style 的历史名称，当前采用棋形评估与确定性搜索。自对弈会积累搜索缓存；更多缓存有助于复用分析，不会自动训练出新的评估模型。算法与历史对照数据见[引擎说明](docs/ENGINE.md)。

## 棋谱、数据与升级

Windows 发行版的数据统一保存在当前用户目录：

```text
%LOCALAPPDATA%\AlphaGoStyleGomoku
```

把这行路径粘贴到资源管理器地址栏即可打开。

| 文件 | 内容 |
| --- | --- |
| `match_report_时间戳.md` | 人机对局结束后的结果、逐手坐标和分析记录 |
| `brain_memory_v3.json` | AI 自对弈积累的搜索缓存 |

棋谱与缓存在本机保存。**升级时将新版解压到新文件夹，数据会继续保留。** 迁移电脑时可另行复制上面的数据文件夹。源码运行仍使用项目目录保存数据。

## 常见问题

### 我应该下载哪个文件？

点击本页的 **下载五子棋 ZIP**，或者进入 [Releases](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/latest) 的 **Assets**，下载名称含 `Windows-x64.zip` 的文件。GitHub 自动生成的 `Source code (zip)` 是开发源码。

### 需要 Python、显卡、网络或管理员权限吗？

发行包已经包含 Python、NumPy 和 Pygame 运行依赖，使用 CPU 搜索。解压后即可运行，对局无需网络或管理员权限。当前提供 x64 版本；32 位 Windows 和 ARM 原生版本尚未提供。

### 为什么只复制 EXE 后打不开？

EXE 需要同目录下的 `_internal` 运行文件。请完整解压整个压缩包，并从解压后的文件夹启动；不要在 ZIP 预览中直接运行。

### 为什么电脑有时思考几秒？

默认“竞技”档每步有 5 秒搜索预算。想快一点可改为“快速”或“标准”。思考期间窗口仍可操作，按 `Backspace` 可悔棋。

### Windows 提示未知发布者怎么办？

当前发行包尚未使用可信代码签名证书。请核对文件来自本项目的 [GitHub Releases](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/releases/latest)，可使用 `SHA256SUMS.txt` 检查下载完整性，并保持 Windows 防护开启。

### 如何反馈问题？

在 [Issues](https://github.com/xiaopeng-he/AlphaGo-Style-Gomoku/issues/new) 提供软件版本、Windows 版本和复现步骤；如果与棋局有关，请附棋谱或截图。报错请保留完整文字。

## 开发与开源

基于 Python、NumPy 和 Pygame，核心包含限时迭代加深、Negamax / Alpha-Beta、增量棋形评估、置换表和可取消的后台分析。

- [从源码运行、构建 Windows 包与发行检查](docs/BUILD_WINDOWS.md)
- [引擎原理与历史验证](docs/ENGINE.md)
- [界面设计说明](UI_DESIGN.md)
- [更新记录](CHANGELOG.md)

源代码按 [MIT License](LICENSE) 开放，第三方许可随发行包的 `licenses` 文件夹提供。

**作者：** xiaopeng_he · [GitHub](https://github.com/xiaopeng-he)
