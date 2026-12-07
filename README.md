# HSR-CurrencyWars-cli

<div align="center">

**《崩坏：星穹铁道》「货币战争：入画奇航」（Season 2）纯视觉全自动对局引擎 & AI Agent 协同控制平台**

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](CHANGELOG.md)
[![CI](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/verify.yml/badge.svg)](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#快速上手)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](#快速上手)
[![Rust](https://img.shields.io/badge/Rust-1.80+-DEA584.svg)](cw-core/README.md)
[![Tauri](https://img.shields.io/badge/Desktop-Tauri%20v2-FFC131.svg)](autochess/docs/desktop_architecture.md)

*纯视觉感知 · 零内存读写 · 100% 本地运行 · 硬件级物理急停 · 一体化 Tauri 桌面端 · 内置全自动 + 外部 AI Agent 双轨驱动*

</div>

---

## 项目亮点

- **纯视觉、零注入、100% 本地闭环**：通过 WGC / BitBlt 屏幕采集与本地视觉管线（YOLOv11 15 类检测 + ArcFace ONNX + DeepMetric + PP-OCRv4）实时理解画面，不读游戏内存、不注入进程、不上传任何画面或账号数据。
- **双轨决策，自由切换**：
  - **轨 1 · 开箱即用内置全自动引擎**：`ScreenStateRouter v3`（148 维双头界面路由）+ **58 维双头 ONNX 推理模型**（买牌排序 + 5 分类经济决策，融合 S2 词缀/装备/角色先验表与账号练度感知）+ 完整装备合成/拆装/重铸与全弹窗决策，支持**定量打 N 局**自动暂停。
  - **轨 2 · 跨平台 AI Agent 协同接口**：内置标准 **MCP stdio 服务器**（兼容 Claude Code / Codex CLI / Google Antigravity / Cursor）与 **DeepSeek Harness (DSH)** 原生插件，统一暴露 **8 个 `cw_*` 工具**、**30 个语义动作**（含 `roll_and_buy` 快捷键连刷）与 **19 类可分页 SSOT 知识查询**（含 `playbook`、`prior`、`kb` 目录索引），遵循 **Text-First 文本优先**低 Token 纪律。
- **一体化原生 Tauri v2 桌面端**：集实时画面预览、阵容推理预警、定量局数控制、账号练度与策略调参台（原 Web Studio 已全面原生收编）、战报复盘以及游戏右上角穿透 HUD 悬浮窗（`F9` 显隐、失焦不隐、防截屏遮挡）于一体。
- **零风险试用**：默认开启**演练模式（仅识别与决策，不碰键鼠）**，并支持在不开游戏的情况下直接**上传本地截图**验证识别与推荐效果。
- **Rust 原生加速 + 独立无头仿真器**：`cw-core` 提供无锁三缓冲截屏、16:9 零像素误差几何换算、WindMouse 拟人轨迹与命名管道加速；`cw_sim` 提供零外部依赖的纯 Python 标准库仿真器，支持高难（A8_20）基准评测、A/B 实验、DNA 进化与大规模蒸馏数据生成。

## 系统架构

```mermaid
flowchart TB
    Game["《崩坏：星穹铁道》游戏窗口"]
    Game --> Capture["采集与拟人输入<br/>cw-core (Rust 命名管道 + SHM) / Python 原生回退"]
    Capture --> Vision["视觉感知底座<br/>YOLOv11 + ArcFace ONNX + DeepMetric + PP-OCRv4"]
    Vision --> Backend["统一受控后端 (127.0.0.1:18765)<br/>Tauri v2 桌面端唯一托管 · Bearer Token 鉴权"]
    Backend --> Track1["轨 1: 内置全自动引擎<br/>ScreenStateRouter v3 + 58 维双头 ONNX 模型 + 定量局数"]
    Backend --> Track2["轨 2: 外部 AI Agent 接入<br/>标准 MCP stdio / DSH 原生 8 工具 / 便携 CLI (30 动作 · 19 查询)"]
    Backend --> Desktop["Tauri v2 原生桌面端 & 穿透 HUD<br/>实时监控 · 原生策略/练度调参台 · 战报复盘 · F9 悬浮窗"]
    Sim["cw_sim 独立无头仿真器<br/>A8_20 校准 · A/B 实验 · 大规模自博弈蒸馏"] -. 离线蒸馏与先验表 .-> Track1
    Sim -. kind=prior / playbook .-> Track2
```

## 仓库目录

| 目录 | 定位 | 核心内容 |
| :--- | :--- | :--- |
| [`autochess/`](autochess/README.md) | 引擎与桌面端核心 | 视觉融合、`ScreenStateRouter v3`、58 维双头模型、策略引擎、FastAPI 本地后端与 Tauri v2 原生桌面端 |
| [`YOLO/`](YOLO/README.md) | 视觉感知底座 | YOLOv11 15 类检测权重、ArcFace 槽位分类器、空槽头、特征图库与 PP-OCRv4 OCR |
| [`cw-core/`](cw-core/README.md) | Rust 原生数据面 | Win32 窗口探测、DPI 几何换算、无锁三缓冲截屏、WindMouse 拟人输入与命名管道服务 |
| [`cli_plugin/`](cli_plugin/README.md) | 多平台 Agent 插件 | 标准 MCP stdio 服务（`mcp/server.mjs`）、DSH 原生插件、一键多平台安装器与便携 CLI（`cw.cmd`） |
| [`cw_sim/`](cw_sim/README.md) | 独立无头仿真器 | 零外部依赖的 S2 回合/经济/卡池/掉血仿真引擎，用于策略校准、A/B 评测与训练对生成 |
| `contract/` | 跨端接口契约 | `cw-bridge.v1.json`，Python / Rust / Node 三端共用的协议真源 |
| [`docs/`](docs/PROJECT_GUIDE.md) | 文档与交接手册 | 项目综合指南、设计对齐规范、发布说明与 YOLO / ArcFace / Ranker 重训手册 |

## 快速上手

### 1. 环境自检（源码运行推荐）

```powershell
python scripts\preflight_check.py
```

自动检查 Python 依赖、ONNXRuntime 加速后端（CUDA / DirectML / CPU）、模型权重与端口占用状态。

### 2. 启动桌面端（推荐）

右键仓库根目录的 `currency-war-desktop.exe` 选择 **「以管理员身份运行」**（开发调试可在 `autochess\desktop` 执行 `npm run tauri dev`）：

1. 自动托管本地唯一后端 `127.0.0.1:18765` 与游戏右上角穿透 HUD；
2. **先演练再实机**：标题栏默认处于**「演练模式」**（只看画面不控键鼠），可在标题栏设定**定量局数**（`0` 为无限局），确认效果后再切至「实机模式」；
3. **全局快捷键**：`F7` 启动/暂停、`F8` 单帧截图识别、`F9` 显隐悬浮窗、`Shift + Esc`（或鼠标移至屏幕极左上角）立即触发硬件急停熔断。

### 3. 接入外部 AI Agent（Claude Code / Codex CLI / Antigravity / DSH / Cursor）

保持桌面端运行，一键安装或同步至主流 Agent 平台（支持 `--targets dsh,antigravity,claude,codex` 与 `--dry-run`）：

```powershell
node cli_plugin\install_agent_plugins.mjs
```

也可直接通过各平台官方 MCP 命令注册：

```powershell
claude mcp add --transport stdio currency-wars -- node cli_plugin/mcp/server.mjs
codex mcp add currency-wars -- node cli_plugin/mcp/server.mjs
```

或在终端直接调用便携 CLI（`cli_plugin\cw.cmd`）：

```powershell
$CW = "cli_plugin\cw.cmd"

& $CW status --lite                                  # 检查窗口、前台、急停与定量配额状态
& $CW config --target-matches 3                      # 设定 Agent 模式目标对局数（达标自动拦截新开局）
& $CW observe --with-hints                           # 获取紧凑局面 JSON + 利息/对子/合成建议
& $CW act buy --index 0 --observe-after              # 购买商店第 0 张牌并自动回传新快照
& $CW act wait-until --until ready --timeout 45      # 本地低频等待战斗或过场结束
& $CW query kb index                                 # 查看 S2 机制章节目录（按需拉取单章）
& $CW query playbook                                 # 查询当前版本实战打法与先验（共 19 类，支持分页）
& $CW daemon release                                 # 交还控制权给桌面端内置自动引擎
```

### 4. 独立无头仿真与回归测试

```bash
# 无头仿真基准测试与 A/B 对比（无需游戏窗口）
python -m cw_sim.cli bench --episodes 100 --seed 42 --difficulty A8_20
python -m cw_sim.cli ab --episodes 100 --param buy_threshold --vals 100 120

# 静态护栏与数据一致性契约校验
python scripts/ast_guard.py --check
python scripts/ast_guard.py --check-prod-paths
python autochess/tools/verify_data.py --strict

# Python 回归测试套件
PYTHONPATH=autochess:YOLO:. python -m unittest \
  autochess.tests.test_lineup_ranker_v2 \
  autochess.tests.test_match_quota \
  autochess.tests.test_unknown_unit_guard \
  autochess.tests.test_regression_fixes \
  cw_sim.tests.test_cw_sim -v

# Rust 数据面单元测试（cw-core/ 目录）
cargo test --lib --test geometry_vectors
```

## 安全红线

- **硬件级急停熔断（`FUSED`）**：按下 `Shift + Esc`、光标移至屏幕极左上角 `(<=2, <=2)` 或触发紧急停止后立即锁存，拒绝后续一切键鼠输入，必须显式 `reset_abort(confirm=true)` 方可解除。
- **`dry_run` 单调收紧**：运行期配置仅允许从实机收紧到演练模式（`false → true`），禁止通过普通接口反向放开。
- **前台窗口守护 & 双轨互斥**：每次实机操作均校验游戏窗口处于前台；Agent 实机接管时自动停止并隔离内置自动引擎，杜绝并发抢键鼠与模型资源冲突。
- **文本优先（Text-First）与零隐私抓取**：Agent 绝大多数决策仅消费结构化 JSON/OCR，自动战斗与波动期禁止读图，插件绝不被动采集聊天记录。

详见 [安全策略（SECURITY.md）](SECURITY.md)。

## 常见问题（FAQ）

- **为什么要以管理员身份运行？**《崩坏：星穹铁道》默认以管理员权限运行，Windows UIPI 会静默拦截普通权限进程发送的模拟键鼠事件；若仅使用「演练模式」或「本地截图测试」，普通权限即可运行。
- **支持 AMD 显卡或 Intel 核显吗？**支持。ONNXRuntime 在无 NVIDIA CUDA 时会自动回退到 DirectML 或 CPU（58 维双头推理模型在 CPU 上仅需亚毫秒级延迟）。
- **如何排查启动或连接异常？**先运行 `python scripts/preflight_check.py`，并查看 `autochess/logs/api_server.log`。

## 文档导航

- **入门与发布**：[全项目综合说明](docs/PROJECT_GUIDE.md) · [v1.0.0 发布说明](docs/RELEASE_v1.0.0.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)
- **模块指南**：[决策与桌面端 `autochess/`](autochess/README.md) · [Rust 数据面 `cw-core/`](cw-core/README.md) · [Agent 插件 `cli_plugin/`](cli_plugin/README.md) · [视觉底座 `YOLO/`](YOLO/README.md) · [无头仿真器 `cw_sim/`](cw_sim/README.md)
- **架构与配置**：[系统架构总览](autochess/docs/architecture_overview.md) · [桌面端架构](autochess/docs/desktop_architecture.md) · [全局设置手册](autochess/docs/settings_guide.md) · [装备合成树速查](autochess/docs/equipment_synthesis_tree.md)
- **研发与模型**：[设计思想与对齐规范](docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md) · [阵容排序模型 v2 重训策略](docs/RETRAIN_HANDOFF_LINEUP_RANKER_V2.md) · [YOLOv11 重训交接](docs/RETRAIN_HANDOFF_YOLO_V15.md) · [ArcFace v2 重训交接](docs/RETRAIN_HANDOFF_ARCFACE_V2.md)

## 免责声明

本项目仅供学习、计算机视觉与 AI Agent 决策研究交流使用，遵循 [MIT License](LICENSE) 开源。项目采用纯屏幕视觉识别与标准系统输入接口，不包含任何内存修改、封包篡改或破解功能；请使用者遵守游戏用户协议并自行承担使用风险。
