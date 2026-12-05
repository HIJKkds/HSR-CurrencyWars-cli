# HSR-CurrencyWars-cli

<div align="center">

**《崩坏：星穹铁道》「货币战争：入画奇航」（S2 / V4.7）纯视觉全自动对局引擎 & AI Agent 协同控制平台**

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](CHANGELOG.md)
[![CI](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#快速上手)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](#快速上手)
[![Rust](https://img.shields.io/badge/Rust-1.80+-DEA584.svg)](cw-core/README.md)
[![Tauri](https://img.shields.io/badge/Desktop-Tauri%20v2-FFC131.svg)](autochess/docs/desktop_architecture.md)

*纯视觉识别 · 零内存读写 · 100% 本地运行 · 硬件级物理急停 · 双轨决策（内置自动引擎 + 外部 AI Agent）*

</div>

---

## 为什么选择 HSR-CurrencyWars-cli？

- **纯视觉、零注入、100% 本地运行**：仅通过屏幕采集（WGC / BitBlt）+ 本地视觉模型（YOLOv11 + ArcFace ONNX + DeepMetric + PP-OCRv4）感知画面，不读游戏内存、不注入进程、不上传任何截图或账号数据。
- **双轨架构，一仓全覆盖**：
  - **轨 1 · 开箱即用内置全自动引擎**：机会式状态机 + 40 维 ML 阵容排序器 + A8_20 教师策略蒸馏先验（仿真盲测 100% 通关率、+12.24 平均剩余血量），自动完成买牌、站位、三桶装备合成/拆装/重铸以及环境/策略/主角光环/奇遇伙伴/茶歇/补给/奇美拉等全流程决策。
  - **轨 2 · 外部 AI Agent 协同接口**：内置 **8 个原生 DSH 工具**、零硬编码便携 CLI（`cw.cmd`/`cw.ps1`）与 Antigravity 技能，支持 **28 个语义动作**、**18 类可分页 SSOT 知识查询**（含 `prior` 蒸馏先验与 `kb` 章节目录索引）以及**文本优先（Text-First）低 Token 监考模式**。
- **开箱无痛试用**：内置**演练模式（不控制键鼠）**开关，并支持在未开启游戏时直接**上传本地截图测试识别与决策建议**，零风险体验后再开启实机控制。
- **Rust 原生数据面 + 独立无头仿真器**：`cw-core` 提供无锁三缓冲截屏、WindMouse 拟人轨迹与 ONNX 加速；`cw_sim` 提供零外部依赖的纯 Python 标准库仿真器，单核每秒数十局，支持 A/B 评测、DNA 进化与蒸馏训练。

## 整体架构

```mermaid
flowchart TB
    Game["《崩坏：星穹铁道》游戏窗口"]
    Game --> Capture["采集与拟人输入<br/>cw-core (Rust 命名管道加速) / Python 原生回退"]
    Capture --> Vision["YOLO 视觉底座<br/>YOLOv11 15类 + ArcFace + DeepMetric + PP-OCRv4"]
    Vision --> Backend["autochess 统一受控后端 (127.0.0.1:18765)<br/>Tauri v2 桌面端唯一托管 · Bearer Token 鉴权"]
    Backend --> Track1["轨 1: 内置全自动引擎<br/>机会式状态机 + 40维排序器 + 蒸馏先验"]
    Backend --> Track2["轨 2: 外部 AI Agent 插件<br/>DSH 8 工具 / 便携 CLI / Antigravity"]
    Backend --> HUD["游戏右上角原生 Tauri HUD<br/>鼠标穿透 · F9 显隐 · 失焦不隐 · 防截屏遮挡"]
    Sim["cw_sim 独立无头仿真器<br/>零外部依赖 · A/B 实验 · DNA 进化 · 蒸馏先验"] -. 离线策略蒸馏 .-> Track1
    Sim -. kind=prior 查询 .-> Track2
```

## 仓库目录地图

| 目录 | 定位 | 核心内容 |
| :--- | :--- | :--- |
| [`autochess/`](autochess/README.md) | 决策中枢与桌面端 | 视觉融合、状态机、决策引擎、FastAPI 统一后端（`18765`）、Tauri v2 桌面端与回归测试 |
| [`YOLO/`](YOLO/README.md) | 视觉感知底座 | YOLOv11 15 类权重、ArcFace ONNX 分类器、空槽头、特征图库与 PP-OCRv4 OCR |
| [`cw-core/`](cw-core/README.md) | Rust 原生数据面 | Win32 窗口探测、16:9 0px 几何换算、无锁三缓冲截屏、WindMouse 输入与命名管道服务 |
| [`cli_plugin/`](cli_plugin/README.md) | 外部 Agent 插件包 | 便携 CLI（`cw.cmd` / `cw.ps1`）、DSH 原生插件（8 个 `cw_*` 工具）与安装同步脚本 |
| [`cw_sim/`](cw_sim/README.md) | 独立无头仿真器 | 零外部依赖的 S2 完整回合/经济/卡池/战斗仿真，支持 A/B 实验、进化与蒸馏数据导出 |
| `contract/` | 跨端协议真源 | `cw-bridge.v1.json`，Python / Rust / Node 三端共用的接口契约 |
| [`docs/`](docs/PROJECT_GUIDE.md) | 文档与交接手册 | 全项目综合指南、设计对齐规范、发布说明与模型重训交接文档 |

## 快速上手

### 0. 一键环境自检（可选）

从源码运行前，建议先执行环境体检脚本确认依赖、GPU 加速（CUDA / DirectML）与权重文件状态：

```powershell
python scripts\preflight_check.py
```

### 1. 桌面端一键启动（推荐）

右键仓库根目录的 `currency-war-desktop.exe` 选择 **「以管理员身份运行」**（或使用开发入口 `autochess\start_desktop.bat`）：

1. 自动托管唯一后端 `127.0.0.1:18765` 与游戏右上角 Tauri 穿透 HUD；
2. **首次无痛试用**：默认可先开启顶部**「演练模式（不控制键鼠）」**观察识别与决策效果，或在未启动游戏时点击**「上传本地截图测试识别」**体验全流程；
3. **全局快捷键**：`F7` 启动/暂停、`F9` 切换 HUD 显隐、`Shift + Esc`（或光标移至屏幕极左上角）立即触发硬件急停熔断。

### 2. 外部 AI Agent 插件模式（MCP 通用协议：Claude Code / Codex / Antigravity / DSH / Cursor）

保持桌面端开启，即可零冷启动调用结构化观测、语义动作与 18 类 SSOT 知识查询：

```powershell
$CW = "cli_plugin\cw.cmd"

& $CW status --lite                                  # 检查窗口、前台与急停状态
& $CW observe --with-hints                           # 获取紧凑局面 JSON + 利息/对子/合成提示
& $CW act buy --index 0 --observe-after              # 购买商店第 0 张牌并自动再观测
& $CW act wait-until --until ready --timeout 45      # 本地低频等待战斗或过场结束
& $CW query kb index                                 # 查看 S2 机制 14 章节目录（按需再读单章）
& $CW query role 阿格莱雅                             # 查询赛季 SSOT 数据（共 18 类，支持 --offset 分页）
& $CW query prior --limit 20                         # 查询 A8_20 蒸馏自博弈与弹窗协同先验
& $CW overlay say --thinking "补核心" --plan "留30金币吃息"
& $CW daemon release                                 # 交还控制权给桌面端内置自动引擎
```

一键安装/同步至 **Claude Code / OpenAI Codex CLI / Google Antigravity / DeepSeek Harness (DSH)**（基于标准 MCP stdio 协议 `cli_plugin/mcp/server.mjs` + 仓库内置 `.mcp.json` / `AGENTS.md`）：

```powershell
# 一键全平台安装（支持 --targets dsh,antigravity,claude,codex 与 --dry-run）
node cli_plugin\install_agent_plugins.mjs

# 或直接使用各平台官方 CLI 注册 MCP：
claude mcp add --transport stdio currency-wars -- node cli_plugin/mcp/server.mjs
codex mcp add currency-wars -- node cli_plugin/mcp/server.mjs
```

### 3. 独立无头仿真器（无需游戏窗口，纯 Python 标准库）

```bash
python -m cw_sim.cli bench --episodes 100 --seed 42 --difficulty A8_20
python -m cw_sim.cli ab --episodes 100 --param buy_threshold --vals 100 120
python -m cw_sim.cli evolve --generations 4 --pop 6 --episodes 30
```

### 4. 运行测试套件

```bash
# CJK 字面量守卫
python scripts/ast_guard.py

# 核心安全、资源、插件与契约回归测试
PYTHONPATH=autochess:YOLO:. python -m unittest autochess.tests.test_regression_fixes -v

# 独立无头仿真器回归测试
python -m unittest cw_sim.tests.test_cw_sim -v

# Rust 数据面单元测试与管道契约测试（在 cw-core/ 目录）
cargo test --lib && cargo test --test native_pipe_contract
```

## 核心安全红线

- **急停熔断（`FUSED`）**：按下 `Shift + Esc`、将鼠标移至屏幕极左上角 `(<=2, <=2)` 或触发 `emergency_stop` 后立即锁存，拒绝所有键鼠注入，必须显式 `reset_abort(confirm=true)` 方可解除。
- **`dry_run` 单调收紧**：运行期仅允许从实机收紧至演练模式（`false → true`），禁止普通配置接口反向放开。
- **前台窗口守护 & 双轨互斥**：每步实机输入均校验游戏窗口在前台；Agent 实机操控会自动停止并隔离内置自动引擎，内置引擎运行期拒绝 Agent 并发实机抓帧，彻底杜绝抢鼠标与模型竞态。
- **文本优先（Text-First）与零隐私抓取**：Agent 95% 以上决策仅消费结构化 JSON/OCR；自动战斗与波动期禁读截图；DSH 插件绝不被动抓取聊天回合。

详见 [安全策略（SECURITY.md）](SECURITY.md)。

## 常见问题（FAQ）

- **为什么要以管理员身份运行？**《崩坏：星穹铁道》进程默认以管理员权限运行，Windows UIPI 安全机制会拦截普通权限进程发送的模拟键鼠事件；若仅使用「演练模式」或「离线截图测试」，普通权限即可运行。
- **支持 A 卡 / Intel 核显吗？**支持。ONNXRuntime 在无 NVIDIA CUDA 时会自动回退到 DirectML（已针对 DirectML 关闭 `enable_mem_pattern` 避免显存异常）或 CPU。
- **如何排查启动失败或依赖缺失？**先运行 `python scripts/preflight_check.py`，并查看 `autochess/logs/api_server.log`。

## 文档导航

- **入门与发布**：[全项目综合说明手册](docs/PROJECT_GUIDE.md) · [v1.0.0 发布说明](docs/RELEASE_v1.0.0.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)
- **模块指南**：[决策中枢 `autochess/`](autochess/README.md) · [Rust 数据面 `cw-core/`](cw-core/README.md) · [Agent 插件 `cli_plugin/`](cli_plugin/README.md) · [视觉底座 `YOLO/`](YOLO/README.md) · [独立仿真器 `cw_sim/`](cw_sim/README.md)
- **架构与配置**：[系统架构总览](autochess/docs/architecture_overview.md) · [桌面端架构](autochess/docs/desktop_architecture.md) · [全局设置手册](autochess/docs/settings_guide.md) · [装备合成树速查](autochess/docs/equipment_synthesis_tree.md)
- **开发与模型**：[设计思想与玩法对齐规范](docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md) · [Git 与工作区规范](docs/GIT_AND_WORKSPACE_GUIDE.md) · [YOLOv11 重训交接](docs/RETRAIN_HANDOFF_YOLO_V15.md) · [ArcFace v2 重训交接](docs/RETRAIN_HANDOFF_ARCFACE_V2.md)

## 免责声明

本项目仅供学习、计算机视觉与 AI Agent 决策研究交流使用，遵循 [MIT License](LICENSE) 开源。项目采用纯屏幕视觉识别与标准系统输入接口，不包含任何内存修改、封包篡改或破解功能；请使用者遵守游戏用户协议并自行承担使用风险。
