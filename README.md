# HSR-CurrencyWars-cli（《崩坏：星穹铁道》货币战争自动化与 Agent 平台）

面向《崩坏：星穹铁道》**「货币战争：入画奇航」（S2 / V4.7）** 的纯视觉自动化引擎、AI Agent 操控插件、Rust 原生数据面与独立无头仿真框架统一代码仓库。

- **运行环境**：Windows 10/11 x64 · Python 3.11.9（统一虚拟环境 `YOLO/.venv`）· Rust 1.80+（可选编译 `cw-core`）
- **新手建议先读**：[全项目综合说明手册（`docs/PROJECT_GUIDE.md`）](docs/PROJECT_GUIDE.md)

---

## 一眼看懂整体架构

```text
《崩坏：星穹铁道》游戏窗口
        │
        ├─ 画面采集 / 拟人键鼠 / ONNX 热路径 ──► cw-core/（Rust 命名管道数据面，可选加速）
        │                                       或 autochess/core/infra/（Python 原生回退）
        ▼
  YOLO/ 视觉底座（YOLOv11 15 类 + ArcFace 槽位识别 + DeepMetric + PP-OCRv4）
        ▼
  autochess/ 统一受控后端（127.0.0.1:18765，由 Tauri v2 桌面端托管）
        ├── 轨 1：内置全自动引擎（机会式状态机 + 40 维 ML 阵容排序器）
        ├── 轨 2：cli_plugin/ 外部 AI Agent 接口（CLI / DSH 8 工具 / Antigravity）
        └── 实时推流：游戏右上角 Tauri 穿透悬浮窗 HUD（失焦不隐、防截屏遮挡）

  cw_sim/（完全独立、零外部依赖的纯 Python 仿真器，单核每秒数十局，用于策略搜索与训练）
```

---

## 仓库目录地图

| 目录 | 定位 | 干什么用的 |
| --- | --- | --- |
| [`autochess/`](autochess/README.md) | 决策中枢与桌面端 | 视觉融合、状态机、决策引擎、FastAPI 后端（`18765`）、Tauri v2 桌面端与测试套件 |
| [`YOLO/`](YOLO/README.md) | 视觉感知底座 | YOLOv11 15 类权重、ArcFace ONNX 分类器、空槽头、图库特征与 PP-OCRv4 OCR |
| [`cw-core/`](cw-core/README.md) | Rust 原生数据面 | Win32 窗口探测、16:9 0px 几何换算、无锁三缓冲截屏、WindMouse 输入、ONNX 推理与命名管道服务 |
| [`cli_plugin/`](cli_plugin/README.md) | 外部 Agent 插件包 | 零硬编码路径的便携 CLI（`cw.cmd` / `cw.ps1`）、DSH 原生插件（8 个 `cw_*` 工具）与 Antigravity 技能 |
| [`cw_sim/`](cw_sim/README.md) | 独立无头仿真器 | 零外部依赖的 S2 完整回合/经济/卡池/战斗仿真，用于 A/B 实验、DNA 进化与数据导出 |
| `contract/` | 跨端协议真源 | `cw-bridge.v1.json`，Python / Rust / Node 三端共用的接口契约 |
| [`docs/`](docs/PROJECT_GUIDE.md) | 文档与交接手册 | 全项目综合指南、设计对齐规范、Git 规范与模型重训交接文档 |

---

## 快速上手

### 1. 桌面端一键启动（推荐，统一托管后端 + 悬浮窗）

双击 `autochess/start_desktop.bat`，或启动发布包 `currency-war-desktop.exe`。
- 自动拉起唯一受控后端 `127.0.0.1:18765` 与游戏右上角 Tauri 穿透 HUD；
- 全局快捷键：`F7` 暂停/继续、`F9` 切换 HUD 显隐、`Shift + Esc` 紧急急停熔断（光标移至屏幕极左上角同样熔断）。

### 2. 外部 AI Agent 插件模式（CLI / DeepSeek Harness / Antigravity）

保持桌面端开启，即可零冷启动调用结构化观测、动作与 SSOT 查询：

```powershell
$CW = "cli_plugin\cw.cmd"

& $CW status --lite                               # 检查窗口、前台与急停状态
& $CW observe --with-hints                        # 获取紧凑局面 JSON + 利息/对子/合成提示
& $CW act buy --index 0 --observe-after           # 购买商店第 0 张牌并自动再观测
& $CW act wait-until --until ready --timeout 45   # 本地等待战斗或过场结束
& $CW query role 阿格莱雅                          # 查询赛季 SSOT 数据（支持 17 类查询）
& $CW overlay say --thinking "补核心" --plan "留30金币吃息"
```

安装或同步 DSH / Antigravity 插件：

```powershell
node cli_plugin\dsh\install_dsh_plugin.mjs
```

### 3. 独立无头仿真器（无需游戏窗口，纯 Python 标准库）

```bash
python -m cw_sim.cli bench --episodes 100 --seed 42 --difficulty A8_20
python -m cw_sim.cli ab --episodes 100 --param buy_threshold --vals 100 120
python -m cw_sim.cli evolve --generations 4 --pop 6 --episodes 30
```

### 4. 编译与测试

```powershell
# Python 契约与单元测试（在 autochess/ 目录下）
..\YOLO\.venv\Scripts\python.exe -m pytest -q tests/unit tests/contract

# Rust 数据面全量测试（在 cw-core/ 目录下）
cargo test

# 仿真器机制审核与自博弈测试（在仓库根目录）
python -m unittest cw_sim.tests.test_mechanics_audit cw_sim.tests.test_cw_sim -v
```

---

## 核心安全红线

- **急停熔断（`FUSED`）**：触发 `Shift + Esc`、光标极左上角或管道 `emergency_stop` 后立即锁存，拒绝所有真实输入（包括拖拽中途原地松键、Python 挂钩禁止回退本地注入），必须显式 `reset_abort` 才能解除。
- **`dry_run` 单调收紧**：只允许从实机收紧到演练模式（`false → true`），普通请求禁止反向放宽。
- **前台守护**：实机注入前与移动/拖拽每一步均校验游戏窗口处于前台，失焦立即中止。
- **文本优先（Text-First）**：Agent 95% 以上决策直接读结构化 JSON/OCR；自动战斗或画面波动期间严禁截图读图。

---

## 文档导航

- **综合入门**：[全项目综合说明手册](docs/PROJECT_GUIDE.md) · [设计思想与玩法对齐规范](docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md)
- **模块指南**：[决策中枢 `autochess/`](autochess/README.md) · [Rust 数据面 `cw-core/`](cw-core/README.md) · [Agent 插件 `cli_plugin/`](cli_plugin/README.md) · [视觉底座 `YOLO/`](YOLO/README.md) · [独立仿真器 `cw_sim/`](cw_sim/README.md)
- **架构与配置**：[系统架构总览](autochess/docs/architecture_overview.md) · [桌面端架构](autochess/docs/desktop_architecture.md) · [全局设置手册](autochess/docs/settings_guide.md) · [装备合成树速查](autochess/docs/equipment_synthesis_tree.md)
- **开发与模型**：[Git 与工作区规范](docs/GIT_AND_WORKSPACE_GUIDE.md) · [测试套件说明](autochess/tests/README.md) · [YOLOv11 重训交接](docs/RETRAIN_HANDOFF_YOLO_V15.md) · [ArcFace v2 重训交接](docs/RETRAIN_HANDOFF_ARCFACE_V2.md) · [战斗近似公式](cw_sim/COMBAT_FORMULA.md)
