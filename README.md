# StarRailAutoChess Monorepo (`autochess/` + `YOLO/`)

《崩坏：星穹铁道》「货币战争：入画奇航」（S2 / V4.7）多模态视觉自动化、战术决策引擎与 AI Agent 操控插件统一代码仓库。

- **GitHub 私有仓库**：`HIJKkds/HSR-CurrencyWars-cli`
- **运行环境**：Windows 10/11 x64 · Python 3.11.9（统一虚拟环境 `YOLO/.venv`）

---

## 1. 仓库结构

```text
StarRailAutoChess/
├── docs/                  # 顶层设计思想、Git 规范与模型重训交接手册
│   ├── DESIGN_PHILOSOPHY_AND_ALIGNMENT.md  # 【必读】核心设计思想与玩法/工程对齐要求
│   ├── GIT_AND_WORKSPACE_GUIDE.md          # 单仓规范、模型追踪策略与工作区指南
│   ├── RETRAIN_HANDOFF_YOLO_V15.md         # YOLOv11 15 类检测重训、门禁与回滚
│   └── RETRAIN_HANDOFF_ARCFACE_V2.md       # ArcFace v2 槽位分类重训与实机校准
├── autochess/               # 决策中枢、Agent 接口层与桌面端
│   ├── core/
│   │   ├── agent_bridge/  # AI Agent 视觉+操控接口层（守护进程、UAC 提权、CLI、置顶思维悬浮窗）
│   │   ├── infra/         # WGC 三缓冲捕获、WindMouse 拟人键鼠、UAC 提权、全局热键
│   │   ├── perception/    # YOLO + ArcFace + DeepMetric + 星级模板 + PP-OCRv4 感知流水线
│   │   ├── season/        # 赛季 S2 (V4.7) SSOT 资产库、阵容码、攻略/环境/策略匹配
│   │   ├── decision/      # 单一主C锁定、弹性竞价调度、装备/站位/经济引擎与 40 维 ML 排序器
│   │   ├── state_machine/ # 机会式状态机、高优弹窗即时抢占、进度看门狗与模块化弹窗节点
│   │   └── ml/            # 40 维账号无关阵容排序器训练与 ONNX 导出管线
│   ├── docs/              # 架构总览、全局设置手册、桌面端扩展接口与装备合成树速查
│   ├── api/ & web/ & desktop/  # FastAPI 后端、Web 调参看板、Tauri v2 + React 桌面客户端
│   ├── cw.cmd / cw_admin.cmd / cw_overlay.cmd  # CLI / UAC 管理员守护 / 置顶思维悬浮窗一键入口
│   └── tests/             # 单元、集成、契约与极端压力测试套件
├── cli_plugin/             # 独立外部 Agent 插件包（便携 CLI + DSH 原生 Cordis 插件，零硬编码路径）
│   ├── bridge.py / cw.cmd / cw.ps1 / cw_admin.cmd / cw_overlay.cmd
│   └── dsh/                # DSH 原生插件源码 (`dsh-currency-wars`, 7 个 cw_* 工具) + install_dsh_plugin.mjs + SKILL.md
└── YOLO/                  # 视觉感知与特征度量底座
    ├── .venv/             # 全仓统一 Python 3.11.9 虚拟环境（不入 Git）
    ├── runs/my_model/weights/  # 生产 YOLOv11 15 分类权重 (best.onnx / best.pt)
    ├── deep_metric/       # L2 ArcFace ONNX 分类器 + DINOv2 / MobileNetV3 检索与图库
    └── rapid_ocr/         # 飞桨 PP-OCRv4 本地 ONNX 文本与数字识别
```

---

## 2. 三种使用方式

### 方式一：AI Agent 决策插件（Antigravity CLI / DeepSeek Harness 原生工具）
将视觉感知与拟人键鼠执行封装在本地回环守护进程（`127.0.0.1:18766`，单帧 `< 150ms`；与桌面端 FastAPI 后端 `18765` 端口隔离），由外部 AI Agent 专注决策层：
- **一键管理员守护进程（官方 Windows UAC 提权，宿主保持普通权限）**：运行 `autochess/cw_admin.cmd` 或 `cw daemon start`
- **一键打开置顶 Agent 思维悬浮窗（不抢焦点、防截屏遮挡、`Ctrl+Shift+T` 穿透）**：运行 `autochess/cw_overlay.cmd` 或 `cw overlay open`
- **安装/同步 DSH 原生插件（7 个原生工具 `cw_status` / `cw_daemon` / `cw_config` / `cw_observe` / `cw_act` / `cw_query` / `cw_overlay`）**：
  ```powershell
  node A:\StarRailAutoChess\cli_plugin\dsh\install_dsh_plugin.mjs
  ```

### 方式二：Tauri v2 桌面客户端（全自动内置引擎）
双击运行 `autochess/start_desktop.bat`，或从根目录启动发布包 `currency-war-desktop.exe`（自动联动 `autochess/api_server.py` 与游戏右上角穿透 HUD）。

### 方式三：命令行与测试验证
```powershell
cd A:\StarRailAutoChess\autochess
$env:PYTHONUTF8 = "1"

# 健康检查 / 单帧识别
..\YOLO\.venv\Scripts\python.exe main.py --status
..\YOLO\.venv\Scripts\python.exe main.py --now

# 运行全量契约与 Agent 接口回归测试
..\YOLO\.venv\Scripts\python.exe -m pytest -q tests/unit/test_agent_bridge_cli.py tests/contract
```

---

## 3. 核心文档导航

- **【必读】设计思想与对齐要求**：[docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md](docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md)
- **Git 规范与工作区指南**：[docs/GIT_AND_WORKSPACE_GUIDE.md](docs/GIT_AND_WORKSPACE_GUIDE.md)
- **决策中枢与 Agent 插件文档**：[autochess/README.md](autochess/README.md)
- **系统架构总览**：[autochess/docs/architecture_overview.md](autochess/docs/architecture_overview.md)
- **全局参数与设置手册**：[autochess/docs/settings_guide.md](autochess/docs/settings_guide.md)
- **视觉感知底座文档**：[YOLO/README.md](YOLO/README.md) · [对外接口规范](YOLO/docs/external_interfaces.md)
- **模型重训交接**：[YOLOv11 15 类](docs/RETRAIN_HANDOFF_YOLO_V15.md) · [ArcFace v2](docs/RETRAIN_HANDOFF_ARCFACE_V2.md)
- **测试套件说明**：[autochess/tests/README.md](autochess/tests/README.md)

---

## 4. Git 追踪策略摘要

- **已追踪**：`autochess/` 与 `YOLO/` 全部源码、配置、文档、测试、图库资产及生产推理模型（YOLOv11 `best.{onnx,pt}`、ArcFace `arcface_slot_classifier.onnx`、DeepMetric `dinov2_vits14.onnx` / `metric_mobilenetv3.onnx`、PP-OCRv4 `*.onnx`、40 维 ML 排序器 `lineup_ranker.onnx`）。
- **已忽略**：虚拟环境（`.venv/`）、训练原始图片与压缩包（`my_dataset/images/`、`*.zip`）、历史训练归档与 checkpoint（`runs/archive/`、`YOLO/deep_metric/runs/`）、运行时截图与日志（`autochess/captures/`、`autochess/logs/`、`autochess/shot_*.png`）、桌面端构建产物（`desktop/node_modules/`、`desktop/src-tauri/target/`）以及个人规则笔记（`autochess/data/user_special_rule_notes.json`）。
