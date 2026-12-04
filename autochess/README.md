# 《崩坏：星穹铁道》货币战争决策中枢与桌面端（`autochess/`）

> **赛季版本**：S2「入画奇航」（V4.7） · **运行环境**：Windows 10/11 x64 · Python 3.11.9（`../YOLO/.venv`）  
> **全项目导读**：[`../docs/PROJECT_GUIDE.md`](../docs/PROJECT_GUIDE.md) · **玩法对齐规范**：[`../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md)

---

## 1. 架构定位（唯一受控后端 + 双轨运行）

`autochess/` 是整个项目的业务大脑与桌面控制台，由 **Tauri v2 桌面端** 统一托管唯一的 FastAPI 后端（`127.0.0.1:18765`）与游戏右上角透明穿透 HUD，同时支撑两条决策轨道：

1. **内置全自动引擎**：机会式弹性状态机（`core/state_machine/`）+ 单一主 C / 经济 / 站位 / 装备引擎（`core/decision/`）+ 40 维账号无关 ML 阵容排序器（`lineup_ranker.onnx`）。
2. **外部 AI Agent 接口层（`core/agent_bridge/`）**：挂载在统一后端 `/api/v1/agent` 下，配合 [`../cli_plugin/`](../cli_plugin/README.md) 提供 8 个原生工具、17 类 SSOT 查询与 28 种语义动作；思考链与行动计划通过 WebSocket 实时推送到游戏右上角 Tauri HUD（全穿透、失焦不隐、防截屏遮挡、`F9` 显隐）。
3. **可选 Rust 原生加速（`core/infra/_native_hook.py`）**：设置 `CW_USE_NATIVE_DATAPLANE=1` 并启动 [`../cw-core/`](../cw-core/README.md) 的 `cw_native_svc` 后，窗口几何、抓帧与键鼠注入自动走命名管道加速；未启动时零成本回退纯 Python 实现（`FUSED` 急停状态严禁回退）。

---

## 2. 快速启动

### 方式一：Tauri v2 桌面端（推荐）
双击 [`start_desktop.bat`](start_desktop.bat) 或启动 `currency-war-desktop.exe`：
- 自动托管 `api_server.py`（`127.0.0.1:18765`）与游戏右上角穿透 HUD；
- 快捷键：`F7` 暂停/继续、`F9` 切换 HUD、`Shift + Esc` 物理急停熔断（光标移至屏幕极左上角同样熔断）。

### 方式二：搭配外部 AI Agent（CLI / DSH / Antigravity）
保持桌面端开启后，直接通过便携入口 `..\cli_plugin\cw.cmd` 调用（完整命令与禁读图纪律见 [`../cli_plugin/README.md`](../cli_plugin/README.md)）：

```powershell
$CW = "..\cli_plugin\cw.cmd"
& $CW status --lite
& $CW observe --with-hints
& $CW act buy --index 0 --observe-after
& $CW query role 阿格莱雅
```

### 方式三：命令行体检、单帧识别与调参看板
```powershell
$env:PYTHONUTF8 = "1"
$PY = "..\YOLO\.venv\Scripts\python.exe"

& $PY main.py --status              # 环境与模型体检
& $PY main.py --now                 # 单帧抓拍识别与标注报告
& $PY main.py --war --no-dry-run    # 启动全自动状态机对局
& $PY main.py --web --port 5000     # 启动 Web 调参看板
& $PY main.py --validate-season     # 静态校验赛季资产与合成闭合度
```

---

## 3. 核心目录结构

```text
autochess/
├── main.py / api_server.py / start_desktop.bat
├── core/
│   ├── agent_bridge/      # Agent 接口层（协议、运行时、路由、HUD 推流）
│   ├── infra/             # 截屏、WindMouse 键鼠、UAC 提权、DPI 坐标、全局热键、Rust 数据面挂钩
│   ├── perception/        # YOLO + ArcFace + DeepMetric + 星级模板 + PP-OCRv4 融合感知
│   ├── season/            # S2 (V4.7) SSOT 资产加载、攻略/环境/策略匹配、阵容码
│   ├── decision/          # 主 C 锁定、弹性竞价、站位让位、装备/随便骰子规则、低血量经济、40 维 ML 排序
│   ├── state_machine/     # 状态机、高优弹窗抢占、进度看门狗、各类弹窗处理器
│   ├── ml/                # 40 维阵容排序器特征抽取、训练与 ONNX 导出
│   └── telemetry/         # 局内遥测与战报导出
├── api/ & web/ & desktop/ # FastAPI 后端、Web 调参看板、Tauri v2 + React 桌面客户端
├── data/                  # 声明式赛季规则、攻略/环境/策略表、权重配置与 lineup_ranker.onnx
├── docs/                  # 架构总览、桌面端架构、全局设置手册与装备合成树速查
└── tests/                 # unit / integration / contract / perf 测试套件
```

---

## 4. 测试验证

```powershell
$env:PYTHONUTF8 = "1"
..\YOLO\.venv\Scripts\python.exe -m pytest -q tests/unit tests/contract
```

更多细节请参阅 [`docs/architecture_overview.md`](docs/architecture_overview.md)、[`docs/settings_guide.md`](docs/settings_guide.md) 与 [`tests/README.md`](tests/README.md)。
