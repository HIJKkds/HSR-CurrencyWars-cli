# 《崩坏：星穹铁道》「货币战争：入画奇航」战术决策中枢与 Agent 插件 (`autochess/`)

> **版本**：`v3.5 Agent-Ready Dual-Track Architecture`（S2 入画奇航 · V4.7）  
> **更新日期**：2026-11-29  
> **运行环境**：Windows 10/11 x64 · Python 3.11.9（`../YOLO/.venv`）  
> **设计思想与对齐规范**：[`../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md)  
> **视觉底座**：[`../YOLO/README.md`](../YOLO/README.md)

---

## 1. 架构定位（双轨并行）

`autochess/` 是纯视觉、非侵入式《崩坏：星穹铁道》货币战争控制中枢，当前支持**双轨运行**：

1. **全自动内置引擎**：Tauri v2 + React 桌面端（`desktop/`）+ FastAPI 后端（`api/`）+ 机会式弹性状态机（`core/state_machine/`）+ 40 维账号无关 ML 排序器（`lineup_ranker.onnx`）。
2. **外部 AI Agent 视觉与操控接口层（`core/agent_bridge/`）**：
   - 插件负责截屏、YOLO + ArcFace + DeepMetric + 星级模板 + PP-OCRv4 全套视觉感知、结构化 JSON 序列化、语义句柄映射、赛季 SSOT 查询与拟人键鼠操控；
   - 外部 Agent（Antigravity / DeepSeek Harness 等）仅负责决策层，通过本地常驻回环守护进程（`127.0.0.1:18766`）实现单帧 `< 150ms` 零冷启动交互；
   - 仅守护进程按需通过 Windows 官方 UAC（`ShellExecuteW("runas")`）提权为管理员，宿主保持普通权限；
   - 配套独立置顶 **Agent 思维悬浮窗**（`core/agent_bridge/overlay.py`，不抢游戏焦点、`WDA_EXCLUDEFROMCAPTURE` 防截屏遮挡、`Ctrl+Shift+T` 切换穿透）。

```mermaid
flowchart LR
    Game["《崩坏：星穹铁道》窗口"] -->|WGC / BitBlt 零侵入捕获| Vision["多模态感知层\nYOLOv11 15类 + ArcFace ONNX\n+ DeepMetric + PP-OCRv4 + 时域防抖"]
    Vision --> TrackA["轨1: 内置自治引擎\nBidScheduler + ModalGuard\n+ SingleCarry + 40维ML"]
    Vision --> TrackB["轨2: Agent Bridge 本地守护进程\n127.0.0.1:18766 (UAC 管理员)"]
    TrackB <--> Agent["外部 AI Agent\nAntigravity CLI (cw) / DSH (cw_*)"]
    TrackB -.->|HTTP Feed / 文件兜底| Overlay["PyQt6 独立置顶思维悬浮窗\n不抢焦点 · 防截屏遮挡"]
    TrackA --> Exec["Win32 SendInput + WindMouse\n前台守护 + Shift+ESC 硬熔断"]
    TrackB --> Exec
    Exec -->|拟人键鼠输入| Game
```

---

## 2. 快速启动指南

### 2.1 AI Agent 插件模式（Antigravity CLI / DSH 原生工具）

```powershell
$CW = "A:\StarRailAutoChess\autochess\cw.cmd"

# 1. 启动本地常驻守护进程（实机模式自动触发 Windows 官方 UAC 提权，--overlay 同步打开思维悬浮窗）
& $CW daemon start --overlay
# 或直接双击/运行一键脚本：
#   autochess/cw_admin.cmd    -> UAC 管理员守护进程
#   autochess/cw_overlay.cmd  -> 独立置顶 Agent 思维悬浮窗

# 2. 演练模式（不触发 UAC，不发送真实键鼠输入）
& $CW daemon start --dry-run

# 3. 获取结构化局面快照与只读参考评分
& $CW observe --with-hints

# 4. 执行语义动作（支持内联思考链推送与动作后自动再观测）
& $CW act --thought "补连击核心" --next-plan "留30金币吃息，优先合主C装备" buy --index 0 --observe-after
& $CW act deploy --bench 0 --to front --observe-after
& $CW act equip --bag 0 --to front:0 --observe-after
& $CW act battle

# 5. 单独向悬浮窗播报思考链与下一步思路
& $CW overlay say --thinking "2-3有42金币，差1张开4连击" --plan "买下刻律德菈并给主C合武器大师"

# 6. 查询赛季 SSOT 知识库（禁止臆测）
& $CW query role 阿格莱雅
& $CW query bond 连击
& $CW query recipe 折叠小刀
& $CW query guides --bond 连击 --limit 5

# 7. 结束关闭
& $CW daemon stop
& $CW overlay close
```

**安装/同步 DeepSeek Harness (DSH) 原生插件（`dsh-currency-wars`）**：
```powershell
node A:\StarRailAutoChess\autochess\dsh_plugin\install_dsh_plugin.mjs
```
同步后在 DSH 中直接提供 7 个原生工具：`cw_status`、`cw_daemon`、`cw_config`、`cw_observe`、`cw_act`、`cw_query`、`cw_overlay`，并同步技能到 `~/.agents/skills/currency-wars-cli/SKILL.md`。

### 2.2 Tauri v2 桌面客户端（全自动引擎）
- 双击 [`start_desktop.bat`](start_desktop.bat) 启动桌面客户端 + FastAPI 后端（`api_server.py`）+ 游戏右上角穿透 HUD；
- 全局快捷键：`F7` 暂停/继续、`F9` HUD 切换、`Shift + Esc` 物理急停熔断（移至屏幕极左上角 `(<=2, <=2)` 同样触发熔断）。

### 2.3 Web 调参看板与 `main.py` CLI
```powershell
cd A:\StarRailAutoChess\autochess
$env:PYTHONUTF8 = "1"
$PY = "..\YOLO\.venv\Scripts\python.exe"

& $PY main.py --status                      # 环境与模型体检
& $PY main.py --now                         # 单帧抓拍识别与标注报告
& $PY main.py --war --no-dry-run            # 启动全自动状态机对局
& $PY main.py --web --port 5000             # 启动 Web 决策/权重调参看板
& $PY main.py --validate-season             # 静态校验赛季资产与合成闭合度
```

---

## 3. 核心目录结构

```text
autochess/
├── cw.cmd / cw_admin.cmd / cw_overlay.cmd   # Agent CLI / UAC 提权守护 / 置顶思维悬浮窗快捷入口
├── main.py / api_server.py / start_desktop.bat
├── core/
│   ├── agent_bridge/      # Agent 接口层（protocol / runtime / daemon / cli / overlay / overlay_feed）
│   ├── infra/             # WGC 三缓冲捕获、WindMouse、UAC 提权、DPI 坐标换算、全局热键
│   ├── perception/        # LiveGameRecognizer、ArcFace + DeepMetric 融合、星级模板、时域防抖、结构先验
│   ├── season/            # S2 (V4.7) SSOT 资产加载、策略/环境模糊匹配、阵容码、推荐器
│   ├── decision/          # 单一主C锁定 (lineup_commitment)、弹性竞价 (bid_scheduler)、
│   │                      # 站位让位 (placement_engine)、主C留装与随便骰子规则 (equipment_engine)、
│   │                      # 低血量花费曲线 (economy_willingness)、40维 ML 评分器 (lineup_model_scorer)
│   ├── state_machine/     # 星型仲裁器、高优弹窗抢占 (modal_guard)、进度看门狗 (progress_watchdog)、
│   │                      # 模块化节点与弹窗处理器 (train_shop / chimera_garden / dreamweave / galaxy_ranger 等)
│   ├── ml/                # 40 维账号无关阵容排序器特征抽取、数据集构造与 ONNX 训练导出
│   └── telemetry/         # 局内遥测与战报导出
├── dsh_plugin/            # DSH 原生 Cordis 插件源码、安装器与 SKILL.md
├── api/ & web/ & desktop/ # FastAPI 后端、Flask 调参看板、Tauri v2 + React 桌面客户端
├── data/                  # 声明式赛季规则、攻略/环境/策略表、权重配置与 lineup_ranker.onnx
├── docs/                  # 专项技术分析、压力测试与差距报告
└── tests/                 # unit / integration / contract / perf 测试套件
```

---

## 4. 核心玩法与安全约束（速查）

完整条款请参阅 [`../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md)：
- **单一主 C 锁定**：认准 1 名主 C 及攻略方向持续靠拢；区分主 C 与辅助/功能角色（如翡翠、帕姆王非核心主 C）；
- **站位铁律**：主 C 能前排则优先前排，前后排均可角色主动给仅前排角色让位；
- **主角光环与留装**：主角光环不给无关凑数角色；高价值装备优先留给主 C，不为了清背包乱塞给辅助；
- **随便骰子铁律**：`随便骰子` / `随便骰子·特权` 仅允许穿戴给 **0 件装备** 的角色；
- **低血量止血与防卡死**：低血量提高搜牌/拉人口花费倾向；弹性竞价调度 + 备战席满先腾空解死锁 + 主动打开列车商店；
- **安全红线**：`hud.in_action` 行动中禁点出战；`Shift + Esc` 或极左上角 `(<=2, <=2)` 立即触发 `emergency_abort`。

---

## 5. 测试与回归基线

```powershell
cd A:\StarRailAutoChess\autochess
$env:PYTHONUTF8 = "1"

# 契约 + Agent 接口/UAC/悬浮窗全闭环回归
..\YOLO\.venv\Scripts\python.exe -m pytest -q tests/unit/test_agent_bridge_cli.py tests/contract

# 全量单元测试
..\YOLO\.venv\Scripts\python.exe -m pytest -q tests/unit
```
