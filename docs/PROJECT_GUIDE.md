# StarRailAutoChess 全项目综合说明手册

这份手册把仓库里分散在架构、设计原则、插件、Rust 数据面、仿真器与开发规范中的核心信息整合成一篇通俗易懂的导读。看完这篇文档，你就能清楚**每个模块负责什么、数据怎么流转、怎么安全运行、以及去哪改代码**。

---

## 1. 这个项目是什么？

这是一个面向《崩坏：星穹铁道》**「货币战争：入画奇航」（S2 / V4.7）** 的纯视觉、非侵入式自动化与 AI 决策研究平台。
不读游戏内存、不改游戏文件，完全通过**截屏 → 视觉识别 → 战术决策 → 拟人键鼠操作**完成整局对局，同时配套一套**脱离游戏运行的离线仿真器**用于算法验证与自迭代。

---

## 2. 六大模块各司其职

| 模块 | 语言 | 核心职责 | 一句话理解 |
| --- | --- | --- | --- |
| `YOLO/` | Python / ONNX | YOLOv11 15 类框检测 + ArcFace 槽位识别 + 64×64 空槽头 + DeepMetric 图库检索 + PP-OCRv4 文字识别 | **“眼睛”**：把游戏截图变成结构化画面元素 |
| `cw-core/` | Rust | Win32 窗口探测、16:9 0px 坐标换算、无锁三缓冲截屏、WindMouse 拟人输入、ONNX 热路径、命名管道服务 | **“手脚 + 神经反射”**：低延迟、强安全边界的底层数据面 |
| `autochess/` | Python / FastAPI / Tauri v2 + React | 感知融合、ScreenStateRouter v3、状态机、经济/站位/装备/主 C 决策引擎、58 维双头 ML 排序与经济模型、统一后端（`18765`）与原生 React 桌面端（含内置 Studio） | **“大脑 + 控制台”**：管全局决策、桌面操作、Studio 配置和状态托管 |
| `cli_plugin/` | Python / Node.js | 便携 CLI（`cw.cmd`）、DeepSeek Harness 原生插件（8 个 `cw_*` 工具）、Antigravity 技能包 | **“外接大脑接口”**：让外部大模型直接看局势、做决策、下指令 |
| `cw_sim/` | 纯 Python 标准库 | 独立无头仿真环境（经济/卡池/晶矿/9 类节点/双轴战斗公式/DNA 进化/自博弈） | **“练功房”**：每秒跑数十局，低成本做策略 A/B 和训练数据生成 |
| `contract/` | JSON Schema | `cw-bridge.v1.json` 跨语言契约 | **“通用字典”**：保证 Python、Rust、Node 三端字段与语义一致 |

---

## 3. 两种运行模式是怎么工作的？

整个系统采用**唯一受控后端（`127.0.0.1:18765`）**架构，避免多进程抢焦点和端口冲突：

1. **内置全自动模式（桌面端）**
   - 打开桌面端（`autochess/start_desktop.bat` 或 `currency-war-desktop.exe`），由 Tauri v2 托管 FastAPI 后端和游戏右上角透明穿透 HUD。
   - 状态机按帧驱动：感知当前画面 → 高优弹窗抢占处理 → 经济/买牌/站位/合装决策 → 拟人键鼠执行。
2. **外部 AI Agent 模式（CLI / DSH / Antigravity）**
   - 复用桌面端托管的 `18765` 后端（接口前缀 `/api/v1/agent`），无需再起第二套守护进程。
   - **默认按需低速截屏**（`on_demand`），空闲 0% 截屏开销；95% 以上决策直接阅读紧凑 JSON 与 OCR，大幅节省 Token。
   - 实时把 Agent 的思考链与下一步计划推送到游戏右上角 Tauri HUD，**不抢游戏焦点、防截屏遮挡**（`WDA_EXCLUDEFROMCAPTURE`）。
   - 支持 **8 个原生工具**（`cw_status` / `cw_daemon` / `cw_observe` / `cw_act` / `cw_config` / `cw_query` / `cw_overlay` / `cw_coach`）、**19 类只读 SSOT 查询**（含 `playbook` 与 `prior`）和 **30 种语义动作**（含原子批量搜买 `roll_and_buy`）。

> 可选加速：设置环境变量 `CW_USE_NATIVE_DATAPLANE=1` 并运行 `cw_native_svc` 后，Python 侧的截屏、窗口几何与键鼠注入会通过 Windows 命名管道自动委托给 Rust `cw-core` 执行；若数据面未启动则零成本回退纯 Python 路径（急停 `FUSED` 状态除外，严禁回退）。

---

## 4. 安全与防失控机制

自动化直接操控键鼠，因此所有输入链路都遵循**默认安全（Fail-Safe）**原则：

1. **三路物理急停 + `FUSED` 锁存**
   - 按 `Shift + Esc`、按 `Pause/Break`、把鼠标甩到屏幕极左上角（`<= 2px`），或通过命名管道发送 `emergency_stop`，都会立刻触发急停并锁存 `FUSED` 状态。
   - 拖拽中途触发急停或游戏失焦时，只会在原地松开左键，**绝不瞬移到终点**；Python 挂钩遇到 `FUSED` 也会直接拒绝，不会回退本地点击。
   - 解除急停必须显式调用 `reset_abort`（CLI 需 `--confirm`）。
2. **`dry_run` 单调收紧**
   - 演练模式（只记录、不注入真实键鼠）只允许从 `false → true` 收紧，任何普通请求都不能把 `dry_run` 改回 `false`。
3. **前台守护与权限分离**
   - 桌面端界面以普通权限运行，仅在需要向管理员权限游戏注入输入时按需通过 Windows UAC 提权。
   - 实机点击、移动、拖拽每一步都校验游戏窗口是否在前台，切窗即停。
4. **管道安全与跨端契约**
   - `cw_native_svc` 命名管道使用 SDDL 严格限定仅 `SYSTEM` + 当前用户可访问，拒绝远程客户端，首次创建强制 `FILE_FLAG_FIRST_PIPE_INSTANCE` 防抢注，单行上限 32 MB 覆盖 1080p/1440p 原始帧。
5. **文本优先与自动战斗禁读图**
   - 处于自动战斗（`hud.auto_combat` / `hud.in_action` / `state.id == "combat"`）或画面波动期时，严禁截图读图，统一调用 `wait_until` 本地等待结束。

---

## 5. 核心玩法决策原则（速览）

- **单一主 C 锁定**：对局中期认准 1 名核心主 C 及对应攻略路线持续靠拢，区分主 C 与纯功能/辅助角色。
- **站位让位铁律**：主 C 能站前排时优先前排；前后排通用角色主动给“仅前排”角色让位。
- **装备留装与随便骰子规则**：高价值装备留给主 C，不为了清背包乱塞给辅助；`随便骰子` / `随便骰子·特权` 仅允许穿戴给 **0 件装备** 的角色。
- **低血量止血与防死锁**：低血量自动提高搜牌与拉人口意愿；备战席满时先腾空再操作，避免卡死。

详细条款见 [`DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](DESIGN_PHILOSOPHY_AND_ALIGNMENT.md) 与 [`autochess/docs/equipment_synthesis_tree.md`](../autochess/docs/equipment_synthesis_tree.md)。

---

## 6. 离线仿真与模型自迭代（`cw_sim/`）

当你不想开游戏、只想快速验证新经济曲线、羁绊权重或收集训练数据时，用 `cw_sim/`：

- **完全独立**：只依赖 Python 标准库和 `cw_sim/data/*.json`，不 import `autochess` 或 `torch`/`cv2`。
- **硬性机制锁死**：初始 Lv3、人口 = 等级、连胜 `+1/+2/+3` 无连败奖励、利息每 10 金 +1 上限 +5、分费卡池（5 费严格 9 张）、晶矿掉落与商店刷新异步独立、3★ 不再入池、卸装/溢出必回背包。
- **可选 Rust 加速**：编译 `cw-core` 的 `cw_sim_fast` 后由 `cw_sim/rust_bridge.py` 自动接管（`CW_SIM_BACKEND=auto|rust|python` 可强制后端），`--serve` 常驻 worker 省掉逐批次的进程启动与 bundle 解析；未编译时自动回退纯 Python 实现。
- **常用工作流**：
  1. 同步数据快照：`python cw_sim/sync_data.py --check`
  2. 社区样本校准：`python -m cw_sim.cli calibrate`
  3. 批量评测 / A/B 对照：`python -m cw_sim.cli bench` / `python -m cw_sim.cli ab`
  4. DNA 策略进化与轨迹导出：`python -m cw_sim.cli evolve` / `python -m cw_sim.cli export`

---

## 7. 开发、测试与 Git 协作速查

| 场景 | 推荐命令 |
| --- | --- |
| Rust 数据面单元测试 + 0px 几何对拍 + ONNX 实模型对拍 | `cd cw-core && cargo test` |
| Rust Windows 目标交叉检查（Linux 环境下） | `cd cw-core && cargo check --all-targets --target x86_64-pc-windows-gnu` |
| Python 全量回归、ML v2.2 与契约测试（138+ 用例） | `YOLO\.venv\Scripts\python.exe -m pytest autochess/tests -k "not test_mcp_server_and_installer_edge_cases" -q` |
| 原生 Tauri React 桌面端类型与单测 | `cd autochess/desktop && npx tsc --noEmit && npx vitest run` |
| 仿真器机制边界与自博弈测试 | `python -m unittest cw_sim.tests.test_cw_sim -v` |
| 校验赛季资产与合成闭合度 | `cd autochess && ..\YOLO\.venv\Scripts\python.exe main.py --validate-season` |

**Git 追踪原则**：源码、配置、文档、测试、图库资产与生产推理模型（`best.{onnx,pt}`、`arcface_slot_classifier.onnx`、`lineup_ranker.onnx` 等）纳入 Git；虚拟环境（`.venv/`）、训练原图、运行截图/日志、构建产物（`target/`、`node_modules/`）与个人笔记均已忽略。

---

## 8. 专题文档索引

需要深挖某个子系统细节时，直接查阅对应专题文档：

- **设计与规范**：[设计思想与对齐规范](DESIGN_PHILOSOPHY_AND_ALIGNMENT.md) · [Git 与工作区指南](GIT_AND_WORKSPACE_GUIDE.md) · [Agent Token 成本纪律](AGENT_COST_RULES.md)
- **后端与桌面端**：[系统架构总览](../autochess/docs/architecture_overview.md) · [桌面端架构](../autochess/docs/desktop_architecture.md) · [全局参数设置手册](../autochess/docs/settings_guide.md) · [工具链脚本指南](../autochess/tools/README.md)
- **Rust 数据面**：[`cw-core/README.md`](../cw-core/README.md)
- **视觉与模型重训**：[`YOLO/README.md`](../YOLO/README.md) · [YOLO 对外接口规范](../YOLO/docs/external_interfaces.md) · [ScreenStateRouter 架构](SCREEN_STATE_ROUTER_ARCHITECTURE.md) · [阵容排序模型 v2.2 重训交接](RETRAIN_HANDOFF_LINEUP_RANKER_V2.md) · [YOLOv11 15 类重训交接](RETRAIN_HANDOFF_YOLO_V15.md) · [ArcFace v2 重训交接](RETRAIN_HANDOFF_ARCFACE_V2.md) · [ArcFace 实机评测报告](../YOLO/deep_metric/BENCHMARK_REPORT.md)
- **仿真与公式**：[`cw_sim/README.md`](../cw_sim/README.md) · [双轴战斗近似公式](../cw_sim/COMBAT_FORMULA.md) · [机制边界审核](../cw_sim/REVIEW_MECHANICS.md) · [战斗与自博弈审核](../cw_sim/REVIEW_COMBAT_SELFPLAY.md)
