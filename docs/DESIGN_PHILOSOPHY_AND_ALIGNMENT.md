# StarRailAutoChess 项目设计思想与核心对齐要求 (Design Philosophy & Alignment Spec)

> **适用仓库**：`<repo_root>`（`autochess/` + `YOLO/` 统一 Monorepo，GitHub 仓库 `HIJKkds/HSR-CurrencyWars-cli`）  
> **适用赛季**：《崩坏：星穹铁道》「货币战争：入画奇航」S2（V4.7）  
> **更新日期**：2026-11-29  
> **文档定位**：本文件是项目当前的**最高架构设计原则与玩法/工程对齐规范（Alignment SSOT）**。无论是人类开发者维护代码，还是外部 AI Agent（Antigravity / DeepSeek Harness 等）通过插件接管对局，都应严格遵循以下约束。

---

## 1. 核心设计思想（Design Philosophy）

### 1.1 纯视觉非侵入 + 最小权限边界
- **零内存读取 / 零协议拦截**：系统完全依赖 Windows 窗口画面捕获（WGC / BitBlt）、多模态本地推理与 Win32 `SendInput` + WindMouse 拟人键鼠输入完成闭环，不触碰游戏内存或网络封包。
- **最小 UAC 提权边界**：由于《崩坏：星穹铁道》以管理员权限运行并受 Windows UIPI 隔离，项目**仅对本地回环常驻守护进程（`127.0.0.1:18766`，与桌面端 `18765` 隔离）**通过 Windows 官方 `ShellExecuteW(..., "runas", ...)` 弹出标准 UAC 请求管理员权限（绝不绕过 UAC）。Antigravity、DSH 等上层宿主始终保持普通用户权限运行。

### 1.2 双轨架构：自治引擎与 Agent 插件彻底解耦
系统同时支持两种运行范式，并共享同一套视觉感知、赛季 SSOT 数据与安全执行底座：
1. **自治对局引擎（内置状态机 + 58 维双头策略模型 + 场景理解路由器）**：由 `autochess/core/state_machine/`、`autochess/core/decision/` 与统一 Tauri v2 桌面端（`autochess/desktop/` + `autochess/api/`）构成，适合全自动托管与后台挂机。策略层由 `lineup_ranker.onnx` 驱动，状态/交互理解层正通过 **Agent → 本地模型蒸馏飞轮** 逐步从 `state_rules.py` 演进为 `screen_state_router.onnx`（详见 [SCREEN_STATE_ROUTER_ARCHITECTURE.md](SCREEN_STATE_ROUTER_ARCHITECTURE.md)）。
2. **外部 AI Agent 决策接口层（`autochess/core/agent_bridge/`）**：
   - **插件负责「眼与手」**：截屏、YOLO + ArcFace + DeepMetric + 星级模板 + PP-OCRv4 全套视觉感知、多模态状态判定、语义句柄映射（`front:i` / `back:i` / `bench:i` / `shop:i` / `bag:i` / `card:i` / `btn:*`）、赛季知识库只读查询与拟人键鼠操控。
   - **Agent 负责「大脑」**：只消费紧凑 JSON 快照并下发语义动作（支持 `observe_after` 与原子 `batch`），通过常驻本地守护进程实现零冷启动（单帧 `< 150ms`），同时原生适配 **Antigravity CLI 插件（`currency-wars-cli`）** 与 **DeepSeek Harness 原生 Cordis 插件（`dsh-currency-wars`，7 个原生 `cw_*` 工具）**。

### 1.3 人机透明协作：置顶思维悬浮窗（玩家可见、视觉隐身）
- 接管对局时游戏窗口必须始终置顶，玩家无法看到背后的对话界面。为此提供独立 PyQt6 置顶悬浮窗（`core/agent_bridge/overlay.py`）：
  - **不抢焦点**：`WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` + `Qt.WindowDoesNotAcceptFocus`，保证游戏前台焦点不丢失；
  - **防视觉遮挡**：启用 Windows `SetWindowDisplayAffinity(..., WDA_EXCLUDEFROMCAPTURE)`，玩家肉眼清晰可见，但 YOLO / OCR 截屏完全看不到本悬浮窗；
  - **轻量主动播报**：通过 `cw_overlay(command="say")` 或 `cw_act(..., thought="...", next_plan="...")`，引导 Agent 用 **1~3 句简洁思路**主动说明当前判断与「接下来想做什么」，做到操作过程透明可解释，同时支持 `Ctrl+Shift+T` 全局一键鼠标穿透。

### 1.4 数据驱动与单一事实来源（SSOT）
- 角色费用、多羁绊/独立羁绊、站位属性（仅前排/仅后排/前后排均可）、装备合成配方、官方高权攻略、投资环境与策略均由 `autochess/data/` 与 `autochess/core/season/` 统一驱动。
- **禁止臆测数值**：无论是内置策略还是外部 Agent，查询角色/羁绊/装备/配方一律走 SSOT 接口（`cw query` / `cw_query`），禁止硬编码或凭记忆猜测。

---

## 2. 视觉感知与防误判对齐要求

| 维度 | 当前对齐标准 | 关键实现模块 |
| :--- | :--- | :--- |
| **多级识别漏斗** | L1 YOLOv11 15 分类定位 (`best.onnx`) → L2 ArcFace ONNX (`arcface_slot_classifier.onnx`) + DeepMetric (`dinov2_vits14.onnx` / `metric_mobilenetv3.onnx`) + 星级模板 + PP-OCRv4。 | `YOLO/runs/my_model/weights/best.onnx`<br>`YOLO/deep_metric/arcface_onnx.py`<br>`autochess/core/perception/recognizer.py` |
| **非英雄物体隔离** | 武装箱（`jjwzx` 进阶武装箱 / `jywzx` 简易武装箱）、星徽盲袋、聘用书等可点击道具严禁被误识别为英雄角色或计入羁绊/备战英雄数。 | `autochess/core/perception/_recognizer/slot_metric_matcher.py`<br>`autochess/core/decision/mechanics/ledger_sync.py` |
| **防 OCR 局部误劫持** | 商店卡牌下方携带的羁绊词条（如「奇兽花园」）严禁触发模态窗/羁绊选择状态劫持；模态窗判定需结合“弹窗大标题 + 卡片结构先验 + 确认按钮/位置特征”综合裁决。 | `autochess/core/state_machine/_scorer/state_rules.py`<br>`autochess/core/perception/_recognizer/card_structural_priors.py`<br>`autochess/core/state_machine/nodes/modals/chimera_garden.py` |
| **未知/新界面 OCR 兜底** | 对奇遇伙伴（如三月兔）、特殊多选商店（如【开拓商店】）等视觉模板外场景，必须支持 OCR 标题与按钮兜底判定，避免陷入 `unknown` 死等。 | `autochess/core/state_machine/nodes/special_multi_select_node.py`<br>`autochess/core/state_machine/nodes/modals/train_shop.py` |
| **时域防抖与自愈** | 引入 `SlotTemporalTracker` 过滤单帧特效遮挡与星级闪烁，台账与视觉冲突时通过贝叶斯/连续帧仲裁自愈。 | `autochess/core/perception/_recognizer/slot_temporal_tracker.py`<br>`autochess/core/decision/board_ledger.py` |

---

## 3. 玩法与策略决策对齐要求（Hard Gameplay Rules）

以下是经过实盘对局反复校准的**强制策略对齐条款**，内置决策引擎与外部 Agent 均须遵守：

### 3.1 单一主 C 与阵容承诺（Single-Carry Commitment）
1. **单核聚焦**：每局只锁定 **1 位核心主 C** 及其对应的官方高权攻略（或相近羁绊分支），确定方向后持续向该目标体系靠拢，中途尽量不大幅转阵。
2. **抑制无关主 C 堆砌**：不禁止携带其他具有主 C 标签的角色作为过渡或同羁绊协同，但严禁上阵过多与本局主 C 羁绊无相关性的纯主 C 抢占人口与经济。
3. **准确区分主 C 与功能/辅助角色**：例如 **翡翠、帕姆王** 等属于功能/辅助/副协同定位，不应被错误选为全队唯一主 C；高价值辅助角色优先级高于纯凑数低效羁绊挂件。

### 3.2 站位铁律（Frontline Carry & Yielding）
1. **主 C 优先前排**：只要本局指定主 C 支持站前排，必须尽量将其部署在前排核心输出位。
2. **灵活角色让位机制**：同时支持前排与后排的灵活角色，在前排槽位紧张时必须主动给「仅能位于前排」的角色让位（调往后排），确保仅前排单位不因没位置而滞留备战席。

### 3.3 主角光环聚焦（Protagonist Halo Guard）
- 主角光环仅授予本局核心阵容内的关键角色（优先主 C 及核心体系组件）。
- **严禁浪费**：即使场上刷出了某位“用来凑羁绊的无关过渡角色”的专属适配主角光环，也不得将光环给它。

### 3.4 装备分配铁律（Equipment Alignment）
1. **主 C 优先留装（Carry-First Reserve）**：
   - 备战区或背包里的散件与成装必须优先留给阵容核心主 C 及主力角色（等待合成主 C 神装）。
   - **禁止为了清空备用装备栏**就把高价值输出/通用散件随意穿给凑数辅助（仅限只能给辅助凑功能的简易辅助装例外）。
2. **随便骰子零装备铁律（Random Dice Empty-Slot Rule）**：
   - `随便骰子` 与 `随便骰子·特权` **仅允许穿戴给当前装备数为 0 的角色**；
   - 只要目标角色身上已经装备了**任意 1 件装备**（无论散件、成装还是星徽），都无法/严禁对其使用随便骰子。

### 3.5 经济、血量与 ML 排序对齐
1. **低血量激进止血**：生命值偏低时（`economy_willingness.py` 动态曲线），显著提高金币花费倾向（提前搜牌提质量、拉人口补战力），不再死守 50 金币吃利息导致带钱出局。
2. **账号无关 40 维 ML 排序器（`lineup_ranker.onnx`）**：
   - 模型特征 strictly 账号无关（不依赖玩家个人练度），聚焦阵容协同、辅助/主 C 角色定位、羁绊推进、经济阶段与陷阱牌惩罚；
   - 当前基线指标：`val_ndcg3 = 0.9537`、`val_top1 = 0.9647`、`trap_avoid = 99.85%`、`onnx_max_abs_diff = 1.9e-06`。
3. **特殊机制主动利用**：
   - 主动监测并打开左上角**列车商店（`slot_special_shop` / 开拓商店）**，不漏领免费/高性价比奇遇与商店奖励；
   - 针对高危词缀（如「沉重脚步」等受击推条机制），优先通过拉高质量/前排坦度与关键辅助稳血。

---

## 4. 状态流转、防卡死与安全护栏对齐要求

### 4.1 从“死板顺序”升级为“弹性机会式调度”
- **禁止僵化串联**：备战阶段不再强制按固定顺序一步卡死全盘，而是由 `BidScheduler` 按当前实时局面与优先级动态竞价调度：
  1. 最高优：弹窗即时抢占（`modal_guard.py` 拦截奇美拉、茶歇、补给、列车商店、装备多选、主角光环等）；
  2. 高优：拾取晶矿、开启武装箱/盲袋、**备战席满时先腾空/合成/上场解死锁**（杜绝“买牌 → 备战席满 → 卖出刚买新卡”的无限循环）；
  3. 常规：打开列车商店、买牌/刷店/买经验、主 C 优先布阵与让位、主 C 优先合装穿装；
  4. 终结：确认无高价值待办且 `hud.in_action == False` 后点击出战。
- **进度看门狗（`ProgressWatchdog`）**：连续多轮画面与台账无有效推进时触发分级脱困（安全空位点击 / 收起弹窗 / 重新识别 / 跳过卡死动作）。

### 4.2 不可逾越的安全与工程红线
1. **行动中禁点出战**：`hud.in_action == True`（如「敌方行动中 / 我方行动中」）时，操控层必须拦截 `battle` 点击。
2. **物理急停熔断**：用户按下 `Shift + Esc` 或将鼠标移至屏幕极左上角 `(<=2, <=2)` 时，立即抛出 `emergency_abort` 并释放所有键鼠动作。
3. **受保护业务数据红线**：严禁在未经明确批准的情况下修改或覆写以下核心规则与个人配置资产：
   - `autochess/data/role_classifications.json`
   - `autochess/data/bond_classifications.json`
   - `autochess/data/user_special_rule_notes.json`
4. **契约与回归门禁**：任何涉及核心逻辑、感知、插件或决策的改动，提交前必须保证：
   - `autochess/tests/contract` 100% 通过；
   - 相关 `autochess/tests/unit` 回归套件 0 失败；
   - 修改 DSH 插件后必须运行 `node cli_plugin/dsh/install_dsh_plugin.mjs` 同步至 `desktop` / `headless` / `web` 三个 profile 及 `~/.agents/skills/currency-wars-cli/SKILL.md`。

---

## 5. 文档导航索引

- 仓库总览与快速入口：[../README.md](../README.md)
- Git 规范、模型追踪与工作区切换：[GIT_AND_WORKSPACE_GUIDE.md](GIT_AND_WORKSPACE_GUIDE.md)
- 决策与控制中枢说明：[../autochess/README.md](../autochess/README.md)
- 视觉感知底座说明：[../YOLO/README.md](../YOLO/README.md)
- 模型重训交接手册：[RETRAIN_HANDOFF_YOLO_V15.md](RETRAIN_HANDOFF_YOLO_V15.md)、[RETRAIN_HANDOFF_ARCFACE_V2.md](RETRAIN_HANDOFF_ARCFACE_V2.md)
- 双模式场景理解路由器与 Agent 蒸馏演进路线：[SCREEN_STATE_ROUTER_ARCHITECTURE.md](SCREEN_STATE_ROUTER_ARCHITECTURE.md)
