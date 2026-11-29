---
name: currency-wars-cli
description: >-
  Drive Honkai: Star Rail Currency Wars via the local vision & human-like input plugin (`dsh-currency-wars`
  native DSH tools `cw_*` or `cw.cmd` CLI). The plugin owns screen capture, YOLO/ArcFace/DeepMetric/OCR
  perception, board state JSON serialization, Season 2 SSOT lookup, and safe Win32 mouse/keyboard execution;
  you (the AI agent) focus purely on gameplay strategy and decision-making.
  触发场景：用户要求在 DSH/Antigravity 中观察、分析、建议或接管操控《崩坏：星穹铁道》货币战争对局。
---

# 货币战争（Currency Wars）视觉与操控插件使用指南（DSH + CLI 双适配）

## 职责边界

- **插件本身负责**：游戏窗口捕获（`StarRailCapture`）或离线图片读取、YOLO + L2 ArcFace ONNX + DeepMetric + 星级模板 + PaddleOCR 全套视觉识别、多模态状态分类、语义句柄映射（`front:i` / `back:i` / `bench:i` / `shop:i` / `bag:i` / `card:i` / `btn:*`）、Win32 `SendInput` + WindMouse 拟人键鼠操控（含 DPI 换算、前台守护与 `Shift+ESC` / 左上角物理熔断）与赛季 SSOT 只读知识库查询。
- **Agent 只负责决策层**：读取结构化 JSON 观测，自主决定阵容走向、经济节奏、买牌/刷店/升人口、前后排站位、装备分配与弹窗选择，下发语义化动作指令即可。

---

## 方式一：DSH 原生工具（优先使用，免 Shell 沙箱拦截）

安装 `dsh-currency-wars` 插件并重启/重载 DSH 后，直接调用 7 个原生工具：

1. **启动热守护进程与置顶思维悬浮窗（每局只需一次，后续单帧 `< 150ms`；实机模式自动触发 Windows UAC 管理员提权）**：
   - 实机接管（自动弹出 Windows UAC 请求管理员权限，DSH 本身无需管理员权限）：`cw_daemon(command="start")` 或 `cw_daemon(command="start", elevated=true)`
   - 打开独立置顶悬浮窗（浮在游戏画面之上、不抢焦点、对视觉截屏隐身防遮挡，支持 `Ctrl+Shift+T` 切换鼠标穿透）：`cw_overlay(command="open")`
   - 演练验证（默认不弹 UAC）：`cw_daemon(command="start", dry_run=true)`；确认后可调用 `cw_daemon(command="start", elevated=true)` 自动无缝升级为管理员守护进程，再 `cw_config(dry_run=false)`
   - `cw_status()` 查看游戏窗口、前台焦点、`admin: true/false`、悬浮窗与守护进程状态
2. **获取结构化当前画面**：
   - `cw_observe()`：实时截屏识别，返回 `state`、`hud`、`board.front/back`、`bench`、`shop`、`bag`、`modal`、`buttons`、`ocr_summary`
   - `cw_observe(with_hints=true)`：附加只读参考信息（当前羁绊统计、缺口职责与 40 维 ML 商店参考分）
   - `cw_observe(image_path="A:\\path\\to\\shot.png", direct=true)`：离线单图测试（不需开游戏）
3. **执行决策动作（强烈推荐 `observe_after=true` 或 `batch` 减少往返轮次，并顺带通过 `thought` / `next_plan` 同步思路）**：
   - 商店：`cw_act(action="toggle_shop", observe_after=true)`、`cw_act(action="buy", params={"index": 0}, thought="连击体系补核心", next_plan="买完看是否够升人口，留30金币吃利息", observe_after=true)`、`cw_act(action="refresh", observe_after=true)`、`cw_act(action="buy_exp", observe_after=true)`
   - 布阵与备战席：`cw_act(action="deploy", params={"bench": 0, "to": "front"}, observe_after=true)`、`cw_act(action="swap", params={"a": "front:0", "b": "front:2"})`、`cw_act(action="sell", params={"bench": 4})`、`cw_act(action="click_item", params={"bench": 8})`（开启武装箱/聘用书）、`cw_act(action="pickup_mineral", params={"index": 0})`
   - 装备与消耗品：`cw_act(action="equip", params={"bag": 0, "to": "front:0"}, observe_after=true)`
   - 弹窗与特惠：`cw_act(action="pick_card", params={"index": 1, "confirm": true}, observe_after=true)`、`cw_act(action="confirm")`、`cw_act(action="open_train_shop")`、`cw_act(action="safe_exit")`
   - 出战与批量：`cw_act(action="focus")`（失焦时显式聚焦游戏窗口）、`cw_act(action="battle")`、`cw_act(action="key", params={"key": "v"})`、`cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2},{"action":"toggle_shop"}]}, observe_after=true)`、`cw_act(action="reset_match")`
4. **主动同步思考链与下一步打算到悬浮窗（核心交互习惯）**：
   - 独立发言：`cw_overlay(command="say", thinking="当前2-3有42金币，场上已凑4连击，阿格莱雅差一件核心攻速装", next_plan="先买商店里的刻律德菈，再把折叠小刀留给主C合成武器大师", output="继续走连击主C路线，这回合稳血留息")`
   - 零额外往返：也可直接在 `cw_act(..., thought="...", next_plan="...", output="...")` 里附带，操作前自动刷新到悬浮窗。
5. **查询赛季 SSOT 知识库（禁止臆测羁绊/费用/配方）**：
   - `cw_query(kind="role", name="阿格莱雅")`
   - `cw_query(kind="bond", name="连击")`
   - `cw_query(kind="item", name="武器大师")` / `cw_query(kind="recipe", name="折叠小刀")`
   - `cw_query(kind="guides", bond="连击", limit=5)`
6. **结束后关闭守护进程与悬浮窗**：
   - `cw_daemon(command="stop")` / `cw_overlay(command="close")`

---

## 悬浮窗与思路播报习惯（必须主动执行）

由于你接管操作时《崩坏：星穹铁道》窗口会始终位于最上方，玩家看不到背后的对话窗口，因此请养成以下习惯：

1. **开局先开悬浮窗**：进入实机观察或接管前，先调用一次 `cw_overlay(command="open")`（CLI 为 `cw overlay open`），确保玩家的屏幕上能看到置顶思维窗。
2. **主动说说“接下来想做什么”**：不需要长篇大论，**1~3 句自然简洁的思路即可**，让玩家随时知道你在想什么、准备干什么：
   - 看到关键局面（定阵容方向、开商店买/刷/留钱、合装备、三选一弹窗、出战前）时，顺手用 `cw_act(..., thought="...", next_plan="...")` 或 `cw_overlay(command="say", thinking="...", next_plan="...", output="...")` 同步一下。
   - `next_plan` 固定高亮置顶在悬浮窗顶部，重点写清**接下来 1~2 步打算**（例如：“准备拉 6 人口补后排辅助，留 30 金币吃息，这把主 C 锁阿格莱雅”）。
   - 保持轻量、口语化、有重点，不要把整份 JSON 观测抄进悬浮窗。

---

## 方式二：CLI 命令行调用（任意终端 / 未加载原生工具时无缝兜底）

```powershell
$CW = "A:\StarRailAutoChess\autochess\cw.cmd"
& $CW daemon start --dry-run
& $CW observe --with-hints
& $CW act buy --index 0 --observe-after
& $CW query role 阿格莱雅
& $CW config --dry-run false
& $CW daemon stop
```

---

## 必守安全与规则约束

1. **先查状态再操作**：确认 `window.found == true`；若实机点击无效，提示用户以管理员身份运行对应宿主（星铁 UIPI 限制）。
2. **尊重 `hud.in_action`**：战斗行动中严禁强点出战（`battle` 会自动拦截）。
3. **随便骰子规则**：`随便骰子` / `随便骰子·特权` 仅允许穿戴给 **0 件装备** 的角色。
4. **应急熔断**：用户按下 `Shift+ESC` 或将光标移至屏幕极左上角 `(<=2, <=2)` 会立即触发 `emergency_abort` 中断所有键鼠注入。
