---
name: currency-wars-cli
description: >-
  Drive Honkai: Star Rail Currency Wars via the local vision & human-like input plugin (`dsh-currency-wars`
  native DSH tools `cw_*` or `cw.cmd` CLI). The plugin owns screen capture, YOLO/ArcFace/DeepMetric/OCR
  perception, board state JSON serialization, Season 2 SSOT lookup, and safe Win32 mouse/keyboard execution;
  you (the AI agent) focus purely on gameplay strategy and decision-making.
  触发场景：用户要求在 DSH/Antigravity 中观察、分析、建议或接管操控《崩坏：星穹铁道》货币战争对局。
---

# 货币战争（Currency Wars）Agent 实战操控规范（DSH + CLI 统一版）

## 0. 入口唯一判定（先看工具列表，严禁混用）

- **如果你当前已挂载 `cw_daemon` / `cw_observe` / `cw_act` 等原生工具（DSH 环境）**：**全程只调用这 7 个 `cw_*` 原生工具**，不要去终端执行 `cw.cmd`！
- **如果你没有 `cw_*` 原生工具（Antigravity / 独立终端环境）**：**全程调用 PowerShell CLI**：
  ```powershell
  $CW = "A:\StarRailAutoChess\cli_plugin\cw.cmd"
  # 或 Antigravity 插件内置路径：C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw.cmd
  ```

---

## 1. 职责边界与核心原则（结构化数据优先 · 尽量少读图）

- **插件负责（低速按需感知 + 操控 + 知识库）**：默认以**低开销按需单帧模式（`capture_mode="on_demand"`，不常驻 60fps 后台截屏，最小截屏间隔 `0.35s`，流模式限速 `2 FPS`）**捕获游戏画面，经 YOLO + ArcFace ONNX + DeepMetric + 星级模板 + PaddleOCR 完成全量解析，输出结构化 JSON 与语义句柄（`front:i` / `back:i` / `bench:i` / `shop:i` / `bag:i` / `card:i` / `mineral:i` / `btn:*`），并负责 DPI 换算、Win32 `SendInput` + WindMouse 拟人键鼠操控、前台守护与 `Shift+ESC` / 左上角物理熔断、S2 赛季 SSOT 知识查询。
- **你（Agent）负责（纯结构化数据决策）**：直接读取 `observe()` 返回的结构化 JSON（`state` / `hud` / `board` / `bench` / `shop` / `bag` / `modal` / `buttons` / `ocr_summary` / `hints`）完成阵容/经济/买卖/站位/装备/弹窗决策并下发语义指令。
- **JSON-First 硬原则（尽量少读图）**：
  1. **常规回合严禁主动截标注图或读图**：不要在正常备战/战斗/弹窗回合传 `save_annotated`，也不要用看图工具去读游戏截图——所有角色、星级、羁绊、费用、装备、弹窗文案和按钮均已由底层视觉内核结构化到 JSON 中；优先使用 `compact=true, with_hints=true` 以最低 Token 成本获取完整局面。
  2. **仅在极少数兜底排障场景才读图**：仅当连续 ≥2 次 `state.id == "unknown"`、弹窗 `modal.cards[].ocr` 与 `ocr_summary` 均无法解释当前界面、或动作执行后出现明显识别异常时，才临时传 `save_annotated="temp"` 查看一次截图定位原因，定位后立即回到纯 JSON 流程。
  3. **匹配低速内核截屏节奏**：CLI 内核按需单帧截屏无需高频连刷；战斗行动中（`hud.in_action == true`）用 `wait({"seconds": 3.0~4.0})` 间隔轮询，避免无意义连续 `observe`。

---

## 2. 开局固定 4 步冷启动（严格按顺序执行，杜绝 UAC/失焦/无句柄报错）

1. **启动热守护进程（端口 `127.0.0.1:18766`，每局只需 1 次，后续单帧 `< 150ms`）**：
   - 实机接管（自动弹出 Windows UAC 提权为管理员，DSH/Antigravity 本身无需管理员权限）：`cw_daemon(command="start")`（CLI：`& $CW daemon start`）
   - 演练测试（不发真键鼠、不弹 UAC）：`cw_daemon(command="start", dry_run=true)`；确认切实机时再调 `cw_daemon(command="start", elevated=true)`（会自动重启为管理员实机进程）
   - **禁止**在没调 `cw_daemon(command="start")` 的情况下直接调 `cw_act`（句柄表依赖运行中的守护进程内存）。
2. **打开置顶思维悬浮窗（必须执行）**：
   - `cw_overlay(command="open")`（CLI：`& $CW overlay open`）
   - 作用：游戏窗口永远在最上方，玩家看不到主对话窗；悬浮窗置顶显示你的思考与下一步打算，**不抢焦点、对截屏隐身**，`Ctrl+Shift+T` 切换穿透。
3. **核验窗口与前台焦点**：
   - 调 `cw_status()`（CLI：`& $CW status`），检查：
     - `window.found == true`（若为 `false` 提示用户先启动游戏）
     - 实机模式下 `admin == true`（若为 `false` 调 `cw_daemon(command="start", elevated=true)`）
     - 若 `window.foreground == false`，**必须先调 `cw_act(action="focus")`**（CLI：`& $CW act focus`）将游戏切到前台，否则所有键鼠点击会被安全拦截（`reason: "window_not_foreground"`）。
4. **首次感知（一切句柄操作的前置条件）**：
   - `cw_observe(with_hints=true, compact=true)`（CLI：`& $CW observe --with-hints --compact`；`compact` 省略冗余像素坐标可省 ~40% Token，所有语义句柄照常生效）
   - **硬铁律**：每次界面变化（买牌、刷新、弹窗切换、布阵）后旧句柄坐标都会失效，执行动作时请带 `observe_after=true`（可加 `observe_compact=true` / `observe_with_hints=true`；注意：`dry_run=true` 时不会刷新观测）或再次调 `cw_observe()`。

---

## 3. `observe()` 返回 JSON 核心字段速查

```json
{
  "state": { "id": "shop_decision", "score": 0.92, "candidates": [...] },
  "hud": {
    "stage": "2-3", "gold": 42, "hp": 76,
    "current_pop": 4, "max_pop": 5, "trailblaze_power": 20,
    "modal_title": null,
    "in_action": false,
    "shop_open": true,
    "is_modal": false
  },
  "board": {
    "front": [{ "handle": "front:0", "name": "阿格莱雅", "star": 2, "occupied": true, "items": ["武器大师"] }],
    "back":  [{ "handle": "back:0",  "name": "星期日",   "star": 1, "occupied": true, "items": [] }]
  },
  "bench":   [{ "handle": "bench:0", "name": "风堇", "star": 1, "occupied": true, "clickable_box": false, "items": [] }],
  "shop":    [{ "handle": "shop:0", "index": 0, "name": "刻律德菈", "cost": 4, "empty": false, "sim": 0.94, "ocr": "..." }],
  "bag":     [{ "handle": "bag:0",  "index": 0, "name": "折叠小刀", "kind": "equipment" }],
  "minerals":[{ "handle": "mineral:0", "index": 0 }],
  "modal":   { "title": null, "card_count": 0, "cards": [{ "handle": "card:0", "index": 0, "name": "...", "ocr": "..." }], "has_confirm": false },
  "buttons": { "battle": {...}, "confirm": {...}, "refresh": {...}, "buy_exp": {...}, "gold": {...}, "auto_battle": {...}, "special_shop": {...} },
  "ocr_summary": "全屏紧凑 OCR 文本（用于读事件/策略/奇美拉/茶歇/结算说明）",
  "hints": { "active_bond_counts": {"连击": 4}, "missing_role_types": ["奶盾"], "ml_shop_bonus_reference": {"刻律德菈": 12.5} }
}
```

---

## 4. 12 种 `state.id` 逐状态操作路由表（按表决策，绝不迷路）

收到 `cw_observe()` 后，**先看 `hud.is_modal` 和 `state.id`，严格按此表路由**：

| 画面状态 (`state.id` / HUD 条件) | 含义 | 标准动作闭环 |
| :--- | :--- | :--- |
| **`env_select` / `strategy_select` / `protagonist_select` / `special_multi_select` / `supply` / `encounter` / `tea_break`** (`hud.is_modal == true`) | 各类多选一弹窗（环境、策略、主角/特质、奇美拉、补给、遭遇、茶歇） | **严禁调 `buy`**！先读 `modal.cards[].ocr` 与 `ocr_summary`（不懂角色/装备先 `cw_query`），再调 `cw_act(action="pick_card", params={"index": i, "confirm": true}, observe_after=true)`；若无卡片只有确认按钮则调 `confirm`；若是可退出的特惠/查看页可用 `safe_exit` |
| **`boss_preview` / `settlement`** (`hud.is_modal == true`) | Boss 预告或对局结算 | 有 `buttons.confirm` 则调 `confirm`；否则调 `click` 点击空白继续处 `{"x": 0.5, "y": 0.85, "normalized": true}`，再 `cw_observe()` |
| **`lobby`** | 货币战争大厅 | 读 `ocr_summary` 与 `buttons`，点开始/继续（`confirm` / `battle` / `click`），进入新对局时调一次 `cw_act(action="reset_match")` 清空旧台账 |
| **`shop_decision`** 或 **`combat` 且 `hud.in_action == false`** | **回合备战期**（核心运营阶段） | 按下方「第 5 节标准备战闭环」依次执行：拾矿 → 开箱 → 查知识 → 买牌/升人口/刷店 → 布阵换位 → 穿装备 → 出战 |
| **`combat` 且 `hud.in_action == true`** | **战斗行动中** | **严禁点 `battle`**（底层会自动拦截）！若未开自动战斗可按 `key({"key": "v"})`；调用 `cw_act(action="wait", params={"seconds": 3.0})` 后再 `cw_observe()` 循环等待，直到 `in_action == false` 或弹出结算/下一回合弹窗 |
| **`unknown`** | 过场动画或特殊界面 | **切勿盲点**！优先读 `ocr_summary` 与 `buttons`；若是加载/转场过场，先 `wait({"seconds": 1.5})` 再 `cw_observe(compact=true)`；**仅在连续多次仍未知且 JSON/OCR 无法解释时**，才临时调用 `cw_observe(save_annotated="temp")` 看图兜底（自动写入系统临时目录并覆盖复用，严禁向 `autochess/` 落盘截图） |

---

## 5. 备战期标准回合主循环（按顺序执行，省轮次防出错）

1. **先拾矿、开箱**：
   - `minerals` 非空 → `pickup_mineral({"index": 0})`；
   - `bench` 里有 `clickable_box == true`（武装箱/星徽盲袋/聘用书）→ `click_item({"bench": i})`（CLI：`act click-item --bench i`），开启后若弹三选一立刻走弹窗路由。
2. **查 SSOT 定阵容方向（开局 & 关键转折点）**：
   - 不确定的角色/羁绊/装备配方/主流攻略，一律先调 `cw_query`（`role` / `bond` / `item` / `recipe` / `guides`），**禁止臆测**。
3. **打开商店与买卖升人口**：
   - 若 `hud.shop_open == false` 且需要买牌/刷店/买经验 → 先调 `cw_act(action="toggle_shop", observe_after=true)`；
   - 多步连续购买可用 `batch` 合并：`cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2}]}, observe_after=true)`；
   - 买经验 `buy_exp`（4 金币），刷新 `refresh`（2 金币）。
4. **布阵、换位与出售**：
   - 备战席上场：`deploy({"bench": i, "to": "front"})` 或 `to: "back"` / `"front:2"`（**先用 `cw_query(kind="role", name=...)` 核对角色 `position` 是 `FRONT_ONLY` / `BACK_ONLY` / `DUAL_ROLE`**）；
   - 换位：`swap({"a": "front:0", "b": "front:2"})`；
   - 卖出：`sell({"bench": 4})` 或 `sell({"target": "front:1"})`（也兼容 `handle` / `from`）。
5. **合成与穿戴装备**：
   - 右侧 `bag[]` 装备拖给角色：`equip({"bag": 0, "to": "front:0"}, observe_after=true)`；
   - **合成方式**：把两件散件依次 `equip` 拖到**同一角色**身上即自动合成为成装（先用 `cw_query(kind="recipe", name="折叠小刀")` 查配方）。
6. **汇报思路并开战**：
   - 确认站位、人口（`current_pop == max_pop` 或有意空城）、装备无误后，调用 `cw_act(action="battle", thought="...", next_plan="...", observe_after=true)` 进入战斗。

---

## 6. 全 22 动作精确参数速查表（`cw_act` & `cw.cmd` 一一对应）

> 提示：所有涉及槽位句柄的动作在底层均已统一兼容 `handle` / `target` / `from` 别名；`cw_act` 同时兼容 `thought` 与 `thinking`、`next_plan` 与 `plan`。

| 分类 | `cw_act` 调用示例（DSH 原生优先） | `cw.cmd` CLI 对应写法 |
| :--- | :--- | :--- |
| 窗口聚焦 | `cw_act(action="focus")` | `& $CW act focus` |
| 开关商店 | `cw_act(action="toggle_shop", observe_after=true)` | `& $CW act toggle-shop --observe-after` |
| 买牌 | `cw_act(action="buy", params={"index": 0}, observe_after=true)` | `& $CW act buy --index 0 --observe-after` |
| 刷店 / 买经验 | `cw_act(action="refresh", observe_after=true)` / `cw_act(action="buy_exp", observe_after=true)` | `& $CW act refresh --observe-after` / `buy-exp` |
| 弹窗选卡 | `cw_act(action="pick_card", params={"index": 1, "confirm": true}, observe_after=true)` | `& $CW act pick-card --index 1 --confirm --observe-after` |
| 确认 / 退弹窗 | `cw_act(action="confirm", observe_after=true)` / `cw_act(action="safe_exit")` | `& $CW act confirm` / `safe-exit` |
| 列车商店 | `cw_act(action="open_train_shop", observe_after=true)` | `& $CW act open-train-shop --observe-after` |
| 部署上场 | `cw_act(action="deploy", params={"bench": 0, "to": "front"}, observe_after=true)` | `& $CW act deploy --bench 0 --to front --observe-after` |
| 换位 | `cw_act(action="swap", params={"a": "front:0", "b": "back:0"}, observe_after=true)` | `& $CW act swap --a front:0 --b back:0 --observe-after` |
| 出售 | `cw_act(action="sell", params={"bench": 4})` 或 `{"target": "front:1"}` | `& $CW act sell --bench 4` 或 `--target front:1` |
| 穿戴装备 | `cw_act(action="equip", params={"bag": 0, "to": "front:0"}, observe_after=true)` | `& $CW act equip --bag 0 --to front:0 --observe-after` |
| 开箱 / 拾矿 | `cw_act(action="click_item", params={"bench": 8})` / `pickup_mineral` `{"index": 0}` | `& $CW act click-item --bench 8` / `pickup-mineral --index 0` |
| 出战 / 按键 | `cw_act(action="battle")` / `cw_act(action="key", params={"key": "v"})` | `& $CW act battle` / `key --key v` |
| 等待 / 重置 | `cw_act(action="wait", params={"seconds": 3.0})` / `cw_act(action="reset_match")` | `& $CW act wait --seconds 3.0` / `reset-match` |
| 原始坐标兜底 | `cw_act(action="click", params={"x": 0.5, "y": 0.85, "normalized": true})` / `drag` `{"x1":..,"y1":..,"x2":..,"y2":..,"normalized":true}` | `& $CW act click --x 0.5 --y 0.85 --normalized` |
| 批量原子动作 | `cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2}], "delay_s": 0.22}, observe_after=true)` | `& $CW act batch --json '[...]' --observe-after` |

### 赛季知识查询（`cw_query` / `cw query`）
- `cw_query(kind="summary")` / `role` (`name="阿格莱雅"`) / `bond` (`name="连击"`) / `item` (`name="武器大师"`) / `recipe` (`name="折叠小刀"`) / `guides` (`bond="连击", limit=5`)。

---

## 7. 货币战争 S2 基础规则速查卡（防止常识性失误）

1. **经济与利息**：每存满 `10 / 20 / 30 / 40 / 50` 金币每回合额外吃息（前期优先保经济阈值，血量健康尽量不无脑 D 干）；每次买经验花 `4` 金币，刷新花 `2` 金币。
2. **前后排机制**：战场分**前排作战位（最多 4 人）**与**后排辅助位**；角色有 `FRONT_ONLY` / `BACK_ONLY` / `DUAL_ROLE` 站位限制，放错排会大幅掉战力甚至无法触发技能，不确定就 `cw_query(kind="role", ...)`。
3. **备战席与三合一**：备战席共 9 格（`bench:0..8`），同名 3 个自动升星；备战席满了会买不下新卡，及时卖掉无用打工卡或开掉 `clickable_box`。
4. **装备铁律**：两件基础散件拖给同一角色自动合成进阶成装；**`随便骰子` / `随便骰子·特权` 只能穿给当前 0 件装备的角色**（底层也会以 `reason: "slot_not_empty"` 拦截）。
5. **保护与安全熔断**：受保护特殊角色不可卖（底层 `reason: "protected_unit"` 拦截）；战斗 `in_action == true` 严禁强点出战；玩家按 **`Shift+ESC`** 或把鼠标移到屏幕左上角 `(<=2, <=2)` 会立即触发 `emergency_abort` 停止一切操作。

---

## 8. 悬浮窗与思路播报习惯（必须主动执行）

由于你接管操作时《崩坏：星穹铁道》窗口始终在最上方，玩家看不到背后的对话窗，请保持以下习惯：
1. **开局先开悬浮窗**：`cw_overlay(command="open")`（CLI：`& $CW overlay open`）。
2. **主动说说“接下来想做什么”（what you plan to do next）**：每次关键决策（定阵容、开店买/刷/留钱、合装备、弹窗三选一、出战前），用 **1~3 句简短口语化思路** 推送到悬浮窗：
   - 独立发言：`cw_overlay(command="say", thinking="2-3有42金币，场上已4连击", next_plan="买刻律德菈并给阿格莱雅合武器大师，留30金币吃息", output="稳血走连击主C路线")`
   - 或直接附带在动作上（零额外轮次）：`cw_act(action="buy", params={"index": 0}, thought="补连击核心", next_plan="买完看是否拉人口留30息", observe_after=true)`
   - 不要把整段原始 JSON 抄进悬浮窗。
3. **结束后收尾**：`cw_daemon(command="stop")` 与 `cw_overlay(command="close")`。
