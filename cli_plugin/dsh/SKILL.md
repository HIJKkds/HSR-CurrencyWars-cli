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

> 本文件是 **DSH 原生插件与 CLI 的唯一能力真源**：工具数量（8）、查询类型（18）、语义动作（28）、
> 状态路由、文本优先读图纪律、安全铁律全部在此对齐；契约 `contract/cw-bridge.v1.json` 与本文件
> 由 `autochess/tests/unit/test_plugin_contract_sync.py` 自动交叉校验，任何漂移都会红。

## 0. 入口唯一判定（先看工具列表，严禁混用）

- **如果你当前已挂载 `cw_daemon` / `cw_observe` / `cw_act` / `cw_coach` 等原生工具（DSH 环境）**：**全程只调用这 8 个 `cw_*` 原生工具**，不要去终端执行 `cw.cmd`！
- **如果你没有 `cw_*` 原生工具（Antigravity / 独立终端环境）**：**全程优先调用 PowerShell 包装器 `cw.ps1`**（绕过 `cmd.exe` 对 `->`/`&`/`|` 与 JSON 引号的转义破坏，且 CLI 已惰性导入零冷启动延迟）；CMD 环境回退 `cw.cmd`：
  ```powershell
  $CW = "<repo_root>\cli_plugin\cw.ps1"
  # 或回退："<repo_root>\cli_plugin\cw.cmd" / "$env:USERPROFILE\.gemini\config\plugins\currency-wars-cli\scripts\cw.cmd"
  ```
  - 传入含特殊字符或长 JSON 时，优先用 `--b64` / `--thought-b64` / `--stdin` / `@file`（例如 `act batch --b64 <base64>` 或 `overlay say --stdin`）。
- CLI 启动器优先级：环境变量 `CW_REPO_DIR` / `CW_APP_DIR` / `CW_PYTHON` → 内置默认路径 → `python`。
- **后端唯一**：所有 `cw_*` 工具默认直连桌面端统一后端 `http://127.0.0.1:18765` + `/api/v1/agent`（自动读 `logs/cw_api_server.json` 与 `CW_API_TOKEN`）；
  仅当显式设置 `CW_ALLOW_LEGACY_DAEMON=1` 且指定 `CW_BRIDGE_PORT` 时才允许走旧协议；默认严格走 `18765` 统一后端接管互斥锁。交还桌面端控制权时调用 `cw_daemon(command="release")`。

---

## 1. 职责边界与「文本优先」核心原则

- **插件负责（低速按需感知 + 操控 + 知识库）**：默认以**低开销按需单帧模式（`capture_mode="on_demand"`，不常驻 60fps 后台截屏，最小截屏间隔 `0.35s`，流模式限速 `2 FPS`）**捕获游戏画面，经 YOLO + ArcFace ONNX + DeepMetric + 星级模板 + PaddleOCR 完成全量解析，输出结构化 JSON 与语义句柄（`front:i` / `back:i` / `bench:i` / `shop:i` / `bag:i` / `card:i` / `mineral:i` / `protagonist:0` / `btn:*`），并负责 DPI 换算、Win32 `SendInput` + WindMouse 拟人键鼠操控、前台守护与 `Shift+ESC` / 左上角物理熔断、S2 赛季 SSOT 知识查询。
- **你（Agent）负责（文本优先的结构化决策）**：直接读取 `observe()` 返回的结构化 JSON（`state` / `hud` / `board` / `bench` / `shop` / `bag` / `modal` / `buttons` / `ocr_summary` / `hints`）完成阵容/经济/买卖/站位/装备/弹窗决策并下发语义指令。

### 1.1 文本优先铁律（Play 与 Coach 通用）

0. **自动战斗 / 画面波动期 → 绝对禁读图（覆盖以下全部条款，详见第 10 节）**：只要 `hud.auto_combat` / `hud.in_action` / `hud.auto_battle_visible` / `hud.screen_fluctuating` 任一为真或 `state.id == "combat"`，**不读任何截图**，直接 `wait_until(until="combat_end")` 或 `wait_until(until="ready")`。
1. **所有战略事实都已是文本**：`hud`（含 `shop_surface`）、`board` / `bench` / `shop` / `bag`、`modal.cards[].ocr`、`modal.boss_preview`（首领 / 词缀 / 奇遇伙伴 / 克制对策）、`modal.protagonist_slot`、`buttons.extra`、`ocr_summary`、`hints`。**正常回合不需要看任何截图**。
2. **只有这三种情况才按需读图（或看全图 OCR 坐标兜底）**：① `cw_coach(command="poll")` 返回的某条里程碑 `needs_image_review === true`；② 你需要的那段 OCR 文本确实为空；③ 画面稳定且非战斗期但仍落到 `state.id == "unknown"`——此时 `observe` 会自动附带 **`unknown_fallback`**（`image_path` + 全图 `ocr_elements[{text, center, box, score}]`）且 `diagnostics.do_not_read_image == false`：**有多模态能力则直接读 `unknown_fallback.image_path`；纯文本 Agent 直接按 `unknown_fallback.ocr_elements[].center` 定位按钮坐标执行 `click`**。
3. **`state.id == "unknown"` 会自动附带 `diagnostics`**（`frame_changed` / `diff_mean` / `brightness` / `dhash`）：`brightness < 14` 是黑屏加载、`brightness > 235` 是大招白光过曝、`diff_mean > 15` 是过场动画——这些情况优先等一会（`wait_until(until="ready")`）；**只有在非战斗、非波动且无法归类时**才进入 `unknown_fallback` 读图 / 全图 OCR 兜底。

### 1.2 JSON-First 与极致省 Token 原则（严禁等待期全量轮询）

1. **默认紧凑输出**：`cw_observe` 与 `cw_act(observe_after=true)` 已默认 `compact=true`（自动省去 ~29% 的冗余 `box/center` 像素坐标；仅确需原始坐标时传 `compact=false` / `--full`）。
2. **等待期优先用本地 `wait_until`，手动轮询必开 `lite=true`**：战斗（`hud.in_action == true` / `hud.auto_battle_visible == true` / `hud.auto_combat == true` / `state.id == "combat"`）、过场或结算等待时，**优先调用 `cw_act(action="wait_until", params={"until": "ready"})`**（由 Python 守护进程本地按 2.5s 低频自轮询，1 次调用替代 60 轮 LLM 空转；`timeout_s` 上限 `600`，插件外壳会自动把 HTTP/CLI 超时放宽到 `max(140s, (timeout_s + 20s))`，硬上限 `630s`）；若需手动轮询，必须传 **`cw_observe(lite=true)`**（≤ 260 字符，且帧未变时自动返回 `unchanged: true`）或 `fields=[...]`。
3. **`with_hints` 仅备战期开启**：只在 `shop_decision` / 备战期首次决策观察时传 `with_hints=true`；战斗、结算、弹窗期间不要开。
4. **动作回执即快照**：`observe_after=true` 返回的 `observation` 已是动作后的最新帧，不要紧接着再调一次 `cw_observe()` 读同一帧。
5. **常规回合严禁抓图/读图**：不要传 `save_annotated`，不要调用看图工具；仅在极端异常无法解释时才临时 `save_annotated="temp"` 排障。
6. **匹配低速 `on_demand` 截屏语义**：`observe` 之间内核不自动后台采帧（空闲 0% 截屏占用）。
7. **前台守护显式恢复**：若任何动作返回 `ok: false, reason: "window_not_foreground"`，立刻调 `cw_act(action="focus")` 切回游戏前台再重试。
8. **定量对局与会话结束评判**：若用户指定打 `n` 局，开局先调用 `cw_config(target_matches=n)`（`0` 为无限局；启动即计入第 1 局，首次大厅开始按钮不重复计数）。**Agent 结束运行的评判标准**：① 用户主动终止；② 检测到第 `n+1` 次大厅开始按钮时，`hud.match_quota.quota_reached === true`（`cw_act(action="battle")` 也会拦截并返回 `reason="match_quota_reached"`，`wait_until` 会立即结束）。达标后立即停止新开局，向用户汇报并调用 `cw_daemon(command="release")` 交还控制权。

---

## 2. 开局固定 4 步冷启动（严格按顺序执行 · 单后端模式）

> **架构铁律**：全机只有 **一个受控后端** —— 货币战争桌面端 **CurrencyWarDesktop** 启动后自动托管 `127.0.0.1:18765`
> （FastAPI，Agent 前缀 `/api/v1/agent`，状态发现文件 `logs/cw_api_server.json`），并同时托管**游戏右上角原生 Tauri 悬浮窗**。
> **不要再启动任何独立后台守护进程（旧 18766 已废弃），也不要拉起任何 PyQt6 / pythonw 悬浮窗进程。**

1. **确认唯一后端在线（打开桌面端即可，无需任何命令）**：
   - 让用户先打开 **CurrencyWarDesktop**（它就是 18765 后端 + 右上角 Tauri 悬浮窗的宿主）；
   - 想确认可以直接调 `cw_daemon(command="start")`：在线时它会返回 `{ok:true, already_running:true, unified_backend:true, port:18765}`（纯复用，**不会**再起进程）；
   - 离线时它返回 `reason: "desktop_backend_not_running"` —— **请提示用户打开桌面端**，不要尝试 `pythonw`/`cw daemon start` 之类另起后台；
   - `cw_daemon(command="stop")` 会拒绝强杀（关闭桌面端即自动清理 后端 + 引擎 + 悬浮窗 整个进程树）。
2. **确认右上角 Tauri 悬浮窗（F9 显隐 · 全鼠标穿透 · 失焦不隐 · 防截屏）**：由桌面端常驻托管，你的文本回复与思考会**自动镜像**过去；也可显式 `cw_overlay(command="open")` 唤醒它（只通告 Tauri HUD，**绝不拉起 PyQt 进程**）。
3. **核验窗口与前台焦点**：`cw_status(lite=true)`（CLI：`& $CW status --lite`）：
   - `window.found == true`（否则提示用户先启动游戏）；
   - 实机模式下 `admin == true`（否则请用户以管理员身份重启桌面端）；
   - `window.foreground == false` → **必须先 `cw_act(action="focus")`**；
   - `fused == true` 表示物理急停熔断已锁存，需 `cw_act(action="reset_abort", params={"confirm": true})`。
4. **首次感知**：`cw_observe(with_hints=true)`（默认 `compact=true`；CLI：`& $CW observe --with-hints`）。
   - **硬铁律**：每次界面变化后旧句柄坐标都会失效，执行动作时带 `observe_after=true` 并直接复用返回快照。

---

## 3. `observe()` 返回 JSON 核心字段速查

```json
{
  "state": { "id": "shop_decision", "score": 0.92, "candidates": [...] },
  "hud": {
    "stage": "2-3", "gold": 42, "hp": 76,
    "current_pop": 4, "max_pop": 5, "trailblaze_power": 20,
    "modal_title": null, "in_action": false, "shop_open": true, "is_modal": false,
    "shop_surface": "regular_shop",
    "auto_battle_visible": false, "auto_combat": false, "screen_fluctuating": false
  },
  "board": {
    "front": [{ "handle": "front:0", "name": "阿格莱雅", "star": 2, "occupied": true, "items": ["火力风暴潮"] }],
    "back":  [{ "handle": "back:0",  "name": "星期日",   "star": 1, "occupied": true, "items": [] }]
  },
  "bench":   [{ "handle": "bench:0", "name": "风堇", "star": 1, "occupied": true, "clickable_box": false, "items": [] }],
  "shop":    [{ "handle": "shop:0", "index": 0, "name": "刻律德菈", "cost": 4, "empty": false, "sim": 0.94, "ocr": "..." }],
  "bag":     [{ "handle": "bag:0",  "index": 0, "name": "折叠小刀", "kind": "equipment" }],
  "minerals":[{ "handle": "mineral:0", "index": 0 }],
  "buttons": {
    "battle": {...}, "confirm": {...}, "refresh": {...}, "refresh_all": [...],
    "buy_exp": {...}, "gold": {...}, "auto_battle": {...}, "special_shop": {...},
    "extra": [{ "handle": "btn:extra:0", "class_name": "btn_close", "ocr": "关闭", "center": [1860, 90] }]
  },
  "modal": {
    "title": null, "card_count": 0,
    "cards": [{ "handle": "card:0", "index": 0, "name": "...", "ocr": "...", "refresh_handle": "refresh:0" }],
    "has_confirm": false,
    "boss_preview": {
      "bosses": ["可可利亚", "史瓦罗", "合金机铠•帕姆王"],
      "affixes": ["首领强化", "决战在即"],
      "partner": "绯绯狐",
      "boss_counters": [{ "boss": "可可利亚", "severity": "high", "counter_roles": [...], "need_healer": true }]
    },
    "protagonist_slot": { "handle": "protagonist:0", "front_handle": "front:1", "name": "星期日", "occupied": true, "star": 1 }
  },
  "ocr_summary": "全屏紧凑 OCR 文本（用于读事件/策略/奇美拉/茶歇/结算说明）",
  "hints": { "active_bond_counts": {"连击": 4}, "missing_role_types": ["奶盾"], "ml_shop_bonus_reference": {"刻律德菈": 12.5} }
}
```

**新增结构化块（全部是文本，无需读图）**：

| 字段 | 含义 |
| :--- | :--- |
| `modal.boss_preview` | `bosses`（本局 3 位面首领）/ `affixes`（全部敌方词缀）/ `partner`（奇遇伙伴）/ `boss_counters`（克制对策、是否需奶需解控），与状态机 `boss_preview_node` 同源解析 |
| `modal.text` / `modal.danger_warning` | 居中二次确认弹窗正文（如“是否替换原有光环”）与高危覆盖警告标志（`modal.is_confirm_dialog`），无需读图即可避免误覆盖 |
| `unknown_fallback` | 仅在**稳定非战斗期且无法识别**（`state.id == "unknown"`）时附带：`image_path`（供多模态 Agent 读图）+ `ocr_elements[{text, center, box, score}]`（供纯文本 Agent 定位坐标） |
| `modal.protagonist_slot` | 固定主角位 `protagonist:0`（最上方 `slot_front`）、`front_handle` 对照、占用角色/星级 |
| `modal.cards[].refresh_handle` | 该卡片的**单列刷新**按钮句柄 `refresh:j`（按最近水平中心配对） |
| `buttons.extra` | 未被归类为已知按钮的 `btn_*` 检测（`btn:extra:k`），避免只能靠原始坐标盲点 |
| `hud.shop_surface` | `regular_shop`（金币商店）/ `train_shop`（列车商店）/ `null`（未判定），与状态机同源 |
| `status.fused` | 物理急停熔断锁存位（`/health?lite=1` 中为 `daemon.fused`） |
| `hud.auto_battle_visible` | 本帧检出 `btn_auto_battle`（自动战斗控件）→ 正在自动战斗 |
| `hud.auto_combat` | 战斗态三源合一：`in_action` ∨ `auto_battle_visible` ∨ `state.id == "combat"` |
| `hud.screen_fluctuating` | 战斗切屏/特效波动期：最近 4s 打过仗、当前非战斗态、且落到 `unknown` 或无稳定控件 |
| `hud.do_not_read_image` | **仅在** `auto_combat` 或 `screen_fluctuating` 为真时出现且为 `true`：硬性禁止读图 |
| `hud.recommended_action` | 同上一并出现：自动战斗 → `wait_until(until="combat_end")`；波动期 → `wait_until(until="ready")` |

---
## 4. 状态路由表（12 种 `state.id`，按表决策绝不迷路）

收到 `cw_observe()` 后，**先看 `hud.is_modal` 和 `state.id`，严格按此表路由**：

| 画面状态 (`state.id` / HUD 条件) | 含义 | 标准动作闭环 |
| :--- | :--- | :--- |
| **`env_select` / `strategy_select` / `protagonist_select` / `special_multi_select` / `supply` / `encounter` / `tea_break`** (`hud.is_modal == true`) | 各类多选一弹窗（环境、策略、主角/特质、奇美拉、补给、遭遇、茶歇） | **严禁调 `buy`**！先读 `modal.cards[].ocr` 与 `ocr_summary`（不懂先 `cw_query`），再 `cw_act(action="pick_card", params={"index": i, "confirm": true}, observe_after=true)`；**多选弹窗（需要连选多张）用 `pick_card(confirm=false)` 串联多步再 `confirm`**；若只想换掉某一列卡片，用该卡的 `refresh_handle` 调 `refresh`；只有确认按钮时调 `confirm`；可退出的特惠/查看页用 `safe_exit`。 |
| **`protagonist_select`（主角光环）** | 需要把某位场上角色拖入固定主角位 | 读 `modal.protagonist_slot`（`handle=protagonist:0`、`front_handle` 指向对应 `front:i`），再 `cw_act(action="set_protagonist", params={"from": "front:1", "to": "protagonist:0"})`；不要用 `swap` 硬凑坐标。 |
| **`boss_preview` / `settlement`** (`hud.is_modal == true`) | Boss 预告或对局结算 | **先读 `modal.boss_preview`（3 首领 / 全部词缀 / 奇遇伙伴 / 克制对策）——这是纯文本，不需要看截图**；有 `buttons.confirm` 则 `confirm`；否则 `click` 空白处 `{"x": 0.5, "y": 0.85, "normalized": true}` 再 `cw_observe()`。 |
| **`lobby`** | 货币战争大厅 | 读 `ocr_summary` 与 `buttons`，点开始/继续（`confirm` / `battle` / `click`），进入新对局时调一次 `cw_act(action="reset_match")` 清空旧台账。 |
| **`shop_decision`** 或 **`combat` 且 `hud.in_action == false`** | **回合备战期**（核心运营阶段） | 按第 5 节标准备战闭环执行：拾矿 → 开箱 → 查知识 → 买牌/升人口/刷店 → 布阵换位 → 穿装备 → 出战。 |
| **`combat` 且 `hud.in_action == true`** | **战斗行动中** | **严禁点 `battle`**（底层会拦截并返回 `in_action_blocked`），**更严禁读图（见第 10 节铁律）**！若未开自动战斗可 `key({"key": "v"})`；随后**必须 `cw_act(action="wait_until", params={"until": "combat_end", "timeout_s": 45, "poll_interval_s": 2.5})`** 让守护进程本地等待（零空转 Token），画面波动期改用 `until="ready"`。 |
| **`unknown`** | 过场动画或程序无法识别的未知界面 | **先区分波动期与稳定未知**：若 `hud.screen_fluctuating == true` 或 `brightness < 14` / `brightness > 235` / `diff_mean > 15`，直接 `wait_until(until="ready", timeout_s=15)` 严禁读图；若画面已稳定且返回了 **`unknown_fallback`**（`diagnostics.do_not_read_image == false`），**多模态 Agent 读 `unknown_fallback.image_path`，纯文本 Agent 用 `unknown_fallback.ocr_elements[].center` 定位并 `click`**。 |

---

## 5. 备战期标准回合主循环（按顺序执行，省轮次防出错）

1. **先拾矿、开箱**：
   - `minerals` 非空 → `pickup_mineral({"index": 0})`；
   - `bench` 里有 `clickable_box == true`（武装箱/星徽盲袋/聘用书）→ `click_item({"bench": i})`，开启后若弹三选一立刻走弹窗路由。
2. **查 SSOT 定阵容方向（开局 & 关键转折点）**：
   - 不确定的角色/羁绊/装备配方/主流攻略，一律先调 `cw_query`（见第 7 节 18 类），**禁止臆测**。
3. **打开商店与买卖升人口**：
   - `hud.shop_open == false` 且需要买牌/刷店/买经验 → 先 `cw_act(action="toggle_shop", observe_after=true)`；
   - 多步连续购买可用 `batch` 合并：`cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2}]}, observe_after=true)`；
   - 买经验 `buy_exp`（4 金币），刷新 `refresh`（2 金币）；`hud.shop_surface == "train_shop"` 时按钮语义是列车商店，别和金币商店混用。
4. **布阵、换位、下场与出售**：
   - 备战席上场：`deploy({"bench": i, "to": "front"})` 或 `to: "back"` / `"front:2"`（**先用 `cw_query(kind="role", name=...)` 核对 `position`**）；
   - 槽位互换：`swap({"a": "front:0", "b": "front:2"})` —— **`swap` 只换场上槽位，不碰备战席**；
   - 场上撤回备战席空位（下场）：`retract({"from": "front:0"})`（省略 `to` 自动取首个空备战席；目标已占用会被 `bench_slot_occupied` 拒绝，绝不覆盖）；
   - 卖出：`sell({"bench": 4})` 或 `sell({"target": "front:1"})`（受保护角色会被 `protected_unit` 拦截）。
5. **合成与穿戴装备**：
   - 右侧 `bag[]` 装备拖给角色：`equip({"bag": 0, "to": "front:0"}, observe_after=true)`；
   - **合成方式**：两件散件依次 `equip` 拖到**同一角色**身上自动合成（先用 `cw_query(kind="recipe", name="折叠小刀")` 查配方）。
6. **汇报思路并开战**：确认站位、人口、装备无误后 `cw_act(action="battle", thought="...", next_plan="...", observe_after=true)`。

---

## 6. 全 28 语义动作精确参数速查表（`cw_act` 与 `cw.cmd` 一一对应）

> 所有涉及槽位句柄的动作在底层均兼容 `handle` / `target` / `from` 别名；`cw_act` 同时兼容 `thought` 与 `thinking`、`next_plan` 与 `plan`。

| # | 动作 | `cw_act` 调用示例（DSH 原生优先） | `cw.cmd` CLI 对应写法 |
| :-- | :--- | :--- | :--- |
| 1 | 窗口聚焦 | `cw_act(action="focus")` | `& $CW act focus` |
| 2 | 买牌 | `cw_act(action="buy", params={"index": 0}, observe_after=true)` | `& $CW act buy --index 0 --observe-after` |
| 3 | 刷新（含单列刷新） | `cw_act(action="refresh", params={"index": 0}, observe_after=true)` | `& $CW act refresh --observe-after` |
| 4 | 买经验（支持连点） | `cw_act(action="buy_exp", params={"times": 4}, observe_after=true)` | `& $CW act buy-exp --times 4 --observe-after` |
| 5 | 开关商店（含防抖） | `cw_act(action="toggle_shop", params={"settle_s": 0.35}, observe_after=true)` | `& $CW act toggle-shop --observe-after` |
| 6 | 出战 | `cw_act(action="battle")` | `& $CW act battle` |
| 7 | 确认 | `cw_act(action="confirm", observe_after=true)` | `& $CW act confirm --observe-after` |
| 8 | 弹窗选卡 | `cw_act(action="pick_card", params={"index": 1, "confirm": true}, observe_after=true)` | `& $CW act pick-card --index 1 --confirm --observe-after` |
| 9 | 部署上场 | `cw_act(action="deploy", params={"bench": 0, "to": "front"}, observe_after=true)` | `& $CW act deploy --bench 0 --to front --observe-after` |
| 10 | 槽位互换 | `cw_act(action="swap", params={"a": "front:0", "b": "back:0"}, observe_after=true)` | `& $CW act swap --a front:0 --b back:0 --observe-after` |
| 11 | 出售 | `cw_act(action="sell", params={"bench": 4})` / `{"target": "front:1"}` | `& $CW act sell --bench 4` / `--target front:1` |
| 12 | **撤回下场** | `cw_act(action="retract", params={"from": "front:0", "to": "bench:2"})` | `& $CW act retract --from front:0 --to bench:2` |
| 13 | **主角光环置位** | `cw_act(action="set_protagonist", params={"from": "front:1"})` | `& $CW act set-protagonist --from front:1`（别名 `set_protagonist`） |
| 14 | 穿戴装备（回执带 `post_bag`） | `cw_act(action="equip", params={"bag": 0, "to": "front:0"})`（`detail.post_bag` 内联返回操作后最新背包，免额外 `observe`） | `& $CW act equip --bag 0 --to front:0` |
| 15 | 开箱 | `cw_act(action="click_item", params={"bench": 8})` | `& $CW act click-item --bench 8` |
| 16 | 拾矿（支持一键全拾） | `cw_act(action="pickup_all_minerals", params={"rescan": true}, observe_after=true)` 或 `pickup_mineral({"index": 0, "all": true})` | `& $CW act pickup-all-minerals --observe-after` |
| 17 | 列车商店 | `cw_act(action="open_train_shop", observe_after=true)` | `& $CW act open-train-shop --observe-after` |
| 18 | 安全退弹窗 | `cw_act(action="safe_exit")` | `& $CW act safe-exit` |
| 19 | **悬停** | `cw_act(action="hover", params={"handle": "front:0", "hold_s": 0.5})` | `& $CW act hover --handle front:0 --hold 0.5` |
| 20 | **滚轮** | `cw_act(action="scroll", params={"handle": "bag:0", "clicks": -2})` | `& $CW act scroll --handle bag:0 --clicks -2` |
| 21 | 原始坐标点击 | `cw_act(action="click", params={"x": 0.5, "y": 0.85, "normalized": true})` | `& $CW act click --x 0.5 --y 0.85 --normalized` |
| 22 | 原始坐标拖拽 | `cw_act(action="drag", params={"x1":500,"y1":900,"x2":600,"y2":450})` | `& $CW act drag --x1 500 --y1 900 --x2 600 --y2 450` |
| 23 | 按键 | `cw_act(action="key", params={"key": "v"})` | `& $CW act key --key v` |
| 24 | 等待 | `cw_act(action="wait", params={"seconds": 3.0})`（上限 60s） | `& $CW act wait --seconds 3.0` |
| 25 | **本地条件等待（防闪屏 + 连续帧确认）** | `cw_act(action="wait_until", params={"until": "combat_end", "timeout_s": 180, "poll_interval_s": 2.5, "confirm_frames": 2})`（自动屏蔽黑屏 `<14` / 大招白光过曝 `>235` 闪帧，默认连续 `2` 帧命中才返回） | `& $CW act wait-until --until combat-end --timeout 180 --confirm-frames 2` |
| 26 | 重置对局台账 | `cw_act(action="reset_match")` | `& $CW act reset-match` |
| 27 | **熔断恢复** | `cw_act(action="reset_abort", params={"confirm": true})` | `& $CW act reset-abort --confirm`（别名 `reset_abort`） |
| 28 | 批量原子动作 | `cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2}], "delay_s": 0.22}, observe_after=true)` | `& $CW act batch --json '[{"action":"buy","index":0}]' --observe-after` |

**动作边界三条铁律**：
1. `swap` = 场上 ↔ 场上槽位互换；`retract` = 场上 → 备战席空位；`sell` = 拖入出售区。三者不可混用。
2. `reset_abort` **必须** 显式 `confirm: true`，否则返回 `ok=false, reason="confirm_required"`；熔断锁存期间所有动作与等待都会被 `emergency_abort` 拒绝。
3. `batch` **移位句柄护栏**：`bag:*` / `mineral:*` 是按可见顺序连续编号的移位句柄，同一批次里操作多个会导致后续索引前移错拖，默认直接拒绝（`reason="shifting_handle_in_batch"`）。要么拆成多次 `cw_act`，要么显式传 `allow_shifting_handles: true` 自担风险。

---
## 7. 赛季知识查询（`cw_query` / `cw query`，共 18 类）

| kind | 用途 | CLI 写法 |
| :--- | :--- | :--- |
| `summary` | 赛季资产总览（角色/装备/羁绊/配方数量） | `& $CW query summary` |
| `role` | 角色费用、羁绊、站位、定位、推荐与避坑装备 | `& $CW query role 阿格莱雅` |
| `bond` | 羁绊档位、分类、成员名单 | `& $CW query bond 连击` |
| `item` | 装备分类、权重、合成原料、可合成成装、官方推荐角色 | `& $CW query item 折叠小刀` |
| `recipe` | 成装配方 / 散件可合成列表 | `& $CW query recipe 折叠小刀` |
| `guides` | 官方非刷成就高权攻略阵容（**部分官方攻略是陷阱，需与 `dossier` 交叉验证**） | `& $CW query guides --bond 连击 --limit 5` |
| `kb` | S2 核心机制分章查询（**先查 `name="index"` 目录再按章读取，避免全量拉取 17KB**） | `& $CW query kb index` |
| `dossier` | 精选高难主 C 实战档案（配队/BIS/风险/陷阱） | `& $CW query dossier 阿格莱雅` |
| `blackbox_stats` | 跨局真实黑箱经验胜率表（按主C/词缀/首领/主C×词缀） | `& $CW query blackbox-stats` |
| `strategy` | 投资策略 SSOT（权重表 + 官方 wiki + 高影响规则） | `& $CW query strategy 反击` |
| `environment` | 投资环境 SSOT（权重表 + 官方 wiki） | `& $CW query environment 概念股` |
| `halo` | 主角光环 SSOT（权重表 + 声明式规则 + 用户特殊规则备注） | `& $CW query halo 闭关` |
| `boss` | 位面首领 SSOT（首领表 + 机制克制对策） | `& $CW query boss 可可利亚` |
| `affix` | 敌方词缀 SSOT | `& $CW query affix 首领强化` |
| `partner` | 奇遇伙伴 SSOT（规则 + 变体） | `& $CW query partner 三月兔` |
| `special_rules` | 用户特殊规则备注 + 茶歇/奇美拉/梦境交织/特殊多选权重表 | `& $CW query special-rules` |
| `lessons` | **跨局公共复盘经验记忆**（`agent_lessons_memory.md`，关键词检索，严格控字数） | `& $CW query lessons --max-chars 1500` |
| `prior` | **蒸馏自博弈与弹窗协同先验**（`self_play_prior` + `modal_synergy_prior`，支持关键词与 `offset` 分页） | `& $CW query prior --limit 20 --offset 0` |

> CLI 用连字符（`special-rules` / `blackbox-stats`），HTTP 与运行时用下划线（`special_rules` / `blackbox_stats`），`cli.py` 自动归一，两者等价。

**按需最小查询路由（严禁开局无参全量 `cw_query(kind="kb")` 吐出 17KB）**：
- **开局冷启动**：`cw_query(kind="lessons", max_chars=1500)` + `cw_query(kind="kb", name="index")`（仅 ~600 字目录）
- **遇到 `boss_preview`**：仅查 `boss` + `affix` + `partner`（按 OCR 名称过滤）
- **遇到投资环境 / 策略 / 光环三选一**：仅查 `environment` / `strategy` / `halo` + `prior`（支持 `limit` 最大 500 与 `offset` 分页遍历）
- **配队 / 装备合成决策**：仅查 `role` / `bond` / `item`（空 `name` 分页列出全量装备） / `recipe` / `dossier` / `kb(name="equipment_three_bucket_law")`
- **KB 14 个章节索引**：`stage_flow`, `economy_rules`, `positioning_and_triad`, `equipment_three_bucket_law`, `special_items_and_consumables`, `specialist_support_gating`, `star_god_aha_ascension`, `danheng_twin_dragon_rules`, `protagonist_halo_redlines`, `boss_specific_counters`, `guide_quality_warnings`, `text_first_reading_policy`, `multimodal_vision_reading_guide`, `post_match_public_memory_protocol`。

**`max_chars` 字数控管（仅文本密集型 kind 生效）**：`lessons` 默认 `1500` 字、**绝对硬上限 `2400` 字**、最小 `200` 字；
其他 kind 返回结构化 JSON，不受该参数影响。**开局读经验固定 `max_chars=1500`，绝不读到 2400 以上**。

---

## 8. 货币战争 S2 基础规则速查卡（防止常识性失误）

1. **经济与利息**：每存满 `10 / 20 / 30 / 40 / 50` 金币每回合额外吃息（前期优先保经济阈值）；每次买经验花 `4` 金币，刷新花 `2` 金币。
2. **前后排机制**：战场分**前排作战位（最多 4 人）**与**后排辅助位**；角色有 `FRONT_ONLY` / `BACK_ONLY` / `DUAL_ROLE` 站位限制，放错排会大幅掉战力，不确定就 `cw_query(kind="role", ...)`。
3. **备战席与三合一**：备战席共 9 格（`bench:0..8`），同名 3 个自动升星；备战席满了会买不下新卡。
4. **装备三桶铁律**：进阶装备分**输出桶 / 防御辅助桶 / 星徽桶**；两件散件拖给同一角色自动合成；**`随便骰子` / `随便骰子·特权` 只能穿给当前 0 件装备的角色**（底层以 `reason: "slot_not_empty"` 拦截）。
   - **`武器大师` 属于防御/辅助桶的团队增益装**（我方小队前/后台强度 +25%，官方推荐为星期日/缇宝/千冶·刃/开拓者/花火/知更鸟这类辅助），**严禁发给纯输出主 C**。
   - 以 `阿格莱雅`（5 费 / 前排 / 主羁绊连击 / 输出）为例：**输出 BIS 用 `光速螺旋桨`、`反重力皮靴`、`火力风暴潮`、`高周波电锯`、`星航履`**，官方推荐另有 `反螺旋舞步` / `永动机` / `物质分解液`；**避坑**：`信心注入器`、`很硬的甲`、`幻造巨铠`。绑定辅助 `星期日`，优先抓 `知更鸟` / `昔涟` / `缇宝` / `寒鸦`，续航 `藿藿` / `风堇`。
5. **保护与安全熔断**：受保护特殊角色不可卖（`reason: "protected_unit"`）；`in_action == true` 严禁强点出战；玩家按 **`Shift+ESC`** 或把鼠标移到屏幕左上角 `(<=2, <=2)` 会立即触发 `emergency_abort` 并锁存 `fused=true`，需 `reset_abort(confirm=true)` 才能恢复。

---

## 9. Coach 文本优先监考模式（方案 B+A：不改 YOLO · 先读文本 · 必要时才读图）

当用户要求你**监控运行中的自动对局程序（`autochess`）、根据词缀/首领给出实时战略指导、或多局后总结真实黑箱概率**时，按以下 4 步闭环运行：

### 9.1 先学机制与历史黑箱数据（开局 1 次）
- `cw_query(kind="kb", name="index")` 查看章节目录，按需拉取单个章节（如 `name="equipment_three_bucket_law"` / `name="boss_specific_counters"`），不要无参全量拉取；
- `cw_query(kind="blackbox_stats")` 读取已积累的真实跨局胜率与暴毙归因；
- 需要具体体系时 `cw_query(kind="dossier", name="阿格莱雅")`。

### 9.2 增量轮询：**先读文本，再看是否需要读图**
```
cw_coach(command="poll", since_offset=<上次 next_offset>, since_seq=<上次 latest_seq>)
```
- 返回体固定携带 **`reading_policy = "text_first"`** 与 `reading_policy_note`；
- `milestones[]` 每条都带 **结构化 `summary`**（`bosses` / `affixes` / `partner` / `board_front` / `board_back` / `bench` / `shop` / `bag` / `modal_cards` / `gold` / `pop` / `stage` / `hp`）以及 **`needs_image_review` + `image_review_reason`**；
- **决策依据优先取 `milestones[].summary`**（例如 `summary.bosses` 就是 3 位面首领、`summary.affixes` 就是全部敌方词缀，**不需要读 JPEG**）；
- `milestone_overview` 汇总 `{total, text_ready, needs_image_review, review_targets[]}`；**只有当某条 `needs_image_review === true`（典型为 `state.id == "unknown"`，或 boss_preview/弹窗 OCR 文本返回为空）时**，才打开该条 `path` JPEG 兜底核验；
- `strategic_logs` 已剥离 `combat_running` / `unknown` / 重复帧刷屏，只保留买卡/升人口/换主羁绊/装备合成/弹窗选卡/教练事件并折叠重复计数 `(×N)`；保存 `next_offset` 与 `milestones.latest_seq` 供下次增量拉取。
- 需要主动补拍时才 `cw_coach(command="capture_milestone", tag="check_board")`（这是兜底手段，不是常规流程）。

### 9.3 下发实时结构化战略指导（`autochess` 自动热加载生效）
```json
cw_coach(
  command="guide",
  primary_carry="阿格莱雅",
  main_bond="连击",
  support_bonds=["召唤", "能量", "治疗"],
  preferred_roles=["阿格莱雅", "星期日", "知更鸟", "藿藿", "风堇"],
  forbidden_roles=["瓦尔特", "卡芙卡"],
  priority_items=["火力风暴潮", "反重力皮靴", "光速螺旋桨", "高周波电锯"],
  avoid_items=["信心注入器", "很硬的甲", "幻造巨铠"],
  tempo_mode="fast_8",
  bosses_observed=["可可利亚", "史瓦罗", "合金机铠•帕姆王"],
  affixes_observed=["首领强化", "决战在即"],
  reasoning="词缀带护盾且首领高爆发，锁阿格莱雅单核速8，辅助带胜利之旗抵控"
)
```
- `autochess` 运行循环每 tick 按 `mtime` 零开销检测并热注入 `CurrencyWarPolicyEngine`（锁定唯一主 C、设置主/副羁绊、优先/禁用角色、节奏模式），同时同步到置顶悬浮窗。
- `bosses_observed` / `affixes_observed` **优先从 `summary.bosses` / `summary.affixes` 直接抄**（文本来源），不要为了填这两个字段去读图。
- 需要撤销全部指导时用 **`cw_coach(command="clear_guidance")`**。

### 9.4 结算归档反哺黑箱概率（每局结束 1 次）
- 从 `settlement` 里程碑的 `summary` 读出最终段位/血量/阵容/暴毙原因（文本即可；仅当该条 `needs_image_review === true` 才读图）；
- `cw_coach(command="record_match", record={...})` 持久化到 `coach_match_memory.jsonl` 并立即重算 `coach_empirical_stats.json`；
- 需要看全量统计时 `cw_coach(command="stats")`。

### 9.5 公共复盘经验记忆（`lessons` / `record_lesson` / `prune_lessons`）

| 命令 | 作用 | 关键参数 |
| :--- | :--- | :--- |
| `cw_coach(command="lessons")` | 读取 `agent_lessons_memory.md` 的文本摘要（置顶优先 + 最新优先） | `query`（关键词）、`limit`（默认 15）、`max_chars`（默认 **1500**，硬上限 **2400**） |
| `cw_coach(command="record_lesson")` | 写入/原位更新**一条**教训（同 `match_id` 或同文本会原位替换） | `lesson`（**必填，硬上限 140 字**）、`match_id`、`primary_carry`、`main_bond`、`outcome`、`rank_grade`、`pinned` |
| `cw_coach(command="prune_lessons")` | 裁剪旧条目（置顶条目永不被裁） | `keep`（默认 10）、`match_id`（删单条）、`clear_non_pinned`（清空全部非置顶） |

- 返回体：`lessons` → `{total_entries, returned_entries, char_count, max_chars, entry_max_chars, max_entries, entries[], text}`；`record_lesson` → `{entry, replaced, truncated, pruned_count, total_entries}`；`prune_lessons` → `{removed, remaining}`。
- CLI 对应：`& $CW coach lessons --max-chars 1500`、`& $CW coach record-lesson --lesson "..." --carry 阿格莱雅 --bond 连击 --outcome clear --grade SSS`、`& $CW coach prune-lessons --keep 10`。

---

## 10. 自动战斗 / 画面波动**禁读图**铁律（最高优先级）

> 这是本文件里唯一可以覆盖其他所有「读图纪律」的硬门控：**自动战斗与切屏波动期间，严禁任何形式的读图。**

**只要下列任一条件成立，绝对禁止调用 `save_annotated`、禁止打开/读取任何截图文件（`read_file` / 多模态看图 / 里程碑 JPEG）：**

| 判据 | 含义 |
| :--- | :--- |
| `hud.auto_combat === true` | 战斗态三源合一（`in_action` ∨ 自动战斗控件 ∨ `state.id=="combat"`） |
| `hud.in_action === true` | 出战按钮处于「行动中」 |
| `hud.auto_battle_visible === true` | 帧内检出 `btn_auto_battle`（自动战斗已开启） |
| `state.id === "combat"` | 状态机判定为战斗态 |
| `hud.screen_fluctuating === true` | 战斗切屏 / 特效转场波动期 |

**正确做法（唯一）**：直接 `cw_act(action="wait_until", params={"until": "combat_end"})`（自动战斗）或
`cw_act(action="wait_until", params={"until": "ready"})`（波动期/等画面稳定），让守护进程本地低频轮询，**不要逐帧看图**。

**插件已替你判定，不要重复猜测**：
- 上述状态成立时 `observe` 会附带 `hud.do_not_read_image: true` 与 `hud.recommended_action`（`wait_until(until="combat_end")` / `wait_until(until="ready")`），**照做即可**；
- `wait_until` 的战斗判据同样是三源合一（`in_action` ∨ `auto_battle_visible` ∨ `auto_combat` ∨ `state.id=="combat"`），`until="ready"` 还额外要求 `screen_fluctuating == false`，所以**不会在战斗中途误判为「已就绪」**；
- Coach 侧同样如此：`derive_image_review()` 对 `combat` / `auto_combat` / `auto_battle_visible` / `in_action` / `screen_fluctuating` 帧**强制返回 `needs_image_review = false`**，这些里程碑永远不会要求你读图。

---

## 11. 局后公共经验教训记忆（`agent_lessons_memory.md`）与字数控管

**文件**：`autochess/data/knowledge/agent_lessons_memory.md`（跨对局公共记忆，所有会话共享）。

### 11.1 硬约束（写入前必须自查）

| 约束 | 数值 |
| :--- | :--- |
| 单条教训正文 | **<= 140 字（硬上限）**，实际建议 **<= 120 字** |
| 文件条目上限 | **15 条**，超出按 FIFO 淘汰最旧的非置顶条目（`pinned` 条目永不被裁） |
| 单次读取预算 | 默认 **1500 字**，**绝对硬上限 2400 字**，最小 200 字 |
| 写入频率 | **每局结算恰好 1 条**，绝不写流水账、绝不编造对局或数值 |

### 11.2 标准闭环

1. **开局读一次**：`cw_query(kind="lessons", max_chars=1500)`（CLI：`& $CW query lessons --max-chars 1500`），读取返回的 `text` 作为本局先验经验；**不要**每回合重复读。
2. **每局结算写一条**：`cw_coach(command="record_lesson", lesson="…<=120字…", primary_carry="阿格莱雅", main_bond="连击", outcome="clear", rank_grade="SSS", match_id="…")`。
   - 同 `match_id` 或同文本会**原位替换**（幂等，不会刷屏堆积）；超长会被自动截断到 140 字并标记 `truncated: true`；
   - 只有真正值得跨局复用的结论才写（如「位面2前必须换下非关联纯主C」「阿格莱雅绑定星期日+胜利之旗抵控」）。
3. **按需裁剪**：`cw_coach(command="prune_lessons", keep=10)`；删单局用 `match_id=...`；清空非置顶用 `clear_non_pinned=true`。
4. **置顶重要结论**：`pinned=true`（如用户明确要求长期记住的教训），裁剪时受保护。

### 11.3 写作模板（一条只讲一件事，可执行、可验证）

- 好：`阿格莱雅单核必须在位面2前凑齐火力风暴潮+反重力皮靴，否则中期掉战力暴毙。`（38 字）
- 好：`词缀带控时辅助位必带胜利之旗抵控，否则高速循环被打断。`（28 字）
- 差：把整局买卖流水账写进去（超 140 字、无复用价值、禁止）。

---
## 12. 游戏右上角 Tauri 悬浮窗与思路播报（必须主动执行）

由于你接管操作时《崩坏：星穹铁道》窗口始终在最上方，玩家看不到背后的对话窗，请保持：

- **悬浮窗形态**：桌面端原生 **Tauri HUD**，精准贴合**游戏窗口右上角**（物理像素）、**全鼠标穿透**、**失焦不隐**、`WDA_EXCLUDEFROMCAPTURE` 防截屏遮挡；`F9` 随时显隐。
- **零进程**：它由 CurrencyWarDesktop 常驻托管，**不要再拉起 PyQt6 / pythonw 悬浮窗**（旧 `overlay.py` 已彻底退役）。
- **推流链路**：`cw_overlay(command="say")` → `POST /api/v1/agent/overlay/push` → `EventBus` 主题 `agent.feed` → WebSocket `/ws/events` → 右上角 HUD 实时刷新。

1. **开局唤醒并确认**：`cw_overlay(command="open")`（CLI：`& $CW overlay open`；返回 `mode:"tauri_hud"` 即正常，属纯通告，不会创建进程）。
2. **主动说说接下来想做什么**：每次关键决策（定阵容、开店买/刷/留钱、合装备、弹窗三选一、出战前），用 **1~3 句简短口语化思路** 推送到悬浮窗：
   - 独立发言：`cw_overlay(command="say", thinking="2-3 有 42 金币，场上已 4 连击", next_plan="买刻律德菈并给阿格莱雅合火力风暴潮，留 30 金币吃息", output="稳血走连击主 C 路线")`
   - 或直接附带在动作上（零额外轮次）：`cw_act(action="buy", params={"index": 0}, thought="补连击核心", next_plan="买完看是否拉人口留 30 息", observe_after=true)`
   - 不要把整段原始 JSON 抄进悬浮窗。
3. **结束后收尾**：`cw_overlay(command="close")` 通知 HUD 收起（不是杀进程）；**不要** `cw_daemon(command="stop")`（统一后端由桌面端托管，关闭桌面端才会真正结束后端）。

---

## 13. 安全铁律与故障恢复（踩线必被底层拦截）

| 铁律 | 表现 | 正确恢复 |
| :--- | :--- | :--- |
| **`dry_run` 单调收紧** | 禁止 `True -> False`；`/config` 返回 `monotonic_dry_run_violation` | 需要实机就用 `cw_daemon(command="start", dry_run=false)`（UAC 提权重启），**不要试图用 `cw_config(dry_run=false)` 放开** |
| **`click_mode` 白名单** | 仅 `physical` / `fast_restore`；`background_msg` 已弃用并拒绝（`unsupported_click_mode`） | 用默认 `physical` |
| **前台守护** | `window_not_foreground` 时所有实机输入被拦截 | `cw_act(action="focus")` 后重试 |
| **行动中禁点出战** | `in_action_blocked` | `wait_until(until="ready")` |
| **弹窗不用 buy** | `modal_active` | `pick_card` / `confirm` / `safe_exit` |
| **受保护单位** | `protected_unit` | 换别的打工卡，别硬卖 |
| **`随便骰子` 零装备** | `slot_not_empty` | 换一个 0 装备的角色，或先用 `click_item` 开箱 |
| **`batch` 移位句柄** | `shifting_handle_in_batch` | 拆分多次 `cw_act`，或显式 `allow_shifting_handles=true` |
| **物理急停熔断** | `status.fused == true`，所有动作 `emergency_abort` | `cw_act(action="reset_abort", params={"confirm": true})` |
| **未知动作** | `unknown_action` | 只用本文件第 6 节列出的 28 个动作名 |

---

## 14. 工具总览（恰好 8 个 `cw_*` 原生工具）

| 工具 | 作用 |
| :--- | :--- |
| `cw_status` | 经**桌面端统一后端 18765**（`/api/v1/agent`）读窗口/前台/管理员/熔断（`fused`）/Tauri 悬浮窗状态，`lite=true` 极简 |
| `cw_daemon` | `start` 只复用桌面端统一后端、`stop` 拒绝强杀托管后端、`status` 报运行模式、`release` 释放 Agent 实机接管锁 |
| `cw_observe` | 按需单帧结构化快照（`compact`/`lite`/`fields`/`with_hints`）；战斗/波动期自动带 `hud.do_not_read_image` + `hud.recommended_action` |
| `cw_act` | 28 个语义动作 + `batch`（`observe_after` 回执即快照） |
| `cw_config` | 运行期安全/输入/采帧参数（`dry_run` 只能收紧） |
| `cw_query` | **18 类**只读查询（含 `prior` 蒸馏先验与跨局经验 `lessons`，支持 `limit`/`offset` 分页与 `max_chars` 控字数） |
| `cw_overlay` | **游戏右上角 Tauri 悬浮窗** `say`（实时 push）/ `clear` / `open` / `close` / `status`（`mode:"tauri_hud"`，零 PyQt 进程） |
| `cw_coach` | `poll` / `capture_milestone` / `guide` / `clear_guidance` / `record_match` / `stats` / **`lessons` / `record_lesson` / `prune_lessons`**（文本优先 + 公共复盘记忆） |
