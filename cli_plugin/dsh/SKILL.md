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

- **如果你当前已挂载 `cw_daemon` / `cw_observe` / `cw_act` / `cw_coach` 等原生工具（DSH 环境）**：**全程只调用这 8 个 `cw_*` 原生工具**，不要去终端执行 `cw.cmd`！
- **如果你没有 `cw_*` 原生工具（Antigravity / 独立终端环境）**：**全程调用 PowerShell CLI**：
  ```powershell
  $CW = "A:\StarRailAutoChess\cli_plugin\cw.cmd"
  # 或 Antigravity 插件内置路径：C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw.cmd
  ```

---

## 1. 职责边界与核心原则（结构化数据优先 · 尽量少读图）

- **插件负责（低速按需感知 + 操控 + 知识库）**：默认以**低开销按需单帧模式（`capture_mode="on_demand"`，不常驻 60fps 后台截屏，最小截屏间隔 `0.35s`，流模式限速 `2 FPS`）**捕获游戏画面，经 YOLO + ArcFace ONNX + DeepMetric + 星级模板 + PaddleOCR 完成全量解析，输出结构化 JSON 与语义句柄（`front:i` / `back:i` / `bench:i` / `shop:i` / `bag:i` / `card:i` / `mineral:i` / `btn:*`），并负责 DPI 换算、Win32 `SendInput` + WindMouse 拟人键鼠操控、前台守护与 `Shift+ESC` / 左上角物理熔断、S2 赛季 SSOT 知识查询。
- **你（Agent）负责（纯结构化数据决策）**：直接读取 `observe()` 返回的结构化 JSON（`state` / `hud` / `board` / `bench` / `shop` / `bag` / `modal` / `buttons` / `ocr_summary` / `hints`）完成阵容/经济/买卖/站位/装备/弹窗决策并下发语义指令。
- **JSON-First 与极致省 Token 原则（尽量少读图 · 严禁等待期全量轮询）**：
  1. **默认紧凑输出**：`cw_observe` 与 `cw_act(observe_after=true)` 已默认 `compact=true`（自动省去 ~29% 的冗余 `box/center` 像素坐标；仅确需原始坐标时传 `compact=false` / `--full`）。
  2. **等待期优先用本地 `wait_until`，手动轮询必开 `lite=true`**：战斗（`hud.in_action == true`）、过场或结算等待时，**优先调用 `cw_act(action="wait_until", params={"until": "ready"})`**（由 Python 守护进程本地按 2.5s 低频自轮询，1 次调用替代 60 轮 LLM 空转）；若需手动轮询，必须传 **`cw_observe(lite=true)`**（≤ 260 字符，且帧未变时自动返回 `unchanged: true` 跳过重复识别）或 `fields=[...]`，**严禁在等待期拉全量盘面或开 `with_hints=true`**。
  3. **`with_hints` 仅备战期开启**：只在 `shop_decision` / 备战期首次决策观察时传 `with_hints=true`；战斗、结算、弹窗期间不要开 `with_hints`。
  4. **动作回执即快照**：`observe_after=true` 返回的 `observation` 已是动作后的最新帧，不要紧接着再调一次 `cw_observe()` 读同一帧。
  5. **常规回合严禁抓图/读图**：不要在正常回合传 `save_annotated` 或调用看图工具。当 `state.id == "unknown"` 时系统会**自动附带像素诊断 `diagnostics`（`frame_changed`/`diff_mean`/`brightness`/`dhash`）**，可直接据此分辨黑屏加载、画面静止或动画播放；仅在极端异常无法解释时才临时 `save_annotated="temp"` 排障。
  6. **匹配低速 `on_demand` 截屏语义**：`observe` 之间内核不自动后台采帧（空闲 0% 截屏占用），等待状态翻转需用 `wait_until` 或 `wait + observe(lite=true)`。
  7. **前台守护显式恢复**：若任何动作返回 `ok: false, reason: "window_not_foreground"`，立刻调 `cw_act(action="focus")` 切回游戏前台再重试，切勿盲目轮询。

---

## 2. 开局固定 4 步冷启动（严格按顺序执行，杜绝 UAC/失焦/无句柄报错）

1. **启动热守护进程（端口 `127.0.0.1:18766`，默认自动随游戏维护置顶悬浮窗）**：
   - 实机接管（自动弹 UAC 提权为管理员，并由管理员守护进程随游戏自动拉起/隐藏/关闭悬浮窗，稳压在游戏窗口之上）：`cw_daemon(command="start")`（CLI：`& $CW daemon start`）
   - 演练测试（不发真键鼠、不弹 UAC）：`cw_daemon(command="start", dry_run=true)`；确认切实机时再调 `cw_daemon(command="start", elevated=true)`
   - **禁止**在没调 `cw_daemon(command="start")` 的情况下直接调 `cw_act`（句柄表依赖运行中的守护进程内存）。
2. **确认置顶思维悬浮窗（随游戏自动显隐与退出）**：
   - 守护进程已默认开启随游戏悬浮窗，DSH 中你的文本回复与思考也会**自动镜像**到悬浮窗上（游戏在前台时显示、切后台/最小化自动隐身、关闭游戏或停服自动退出）；如需手动重开可调 `cw_overlay(command="open")`。
3. **核验窗口与前台焦点**：
   - 调 `cw_status(lite=true)`（CLI：`& $CW status --lite`），检查：
     - `window.found == true`（若为 `false` 提示用户先启动游戏）
     - 实机模式下 `admin == true`（若为 `false` 调 `cw_daemon(command="start", elevated=true)`）
     - 若 `window.foreground == false`，**必须先调 `cw_act(action="focus")`**（CLI：`& $CW act focus`）将游戏切到前台，否则所有键鼠点击会被明确拦截（`ok: false, reason: "window_not_foreground"`）。
4. **首次感知（一切句柄操作的前置条件）**：
   - `cw_observe(with_hints=true)`（默认 `compact=true`；CLI：`& $CW observe --with-hints`）
   - **硬铁律**：每次界面变化后旧句柄坐标都会失效，执行动作时请带 `observe_after=true`（默认紧凑快照，且返回后直接复用，勿紧接着再调 `cw_observe()`）。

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
| **`combat` 且 `hud.in_action == true`** | **战斗行动中** | **严禁点 `battle`**（底层会自动拦截）！若未开自动战斗可按 `key({"key": "v"})`；**优先调用 `cw_act(action="wait_until", params={"until": "ready", "timeout_s": 45, "poll_interval_s": 2.5})`** 让守护进程本地等待至战斗结束或弹窗出现（零空转 Token）；若手动轮询必须用 `wait` + `cw_observe(lite=true)` |
| **`unknown`** | 过场动画或特殊界面 | **切勿盲点**！先读自动附带的 `diagnostics`（`brightness < 15` 为黑屏加载、`diff_mean < 1.5` 为静止、`diff_mean > 15` 为过场动画）与 `ocr_summary`/`buttons`；过场动画可直接 `cw_act(action="wait_until", params={"until": "ready", "timeout_s": 15})`；**仅在连续静止未知且 JSON/OCR 无法解释时**，才临时 `cw_observe(save_annotated="temp")` 看图兜底 |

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
| 等待 / 本地条件等待 / 重置 | `cw_act(action="wait", params={"seconds": 3.0})` / `cw_act(action="wait_until", params={"until": "ready", "timeout_s": 45})` / `reset_match` | `& $CW act wait --seconds 3.0` / `wait-until --until ready` / `reset-match` |
| 原始坐标兜底 | `cw_act(action="click", params={"x": 0.5, "y": 0.85, "normalized": true})` / `drag` `{"x1":..,"y1":..,"x2":..,"y2":..,"normalized":true}` | `& $CW act click --x 0.5 --y 0.85 --normalized` |
| 批量原子动作 | `cw_act(action="batch", params={"actions": [{"action":"buy","index":0},{"action":"buy","index":2}], "delay_s": 0.22}, observe_after=true)` | `& $CW act batch --json '[...]' --observe-after` |

### 赛季知识查询（`cw_query` / `cw query`）
- `cw_query(kind="summary")` / `role` (`name="阿格莱雅"`) / `bond` (`name="连击"`) / `item` (`name="武器大师"`) / `recipe` (`name="折叠小刀"`) / `guides` (`bond="连击", limit=5`)
- **教练模式必查知识库**：`cw_query(kind="kb")`（S2 机制、三桶装备铁律、官方垃圾攻略避坑、VLM 里程碑读图指南）、`cw_query(kind="dossier", name="阿格莱雅")`（精选高难主 C 实战档案）、`cw_query(kind="blackbox_stats")`（跨局真实黑箱经验胜率表）。

---

## 9. 多模态 LLM 监考与实时指导模式（方案 B+A：不改 YOLO · 关键节点看图 + 清洗日志 + 跨局黑箱概率）

当用户要求你**监控运行中的自动对局程序（`autochess`）、根据词缀/首领给出实时战略指导、或在多局后总结真实黑箱概率分布**时，按以下 4 步闭环运行（无需频繁接管每一步键鼠）：

1. **先学机制与历史黑箱数据（开局 1 次）**：
   - 调 `cw_query(kind="kb")` 学习 S2 核心铁律（**单主 C 输出装 3/3 铁律、严禁轻信高风险官方垃圾/赌狗攻略、非关联纯主 C 位面 2 前必须换下、专辅硬约束**）；
   - 调 `cw_query(kind="blackbox_stats")` 读取已积累的真实跨局胜率与暴毙归因（按主 C / 词缀 / 首领 / 主 C×词缀）；需要查具体体系时调 `cw_query(kind="dossier", name=...)`。
2. **增量轮询清洗日志 + 按需读取关键阶段清晰截图（零战斗噪音）**：
   - 调 `cw_coach(command="poll", since_offset=..., since_seq=...)`（CLI：`& $CW coach poll --since-offset ... --since-seq ...`）。
   - 返回的 `strategic_logs` 已自动剥离 `combat_running` / `unknown` / 重复帧刷屏，只保留买卡/升人口/换主羁绊/装备合成/弹窗选卡/教练事件并折叠重复计数 `(×N)`；请保存返回的 `next_offset` 与 `milestones.latest_seq` 供下次增量拉取。
   - 当 `milestones.milestones[]` 出现新截图时，**用你的原生多模态看图能力直接读取该 JPEG 路径**（重点优先读 `boss_preview`：识别 3 个位面首领、奇遇伙伴与全部敌方词缀；其次按需读 `env_select` / `strategy_select` / `protagonist_select` / `stage_2_1` / `stage_3_1` / `low_hp_alert` / `settlement`）。如需主动补拍当前画面，可调 `cw_coach(command="capture_milestone", tag="check_board")`。
3. **下发实时结构化战略指导（`autochess` 自动热加载生效）**：
   - 结合 VLM 读到的首领/词缀、精选档案 `dossier` 与历史黑箱胜率，调用：
     ```json
     cw_coach(
       command="guide",
       primary_carry="阿格莱雅",
       main_bond="连击",
       support_bonds=["治疗", "护盾"],
       preferred_roles=["阿格莱雅", "星期日", "风堇", "刻律德菈"],
       forbidden_roles=["瓦尔特", "卡芙卡"],
       priority_items=["武器大师", "风起之时", "破晓"],
       tempo_mode="fast_8",
       bosses_observed=["萨姆", "史瓦罗", "幻胧"],
       affixes_observed=["敌方行动提前", "回合开始护盾"],
       reasoning="词缀带护盾且首领为高爆发，避开慢热DoT陷阱，锁阿格莱雅单核速8补盾奶"
     )
     ```
   - `autochess` 运行循环每 tick 按 `mtime` 零开销检测并热注入 `CurrencyWarPolicyEngine`（锁定唯一主 C、设置主/副羁绊、优先抓取与禁用防坑角色、节奏模式），同时自动同步到置顶悬浮窗。
4. **结算归档反哺黑箱概率（每局结束 1 次）**：
   - 看到 `settlement` 里程碑截图后，读出最终段位、血量、阵容与暴毙/通关原因，调用 `cw_coach(command="record_match", record={...})` 持久化到 `coach_match_memory.jsonl` 并立即重算 `coach_empirical_stats.json`，供后续所有对局直接查询！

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
