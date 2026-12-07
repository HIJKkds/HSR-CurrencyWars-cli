---
name: currency-wars-cli
description: >-
  Drive Honkai: Star Rail Currency Wars via the local vision & human-like input plugin (`dsh-currency-wars`
  native DSH tools `cw_*` or `cw.ps1`/`cw.cmd` CLI). The plugin owns screen capture, YOLO/ArcFace/DeepMetric/OCR
  perception, board state JSON serialization, Season 2 SSOT lookup, and safe Win32 mouse/keyboard execution;
  you (the AI agent) focus purely on gameplay strategy and decision-making.
  触发场景：用户要求在 DSH/Antigravity 中观察、分析、建议或接管操控《崩坏：星穹铁道》货币战争对局。
---

# 货币战争（Currency Wars）Agent 实战操控规范（DSH + MCP + CLI 统一版）

> **能力真源**：恰好 **8 个 `cw_*` 工具**、**19 类 `cw_query`**（含一站式 `playbook` 主 C 合订本，`equipment` 自动别名至 `item`）、**30 个 `cw_act` 语义动作**（含原子级 `roll_and_buy` 搜牌与 `advance` 翻页别名）；
> 契约 [contract/cw-bridge.v1.json](../../contract/cw-bridge.v1.json) 与本文件由回归套件自动交叉校验。

---

## 0. 入口与单后端原则（严禁混用入口或另起进程）

- **已挂载 `cw_*` 原生 / MCP 工具**：全程只调 8 个 `cw_*` 工具，不要在终端调 `cw.ps1`/`cw.cmd`。
- **纯终端回退**：优先用 PowerShell 包装器 `cw.ps1`（绕过 `cmd.exe` 转义，支持 stdin 管道），CMD 环境回退 `cw.cmd`：
  ```powershell
  $CW = "<repo_root>\cli_plugin\cw.ps1"
  ```
  - 含引号或 `->` 的长参数优先用 `--b64` / `--thought-b64` / `--stdin` / `--json -`（PowerShell 5.1 传原生 JSON 易吞双引号）。
- **唯一受控后端**：所有工具直连桌面端 **CurrencyWarDesktop** 托管的 `http://127.0.0.1:18765`（`/api/v1/agent`），同时托管**游戏右上角原生 Tauri 悬浮窗**（`F9` 显隐、全穿透、防截屏）。
  - 在线复用：`cw_daemon(command="start")`；离线返回 `desktop_backend_not_running` 时**提示用户打开桌面端**，不要另起独立进程或 PyQt 悬浮窗。
  - 结束接管交还控制权：`cw_daemon(command="release")`。

---

## 1. 每局 SOP（每局只做 1 次 · 强引导查库，省 6~8 轮查询）

> 系统采用**强引导而非硬拦截**：1-1 与 `boss_preview` 阶段若本局未查过 `lessons`/`playbook`，`hud.knowledge_guidance` 会自动提示下一步查询（不会卡死操作）。请严格按下面 5 步走完每局闭环：

1. **开局核验与定量配额**：
   - `cw_status(lite=true)` 确认 `window.found == true`、`admin == true`、`fused == false`（熔断则先 `reset_abort(confirm=true)`）；
   - 用户指定打 `n` 局时先调 `cw_config(target_matches=n)`（`0` 无限；已持久化，后端重连自动恢复）。达到配额时 `hud.match_quota.quota_reached === true`，立即停手汇报并 `cw_daemon(command="release")`。
2. **唤醒悬浮窗**：`cw_overlay(command="open")`（纯通告 Tauri HUD）。
3. **读 1 次跨局经验**：`cw_query(kind="lessons", max_chars=1500)`（绝不每回合重复读）。
4. **看首领预览 → 锁定唯一主 C → 查 1 次 `playbook` 合订本**：
   - 遇 `boss_preview` 直接读纯文本 **`modal.boss_preview`**（3 首领 / 词缀 / 奇遇伙伴 / 克制对策），**不需要读图**；
   - 定下本局主 C 后，**立刻调 1 次 `cw_query(kind="playbook", name="<主C名>")`** —— 1 次拿齐主 C 费用/前后排限制、全部搭档辅助的前后排限制、Top 2 高权攻略、BIS 核心成装与展开散件配方、适配光环 Top 4、本局首领/词缀对策及红线。
   - **因果决策纪律**：首领/体系建议按「机制 → 解法」灵活应对（例如亚婆离 70% 血开启非欢愉减伤屏障，来牌顺可走欢愉，来牌不顺不要硬塞散装欢愉挂件，改为拉高主 C 成装与清杂续航）。
5. **每局结算收尾**：
   - `cw_coach(command="record_lesson", lesson="<=120字可复用教训", primary_carry="...", main_bond="...", outcome="clear|lose", rank_grade="SSS|SS|A", match_id="...")`；
   - 结束时 `cw_overlay(command="close")` + `cw_daemon(command="release")`。

---

## 2. 每回合 SOP（核心循环 · 文本优先 · 极致省 Token）

收到 `cw_observe(with_hints=true)`（仅备战首次开 `with_hints`，默认 `compact=true`）后，**先看 `hud.phase` 和 `hud.is_modal`**，按表一键路由：

| 判定条件（`hud.phase` / `state.id`） | 含义 | 唯一正确动作闭环 |
| :--- | :--- | :--- |
| **`hud.do_not_read_image == true`** / **`hud.phase == "in_combat"`** / **`hud.screen_fluctuating == true`** | 战斗行动中或切屏波动期 | **绝对禁读图、禁点 `battle`**！直接 `cw_act(action="wait_until", params={"until": "combat_end", "timeout_s": 180})`（波动期改 `until="ready"`；高难长战斗支持到 `600s`）。 |
| **`hud.is_modal == true`**（`env_select` / `strategy_select` / `supply` / `encounter` / `tea_break` / `special_multi_select`） | 多选一或事件弹窗 | **严禁调 `buy`**！先读 `modal.cards[].ocr` / `modal.text`（看到 `modal.danger_warning` 立即止步防覆盖 T1 光环！），再 `pick_card(index=i, confirm=true, observe_after=true)`；需连选多张用 `confirm=false` 串联后再 `confirm`；单列刷新用 `modal.cards[i].refresh_handle` 调 `refresh`。 |
| **`state.id == "protagonist_select"`** | 主角光环置位 | 读 `modal.protagonist_slot`（`protagonist:0` 锚定居中光环槽）和 `modal.mini_board`（`mini:i`），调 `set_protagonist(from="mini:i"\|"front:i"\|"角色名", to="protagonist:0")`；若回执出现 `confirm_dialog_detected` 先核对 `danger_warning`。 |
| **`hud.phase == "settlement"`** / **`boss_preview`** / **`lobby`** | 结算 / 预览 / 大厅 | `boss_preview` 先读 `modal.boss_preview`；结算翻页直接用 `advance`（自动优先 `confirm` 再 `battle`），大厅开始调 `battle`/`confirm`（新局调 `reset_match`）；无按钮可 `click(x=0.5, y=0.85, normalized=true)`。 |
| **`hud.phase == "prep"`**（含 `shop_decision` 与关店备战 `combat`） | **回合备战运营期** | 按固定顺序快速执行：① `pickup_all_minerals(rescan=true)` → ② 备战席 `clickable_box==true` 调 `click_item` → ③ 需要大 D 搜牌用 **`roll_and_buy`**（常规商店内用 `1-5`/`D` 快捷键一次跑完多轮，速度提升 5~10x）；单买/升人口用 `buy` / `buy_exp(times=N)`（关店期自动走 `F` 快捷键）→ ④ 按 `playbook.support_positions` 执行 `deploy`/`swap`/`retract`/`sell`（涉后排自动关店防遮挡）→ ⑤ `equip` 合装穿装（看回执 `detail.post_bag`）→ ⑥ `battle(thought="...", next_plan="...")` → ⑦ `wait_until(until="combat_end", timeout_s=180)`。 |
| **`state.id == "unknown"`** | 过渡帧或未识别界面 | 若 `brightness < 14` / `> 235` / `diff_mean > 15` / `screen_fluctuating` → `wait_until(until="ready", timeout_s=15)` **严禁读图**；若画面稳定且返回了 **`unknown_fallback`**（`do_not_read_image == false`），**多模态 Agent 读 `unknown_fallback.image_path`，纯文本 Agent 按 `unknown_fallback.ocr_elements[].center` 直接 `click`**。 |

### 省 Token 四原则
1. 动作带 `observe_after=true` 后直接复用返回快照，**不要**立刻再调一次 `cw_observe()`。
2. `with_hints=true` 只在备战期首次规划开启，弹窗/战斗/结算全部关闭。
3. 战斗/过场等待全部交给本地 `wait_until`（默认 `confirm_frames=2` 防黑屏/白光闪帧，点出战后内置 `4.5s` 进战宽限期防抢跑）；手动轮询必须用 `cw_observe(lite=true)`。
4. 常规回合严禁传 `save_annotated` 或调用看图工具。
5. **未识别 `slot_shop` 标注区 OCR 兜底**：如果视觉识别模型无法辨认某个 `slot_shop`（`shop[].needs_ocr == true` / `name` 为 `"unknown"` 或空，快照会保留该卡标注框 `box` 并附带 `hud.shop_ocr_hint`），且当前程序未执行 OCR（如 `run_ocr=false` 或 `ocr` 为空），可执行一次针对该标注区域的 OCR（优先调 `cw_observe(run_ocr=true)`，或仅对该 `box` 标注区域执行一次局部 OCR），无需整屏盲目看图。
6. **特殊不可动/不可卸装单位与未知角色红线**：`杨叔`（`ys`）、`三月兔`（`syt`）、`佩佩`（`pp`）属于不可移动、不可出售、装备不可卸下的特殊单位，严禁对其执行移动/下场/换位/出售/拆装；对于识别模型不认识的角色（`unknown` / 未知角色）直接跳过不处理。

---

## 3. 高发参数陷阱与底层保护速查（必看）

| 陷阱 / 场景 | 正确做法 |
| :--- | :--- |
| **`hud.phase` vs `state.id`** | 关店备战期 `state.id` 可能是 `"combat"`，但 `hud.phase == "prep"` 且 `hud.auto_combat == false`；**判断能否操作一律以 `hud.phase` 和 `hud.auto_combat` 为准**。 |
| **`swap` / `retract` / `sell` 混用** | `swap` 仅限场上↔场上；`retract` 是场上→备战席空位（省略 `to` 自动找空位）；`sell` 是拖出售区（受保护单位会被 `protected_unit` 拦截）。 |
| **`batch` 移位句柄护栏** | `bag:*` 与 `mineral:*` 操作后索引会前移，默认禁止同批连操（`shifting_handle_in_batch`）。捡矿请用 **`pickup_all_minerals`**，穿装单步调用并读 `detail.post_bag`。 |
| **PowerShell `cw.ps1` 传 JSON** | 避免裸传双引号 JSON 或裸 `-`，改用 `--b64 <base64>` 或管道 `'[{"action":"buy","index":0}]' \| & $CW act batch --stdin`。 |
| **`hud.gold_conflict == true`** | 当 `hud.gold` 与 `buttons.gold.ocr` 冲突时底层会显式标出 `gold_candidates`（`hud`/`btn_ocr`/`ledger`），不要盲信单次截断数字。 |
| **`buttons.extra` 坐标** | `compact=true` 下已默认保留 `buttons.extra[].center`，可直接用句柄 `btn:extra:k` 或 `center` 点击，不必重跑 `--full`。 |
| **自动重聚与单帧漏检自愈** | 实机动作默认内置 `auto_focus=true`（短暂失焦自动切回前台）；`shop_open` 但空 `shop[]` 或备战空 `front[]` 会自动补采 1 帧。 |
| **装备三桶与随便骰子** | 输出装给唯一主 C，防御/辅助装（含`武器大师`）与星徽给辅助；**`随便骰子` 仅允许穿给 0 装备角色**（否则 `slot_not_empty` 拦截）。 |
| **`blackbox_stats` 置信度** | 每项带 `confidence`（`high` ≥10 / `medium` ≥5 / `low_sample` <5），低样本统计只作弱参考，不要因 1 局结果盲目改阵。 |
| **`dry_run` 与物理急停** | `dry_run` 只允许单调收紧（`false→true`）；玩家按 `Shift+ESC` 或鼠标移左上角触发 `fused=true`，需 `reset_abort(confirm=true)` 恢复。 |

---

## 4. `observe()` 返回结构精简速查

```json
{
  "state": { "id": "shop_decision", "score": 0.92, "candidates": [...] },
  "hud": {
    "stage": "2-3", "phase": "prep", "gold": 42, "hp": 76,
    "current_pop": 4, "max_pop": 5, "trailblaze_power": 20,
    "shop_open": true, "is_modal": false, "shop_surface": "regular_shop",
    "in_action": false, "auto_combat": false, "screen_fluctuating": false,
    "gold_conflict": false, "knowledge_guidance": {"ready": false, "next_queries": [...]}
  },
  "board": { "front": [{"handle":"front:0","name":"阿格莱雅","star":2,"items":["火力风暴潮"]}], "back": [...] },
  "bench": [{ "handle": "bench:0", "name": "简易武装箱", "clickable_box": true }],
  "shop":  [{ "handle": "shop:0", "index": 0, "name": "刻律德菈", "cost": 4, "ocr": "..." }],
  "bag":   [{ "handle": "bag:0", "index": 0, "name": "折叠小刀", "kind": "equipment" }],
  "minerals": [{ "handle": "mineral:0", "index": 0 }],
  "buttons": { "battle": {...}, "confirm": {...}, "refresh": {...}, "refresh_all": [...], "extra": [{"handle":"btn:extra:0","ocr":"关闭","center":[1860,90]}] },
  "modal": { "title": null, "cards": [...], "text": "...", "danger_warning": false, "boss_preview": {...}, "protagonist_slot": {...} },
  "unknown_fallback": { "image_path": "...", "ocr_elements": [{"text":"...","center":[960,540]}] },
  "ocr_summary": "...",
  "hints": { "active_bond_counts": {...}, "craftable_recipes": [...], "interest": {...} }
}
```

---

## 5. 全 30 语义动作速查表（`cw_act` / `cw.ps1 act`）

> 槽位动作兼容 `handle` / `target` / `from` / `unit` / `item` 别名；思考播报兼容 `thought`/`thinking`、`next_plan`/`plan`；`cw overlay say "文本"` 支持位置参数直写；`cw overlay close` 自动清空本局播报。
> 常规商店快捷键：`1`~`5` 买对应槽位、`D` 刷新商店、备战棋盘 `F` 买经验（`roll_and_buy` 默认开启，`buy`/`refresh`/`buy_exp` 可选 `use_hotkey: true`）。

| # | 动作 | `cw_act` 关键参数 | CLI 示例（`& $CW act ...`） |
| :-- | :--- | :--- | :--- |
| 1 | `focus` | `{}` | `focus` |
| 2 | `buy` | `{"index": 0}` / `{"handle": "shop:0", "use_hotkey": false}` | `buy --index 0 --observe-after` |
| 3 | `refresh` | `{"index": 0, "use_hotkey": false}`（弹窗单列用 `refresh_handle`） | `refresh --observe-after` |
| 4 | `buy_exp` | `{"times": 4, "delay_s": 0.14}`（1..30 连买；关店期自动按 `F`） | `buy-exp --times 4 --observe-after` |
| 5 | `toggle_shop` | `{"settle_s": 0.35}` | `toggle-shop --observe-after` |
| 6 | `battle` / `advance` | `battle({})`；`advance({})` 结算翻页优先 `confirm` 再 `battle` | `battle` / `advance --observe-after` |
| 7 | `confirm` | `{}` | `confirm --observe-after` |
| 8 | `pick_card` | `{"index": 1, "confirm": true, "delay_s": 0.22}` | `pick-card --index 1 --confirm --observe-after` |
| 9 | `deploy` | `{"bench": 0, "to": "front"\|"back"\|"front:2"}`（涉后排自动关店） | `deploy --bench 0 --to front --observe-after` |
| 10 | `swap` | `{"a": "front:0", "b": "back:0"}`（仅场上槽位） | `swap --a front:0 --b back:0 --observe-after` |
| 11 | `sell` | `{"bench": 4}` / `{"unit": "front:1"}` | `sell --unit bench:4` |
| 12 | `retract` | `{"from": "front:0", "to": "bench:2"}`（`to` 可省） | `retract --unit front:0` |
| 13 | `set_protagonist` | `{"from": "mini:1"\|"front:1"\|"角色名", "to": "protagonist:0"}` | `set-protagonist --unit mini:1` |
| 14 | `equip` | `{"bag": 0, "to": "front:0"}` / `{"item": "bag:0", "to": "front:0"}` | `equip --item bag:0 --to front:0` |
| 15 | `click_item` | `{"bench": 8}` / `{"bag": 0}`（武装箱内置开箱校验+重试） | `click-item --bench 8` |
| 16 | `pickup_mineral` / `pickup_all_minerals` | `pickup_all_minerals({"rescan": true})`（推荐一键全拾） | `pickup-all-minerals --observe-after` |
| 17 | **`roll_and_buy`** / `roll_until` | `{"targets": ["阿格莱雅","瓦尔特"], "max_rolls": 15, "min_gold": 30}`（快捷键 `1-5`+`D` 原子连搜） | `roll-and-buy --targets "阿格莱雅,瓦尔特" --max-rolls 15 --min-gold 30` |
| 18 | `open_train_shop` | `{}`（常规商店展开时自动先收起防误买） | `open-train-shop --observe-after` |
| 19 | `safe_exit` | `{}` | `safe-exit` |
| 20 | `hover` | `{"handle": "front:0", "hold_s": 0.5}` | `hover --handle front:0 --hold 0.5` |
| 21 | `scroll` | `{"handle": "bag:0", "clicks": -2}` | `scroll --handle bag:0 --clicks -2` |
| 22 | `click` | `{"x": 0.5, "y": 0.85, "normalized": true}` 或像素坐标 | `click --x 960 --y 540` |
| 23 | `drag` | `{"x1":500,"y1":900,"x2":600,"y2":450}` | `drag --x1 500 --y1 900 --x2 600 --y2 450` |
| 24 | `key` | `{"key": "d"\|"f"\|"1".."5"\|"v"}` | `key --key d` |
| 25 | `wait` | `{"seconds": 3.0}`（上限 60s） | `wait --seconds 3.0` |
| 26 | `wait_until` | `{"until": "combat_end"\|"ready"\|"modal"\|"state_change", "timeout_s": 180, "confirm_frames": 2}` | `wait-until --until combat-end --timeout 180` |
| 27 | `reset_match` | `{}` | `reset-match` |
| 28 | `reset_abort` | `{"confirm": true}`（必须显式 `confirm: true`） | `reset-abort --confirm` |
| 29 | `batch` | `{"actions": [...], "delay_s": 0.22, "stop_on_error": true}` | `batch --b64 <base64> --observe-after` |

---

## 6. 全 19 类赛季知识查询（`cw_query` / `cw.ps1 query`）

> 优先用 **`playbook`**（1 次拿齐主 C 全部决策要素）；严禁无参全量 `cw_query(kind="kb")` 吐 17KB，先 `kb(name="index")` 再按章查。支持 `limit`（最大 500）与 `offset` 分页；关键查询均返回 `next_queries` 链式建议。

| kind | 用途 | 推荐用法 / CLI |
| :--- | :--- | :--- |
| **`playbook`** | **【首选】主 C 一站式合订本**（站位 + 搭档前后排限制 + Top2 攻略 + BIS 展开配方 + 光环 + 本局首领/词缀对策 + 红线；空 `name` 返主 C 目录） | `cw_query(kind="playbook", name="阿格莱雅")` / `& $CW query playbook 阿格莱雅` |
| `lessons` | 跨局公共复盘经验（默认 `max_chars=1500`，硬上限 `2400`） | `& $CW query lessons --max-chars 1500` |
| `kb` | S2 核心机制分章查询（先 `name="index"` 看 14 章目录再拉单章） | `& $CW query kb index` |
| `summary` | 赛季资产总览与支持 kind 列表 | `& $CW query summary` |
| `role` | 单角色费用/羁绊/站位/专属机制/推荐装备（空 `name` 支持按 `bond` 分页列全表） | `& $CW query role 刻律德菈` |
| `bond` | 羁绊档位、分类与成员名单 | `& $CW query bond 连击` |
| `item` | 装备分类、权重、合成原料与推荐角色（空 `name` 分页列全表） | `& $CW query item 火力风暴潮` |
| `recipe` | 成装配方或散件可合成列表 | `& $CW query recipe 折叠小刀` |
| `guides` | 官方高权非刷成就攻略（部分攻略是陷阱，优先以 `playbook`/`dossier` 为准） | `& $CW query guides --bond 连击 --limit 5` |
| `dossier` | 精选高难主 C 实战档案（配队/BIS/风险/陷阱） | `& $CW query dossier 那刻夏` |
| `blackbox_stats` | 跨局真实黑箱胜率统计（自带 `confidence`: `high`/`medium`/`low_sample`） | `& $CW query blackbox-stats` |
| `boss` | 位面首领与克制对策（**本局已有观测首领时默认只返当前首领**；传 `name="all"` 查全表） | `& $CW query boss` |
| `affix` | 敌方词缀（自带 `risk_level`: `high`/`medium`/`low` 并按高危排序） | `& $CW query affix 首领强化` |
| `strategy` / `environment` / `halo` / `partner` | 投资策略 / 投资环境 / 主角光环 / 奇遇伙伴 SSOT（支持 `limit`/`offset` 分页） | `& $CW query halo 毒药专家` |
| `special_rules` | 用户特殊规则备注 + 茶歇/奇美拉/梦境交织/特殊多选权重表 | `& $CW query special-rules` |
| `prior` | 蒸馏自博弈与弹窗协同先验（`self_play_prior` + `modal_synergy_prior`） | `& $CW query prior --limit 20 --offset 0` |

---

## 7. 悬浮窗思维播报与 Coach 监考模式

### 7.1 游戏右上角 Tauri 悬浮窗（主动简短播报）
- 关键决策点（定阵容、刷牌/留息、合装备、三选一、出战前）用 **1~3 句口语化中文**说明思路与下一步计划：
  - 随动作附带（零额外轮次）：`cw_act(action="buy", params={"index": 0}, thought="2-3 经济 42 金，补连击核心", next_plan="合火力风暴潮，留 30 金吃息", observe_after=true)`；
  - 独立发言：`cw_overlay(command="say", thinking="...", next_plan="...", output="...")`。不要把原始 JSON 贴进悬浮窗。

### 7.2 Coach 文本优先监考模式（不接管鼠标，指导内置引擎）
1. 增量轮询：`cw_coach(command="poll", since_offset=..., since_seq=...)` —— 先读 `milestones[].summary` 与 `strategic_logs`，仅当 `needs_image_review === true` 才读里程碑 JPEG（战斗/波动帧强制为 `false`）。
2. 热注入指导：`cw_coach(command="guide", primary_carry="...", main_bond="...", support_bonds=[...], preferred_roles=[...], forbidden_roles=[...], priority_items=[...], avoid_items=[...], tempo_mode="auto|fast_8|reroll_low|stabilize", bosses_observed=[...], affixes_observed=[...], reasoning="...")`；撤销用 `clear_guidance`。
3. 结算归档：`cw_coach(command="record_match", record={...})` 更新黑箱统计 + `record_lesson` 记 1 条 ≤120 字跨局经验（裁剪用 `prune_lessons(keep=10)`）。

---

## 8. 8 个 `cw_*` 工具总览

| 工具 | 职责 |
| :--- | :--- |
| `cw_status` | 查桌面端统一后端 18765 状态：窗口/前台/管理员/熔断(`fused`)/悬浮窗（`lite=true` 极简） |
| `cw_daemon` | `start`（复用 18765）、`status`、`restart`、`release`（释放 Agent 接管锁）、`stop`（托管后端拒绝强杀） |
| `cw_observe` | 按需单帧结构化快照（`compact`/`lite`/`fields`/`with_hints`）；战斗/波动期自动标 `do_not_read_image`；稳定未知态附 `unknown_fallback` |
| `cw_act` | 30 个语义动作 + `batch`（含 `roll_and_buy`/`advance`，支持 `observe_after` 与悬浮窗 `thought`/`next_plan`） |
| `cw_config` | 运行期配置：`dry_run`（只收紧）、`require_foreground`、`click_mode`、`capture_mode`、`target_matches`（持久化防断连丢失） |
| `cw_query` | **19 类**只读 SSOT 查询（首选 `playbook` 一站式合订本，支持 `next_queries`、分页与 `lessons` 字数控管） |
| `cw_overlay` | 右上角 Tauri HUD `open` / `say` / `clear` / `close` / `status` |
| `cw_coach` | `poll` / `capture_milestone` / `guide` / `clear_guidance` / `record_match` / `stats` / `lessons` / `record_lesson` / `prune_lessons` |
