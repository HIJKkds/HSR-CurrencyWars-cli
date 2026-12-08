# Watchdog 巡检事件记录（Currency Wars）

> 观察方：DSH `cw_*` 原生工具（on_demand 守护进程，被动 `cw_observe(lite)` 为主）
> 纪律：不抢占 `autochess` 主程序控制权；仅在确认卡死/失焦时做最小干预；不改模型、不重启客户端、不做 git 操作。

---

## 事件 #1 — 游戏窗口失焦导致主程序自暂停（已恢复）

- **发现时间**：2026-12-03 14:12:11（巡检起点）
- **卡死起点**：2026-12-03 14:09:18（日志最后一条有效推进条目）
- **静默时长**：约 173 秒（> 90s 判定阈值）
- **当时 stage / state.id**：stage=1-7，`state.id=unknown`（失焦后主程序冻结在最后一次 unknown 帧）；`hud.in_action=false`
- **窗口状态**：`window.found=true`，`window.foreground=false`；前台被 `Antigravity`（pid 27516，标题 “Grill-Me Skill Usage”）占据
- **关键日志片段（已清洗）**：
  ```
  14:08:56 [INFO] CurrencyWarRunner: [unknown] : 未匹配到高置信度对局状态
  14:09:08 [INFO] CurrencyWarRunner: [unknown] : 未匹配到高置信度对局状态
  14:09:18 [INFO] CurrencyWarRunner: 当前最上方窗口不是《崩坏：星穹铁道》，已暂停操作等待切回游戏窗口。
  ```
- **初步根因**：Agent 宿主窗口（Antigravity）抢到系统前台，`autochess` 的 foreground 守卫主动挂起操作等待切回游戏窗口。属设计内的安全挂起，非代码缺陷；但无人值守时会无限期阻塞，故按卡死处理。
- **处置措施**：
  1. 启动 `cw_daemon`（on_demand，real 模式、非提权、关闭 overlay）；
  2. `cw_act(action="focus")` 将游戏窗口拉回前台（`detail.foreground=true`）。
- **恢复确认**：14:12:41 focus 后主程序立即恢复；14:12:45 起日志持续推进（equip_item → shop_buy → buy_exp → 卖杂牌凑利息 → combat_started），14:13:12 `combat_started` 正常进入战斗。**已恢复，无需人工介入。**
- **遗留建议**：无人值守场景建议为 `autochess` 增加“周期性主动 setforeground 重试”（每 60s 一次，而非无限等待），可彻底消除此类静默阻塞。

---

## 事件 #2 — 战斗结束后卡在未识别过场/结算页（已恢复）

- **卡死起点**：2026-12-03 14:14:13（首条与战斗无关的 `unknown`）
- **恢复时间**：2026-12-03 14:17:35（点击后下一帧即匹配到 `shop_decision`）
- **静默时长**：约 202 秒（> 90s 判定阈值；`COMBAT_UNKNOWN_GRACE_S=240s` 期间主程序按“自动战斗中”静默处理，日志仅重复“未匹配到高置信度对局状态”）
- **当时 stage / state.id**：stage=1-7（引擎侧 `phase=unknown`，round=9，gold=30，hp=49，board 5/5）；`state.id=unknown`，`hud.stage/gold/hp` 全为 null，`in_action=false`，`is_modal=false`
- **清洗后的关键日志**：
  ```
  14:13:12 [INFO] [combat] combat_started: 整备就绪，点击出战
  14:14:13 [INFO] [unknown] : 未匹配到高置信度对局状态
  14:14:13 [INFO] Guards: 自动战斗进行中：画面暂无交互 UI 属正常，已暂停 UNKNOWN 超时截图落盘
  14:15:13 [INFO] Guards: 自动战斗进行中：…已暂停 UNKNOWN 超时截图落盘
  14:16:51 [INFO] [unknown] : 界面元素正在动态加载/切换中 (前后帧差距 L1=2)，暂缓执行以防抢跑
  ```
- **画面取证**：`cw_observe` 连续 4 次 `state.id=unknown`、`candidates=[]`、无任何按钮/棋盘/卡牌检出、`ocr_summary` 为空；`diagnostics` 显示 `frame_changed=true` 但 autochess 自身连续帧 `L1 diff=2~5`（近乎静止的过场/结算画面）。桥接截图落盘路径：`C:\Users\33867~1.LIN\AppData\Local\Temp\currency_wars_cli_captures\live_annotated.jpg`（本次无法人工读图，仅作取证留档）。
- **初步根因**：战斗结束后的过场/结算页未被状态机识别为任何已知状态（`settlement` 未命中），主程序在 `unknown` 下“不执行盲点”策略使其无限等待；同时 `combat_unknown_grace_s=240s` 使该期间连告警截图都被抑制，缺乏自愈信号。
- **处置措施**：确认 HUD 全无 + 静止 >90s 后，执行 1 次 `cw_act(action="click", x=0.5, y=0.85)`（归一化坐标，物理点击）。
- **恢复确认**：点击后画面亮度由 79 → 131 并整屏变化（过场被关闭）；5s 内 `state.id` 变为 `shop_decision`、`stage=1-8`；日志恢复推进（`unit_replacement` → `mineral_picked`×2 → `shop_buy`×3，14:17:43–14:17:48）。**已恢复，主程序继续自走。**
- **遗留建议**：
  1. `combat_unknown_grace_s` 与 `UNKNOWN_TIMEOUT_S` 建议增加“过场页兜底点击”（如 unknown 连续 >30s 且无 `btn_auto_battle` 检出时，允许 1 次安全区域点击），避免无限等待；
  2. 状态机补一个 `post_battle_transition` 兜底类，或在 `unknown` 持续 >60s 时强制 `capture` 落盘以便回溯。

---

## 事件 #3 — `deploy_drag` 无限拖拽死循环（画面已硬冻结，未恢复，需人工处理）

- **卡死起点**：2026-12-03 14:20:53（`[combat] deploy_drag: 优先上满人口(2/5)，部署【三月七】至后排` 开始以 ~0.8s 间隔刷屏）
- **巡检时间窗**：14:22:15 – 14:25:30（DSH 侧 `cw_*` 介入，约 3 分钟）
- **当时 stage / state.id**：`state.id=combat`（score 0.95），stage=1-9，gold=49，`current_pop=2 / max_pop=5`，`in_action=false`，`is_modal=false`，`shop_open=true`
- **清洗后的关键日志**：
  ```
  14:22:16 [combat] deploy_drag: 优先上满人口(2/5)，部署【三月七】至后排
  14:22:19 [combat] deploy_drag: 优先上满人口(2/5)，部署【瓦尔特】至后排
  14:22:34 ProgressWatchdog: 动作熔断：状态[combat] 动作[deploy_drag] 在 15s 内连续 3 次画面无实质变化，短时抑制 15s 并顺延下一顺位
  14:22:35 [combat] deploy_drag: 优先上满人口(2/5)，部署【三月七】至后排   ← 熔断后 0.8s 立即复位
  ...（14:22:15–14:25:02 完全同构循环，熔断周期 15s 从未真正生效）
  ```
- **画面取证（cw_observe）**：
  - `board.front=[]` 空；`board.back` 仅 2 单位：`back:0 白露(1★, 绝对热量)`、`back:5 刻律德菈(2★, 欢愉星徽)` → **2/5 人口为真，OCR 未误识别**；后排 4 个空位可用（`back:1~4`）。
  - `bench` 7 个已占用：白露 / **瓦尔特(bench:1)** / 火花2★(bench:2) / 火花(bench:3) / 刻律德菈 / 爻光 / **三月七(bench:6)**，且**全部 `clickable_box=false`**（单位在，但拖动起点不可点击）。
  - `board` 上**没有**同名的三月七/瓦尔特，因此**不是同名卡冲突**，也**不是后排满位**、**不是满人口**。
  - `shop=[]` 为空但 `hud.shop_open=true`；按钮区 OCR 变成 `btn:battle="选择主角"`、`btn:confirm="确认选择"`、`btn:buy_exp="购买经验 5 LV. 10/20 4"`（等级读数与 1-9 阶段明显不符）→ 说明**整屏 UI 停留在一个冻结的合成画面上**，后续 OCR 均为旧帧内容。
  - `diagnostics`：`frame_changed=false`、`diff_mean=0.28`、`brightness=63.6`、`dhash=1325adac4ccfe2b2`（多次采样完全一致）→ **像素级确认画面硬冻结**，而非“动作没点中某块 UI”。
  - 截图留档：`C:\Users\33867~1.LIN\AppData\Local\Temp\currency_wars_cli_captures\live_annotated.jpg`（本会话模型无图像输入能力，仅留档）。
- **进程侧证据（关键）**：`Get-Process StarRail` → `Responding=True`、`MainWindowTitle=崩坏：星穹铁道`、WS≈4842MB，**2 秒内 CPU 增量 5.02s（≈250% 单核算力占用）**。即**游戏进程活着且在高负载空转，但不再重绘任何一帧** → 判定为**客户端渲染/逻辑线程硬卡死（GPU/DWM 停留在最后一帧）**，不是失焦、不是弹窗、不是遮挡。
- **处置尝试（全部无效，每次均 `ok=true` 且无 `window_not_foreground` 报错，说明注入未被拒绝，是游戏侧不消费输入）**：
  1. `cw_act(action="toggle_shop")` 点金币开关（2164,1264）→ `shop_open` 仍 true；
  2. `cw_act(action="confirm")` 点 `btn:confirm`（1990,728）→ 无变化；
  3. `cw_act(action="battle")` 点 `btn:battle`（2380,1038）→ 无变化（未进入战斗）；
  4. `cw_act(action="key", key="esc")` → 无变化（无暂停菜单弹出）；
  5. `cw_act(action="focus")` 重新聚焦 hwnd=133178 → `foreground=true`，但 `frame_changed` 依旧 false。
  - 期间 `api_server.log` 持续刷 `deploy_drag`（14:25:02 仍在刷），主程序未自愈。
  - 环境注记：`cw_status.admin=false`（DSH 侧守护进程非提权）；但本会话早前事件 #1/#2 用同一注入路径成功操作过游戏，故排除 UIPI 静默丢输入，指向游戏侧硬卡死。
- **初步根因**：14:20:53 前后 `deploy_drag` 高频拖拽（每 0.8s 一次、目标在【三月七】/【瓦尔特】间跳）疑似拖垮了游戏 UI 线程，客户端进入“高 CPU 空转 + 画面不再合成”的硬冻结；此后所有输入（含 Esc/焦点）均被吞。**人口 2/5、后排有空位、无同名卡，所以引擎的部署意图本身没错，错在游戏已无法响应。**
- **真实根因（14:26 修正，推翻上面的“硬卡死”初判）**：截图并非渲染冻结，而是游戏**停在一个未被状态机识别的「词缀/祝福弹窗」**上——14:25:36 画面解冻后首帧即读到 `modal.title="苍龙灌世 汪汪丹会帮你冲洗掉一个敌人词缀。"`、`shop[0].ocr="软弱无力 … 选择禁用"`，即引擎把「词缀三选一/禁用」弹窗误判为 `combat` 备战界面，于是不停地 `deploy_drag`（备战席被弹窗盖住 → `clickable_box` 全 false → 画面永不变化 → 死循环）。旧帧 OCR 里的「选择主角/确认选择/购买经验 LV.10/20」都是**弹窗下方 prep UI 的残留读数**，所以人口/等级读数自相矛盾（真值仍是 stage 1-9 / pop 2/5）。
- **二次成因：窗口失焦**。14:25:36 主程序报 `⏸ 当前最上方窗口不是《崩坏：星穹铁道》`；实测前台被 `Grill-Me Skill Usage - a:...`（Antigravity，PID 27516）与 Windows「搜索」浮层反复抢占，`cw_act(action="focus")` 返回 `聚焦游戏窗口失败`，`SetForegroundWindow` 直接返回 False（前台锁）。
- **处置措施（本轮实际生效路径）**：
  1. `cw_act(action="click", x=0.5, y=0.85, normalized=true)`（沿用事件 #2 的安全区兜底点击）→ **画面解冻**，读到上述词缀弹窗，`board` 重识别成功；
  2. 主程序随即自愈：14:25:35 `modal_choice_picked: 选取最左侧【unknown】(相似度:19.5%)并点击【确认选择】` → 弹窗关闭；
  3. 用 PowerShell 枚举可见窗口 → `ShowWindow(hwnd, SW_MINIMIZE)` 最小化抢焦的 `Grill-Me Skill Usage` 窗口 → 注入 `Esc` 关掉「搜索」浮层 → 发 `Alt` 解锁前台锁 → `SetForegroundWindow(133178)` 返回 **True**；
  4. 14:26:17 主程序日志 `▶️ 已切回《崩坏：星穹铁道》前台窗口，恢复自动操作`。
- **恢复确认**：14:26:21 `[shop_decision] shop_buy: 购买角色【瓦尔特】（命中本局唯一主 C 集中养成, 评分=191.3）`；`cw_observe` → `state.id=shop_decision`、`modal_title=null`、`buttons.battle=null`、`shop_open=true` 且商店 5 个真实商品（瓦尔特1/长夜月1/三月七1/长夜月1/娜塔莎2）。**deploy_drag 死循环已消失，主程序正常自走。**
- **遗留风险**：`Grill-Me Skill Usage`（Antigravity 侧的一个顶层窗口）仍在抢焦点，仅被最小化；若它被再次激活，会立刻复现「失焦自暂停」。建议在跑局期间关闭/最小化该窗口，或给自动程序加“抢回前台”重试（现 `focus` 单次失败即放弃）。
- **解卡后的推进回放（确认主程序真的自走了）**：
  ```
  14:26:21 [shop_decision] shop_buy: 瓦尔特（主C集中养成 191.3）
  14:27:0x [combat] bench_cleanup_sell / mineral_picked（拾取真实掉落晶矿）
  14:27:11 pop 已 5/5（瓦尔特2★/花火/银狼LV.999 前排，白露/刻律德菈2★ 后排）
  14:27:44 [protagonist_select] → 14:27:53 protagonist_selected【弑君王储 / 银狼LV.999】
  14:28:12 combat_started: 整备就绪，点击出战 → 14:28:44 [settlement] settlement_confirmed
  ```
  → 1-9 阶段已打完并进入下一关主角选择/结算，**deploy_drag 死循环彻底消失**。
- **复发点（同源）**：14:28:15 / 14:28:23 再次 `⏸ 最上方窗口不是《星穹铁道》`，实测前台又被 `Grill-Me Skill Usage` 抢走；用 `ShowWindow(SW_MINIMIZE)` + `Alt` 解锁 + `SetForegroundWindow` 再次抢回（14:28:37 恢复）。**该窗口会被反复激活（疑似伴随 DSH 侧每一步工具调用刷新），是本次与事件 #1 的共同失焦源。**
- **收尾状态**：14:29:30 处于 `unknown`（结算/下一关过渡，`frame_changed=true`、`diff=58`，守卫按“自动战斗中”静默），属事件 #2 同类过渡，未再做干预以免误点。
- **代码层改进建议（本次根因暴露的缺陷，优先级高）**：
  1. **ProgressWatchdog 熔断未真正生效**：熔断后 0.8s 就恢复同一动作，应改为“同状态同动作连续熔断 N 次 → 升级为硬熔断（该动作冷却 60s / 直接切 `battle` 或 `safe_exit`）”，并在日志中显式记录熔断计数；
  2. **`deploy_drag` 应校验前置条件**：拖动前必须确认 `bench[i].clickable_box==true`；为 false 时不应发拖拽，而应 `toggle_shop`/等待/放弃并转 `battle`；
  3. **加入“画面冻结”看门狗**：连续 >20s `diff_mean < 0.5` 且 `hud.in_action==false` 时，判为渲染冻结，执行一次 `focus` + 归一化安全点击（0.5,0.85），再不行则告警人工，而不是无限拖拽；
  4. `hud.shop_open` 与 `shop=[]` 矛盾时应优先信任 `shop=[]`，避免对空商店反复 toggle。

---

## 事件 #4 — 误报：`persistent_unknown_screen(40s)`（2026-12-08 13:12:53）

- **判定**：`false_alarm`（未接管、未点击）。原因：引擎刚启动并检测到 `lobby_start`（`13:12:19`），随即因游戏窗口未置顶进入 `waiting_foreground` 安全暂停，此时 `engine/state` 中 `stage=""`、`current_state=null`（`engine/state 字段为空导致误判`），引擎当前仍为 `running`（`target_matches=10, matches_started=1, quota_reached=false`）。

## 2026-12-08 15:35:48 — Match 2/10 (Stage 2-1, `boss_preview` -> `敌方信息`)
- **Stuck Reason**: `repeated_stall_or_fuse_loop(hits=30, no_progress=24s, phase=unknown)` — `[unknown] : 未匹配到高置信度对局状态`
- **Observed Screen/OCR**: Game was on the `敌方信息` (Enemy Info) detail modal for `始作画者，无量塔绘世` (`绘师家族产业`), likely triggered by an accidental click on `boss_preview`.
- **Action Performed**: Sent `key("esc")` (`vk=27`), verified return to `boss_preview` (`score=0.98`), called `/api/v1/agent/release`.
- **Engine Recovery**: Started engine with `{"dry_run": false, "resume_session": true, "target_matches": 9}` (`state=running`).

## 2026-12-08 15:37:53 — Match 2/10 (Repeat `敌方信息` modal)
- **Stuck Reason**: `repeated_stall_or_fuse_loop(hits=15, no_progress=24s, phase=unknown)` — re-entered `敌方信息` (`始作画者，无量塔绘世`) immediately after engine resume.
- **Observed Screen/OCR**: Same `敌方信息` detail modal (`score=0.0`, 33 OCR elements).
- **Action Performed**: Sent `key("esc")` (`vk=27`) to return to `boss_preview` (`score=0.98`), called `/api/v1/agent/release`.
- **Engine Recovery**: Started engine with `{"dry_run": false, "resume_session": true, "target_matches": 9}` (`state=running`), verified progression to `phase=special_multi_select`.

## 2026-12-08 15:39:38 — Match 2/10 (`boss_preview` misclassified as `special_multi_select` -> `敌方信息`)
- **Stuck Reason**: `repeated_stall_or_fuse_loop(hits=16, no_progress=24s, phase=unknown)` — `boss_preview` scored `0.98` vs `special_multi_select` `0.985`, causing engine fallback to click `x=306` (Boss card) and re-open `敌方信息`.
- **Observed Screen/OCR**: `敌方信息` detail modal -> after `Esc`, `boss_preview` (`下一步` button at `(1402, 1020)`).
- **Action Performed**: Sent `key("esc")` (`vk=27`), then `click(1402, 1020)` on `下一步` (`btn:battle`), called `/api/v1/agent/release`.
- **Engine Recovery**: Started engine with `{"dry_run": false, "resume_session": true, "target_matches": 9}` (`state=running`), verified progression to `round=3` (`自动战斗进行中...`).
