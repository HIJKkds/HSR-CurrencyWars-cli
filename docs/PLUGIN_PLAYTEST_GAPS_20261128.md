# 货币战争插件（dsh-currency-wars）实机试玩完善度反馈

> **[路径迁移声明]** 本文为历史快照，原 `working/` 目录现已正式更名为 `autochess/`，下文涉及 `working/` 的路径请等价理解为 `autochess/`。

> **反馈来源**：DSH Agent 首次「零人工干预」实机接管一局
> **时间**：2026-11-28 23:48 ~ 23:59（Asia/Shanghai）
> **操作方式**：全程仅使用 `cw_*` 原生工具 + `working/cw.cmd` CLI，未改任何源码
> **对局**：标准博弈 A8《财富造物主20》，敌人难度 **89**，词缀 **4**（侵蚀·随从强化 / 沉重脚步 / 应激反应 / 兵临城下）
> **结论一句话**：**观测与拖拽链路已经能打，但「商店闭环缺失」+「失败静默」让我无法独立完成一局。**

---

## 目录

1. [一、试玩环境与实测时间线](#一试玩环境与实测时间线)
2. [二、总体可用度评分](#二总体可用度评分)
3. [三、P0：阻断独立完成对局](#三p0阻断独立完成对局)
4. [四、P1：影响决策质量](#四p1影响决策质量)
5. [五、P2：体验与可维护性](#五p2体验与可维护性)
6. [六、已经做对、返工时别改坏的部分](#六已经做对返工时别改坏的部分)
7. [七、返工 Checklist](#七返工-checklist)
8. [八、附录：本次实测原始返回摘录](#八附录本次实测原始返回摘录)

---

## 一、试玩环境与实测时间线

### 1.1 环境基线（`cw_status`）

| 项 | 值 |
| :--- | :--- |
| 游戏窗口 | `found: true`, `hwnd: 2295138`, 标题 `崩坏：星穹铁道` |
| 进程权限 | `cw_daemon(start, elevated=true)` 后 `admin: true`, `pid: 22520` |
| 视觉 | `vision_loaded: true`, `vision_device: cuda:0`, ArcFace + DeepMetric 均已加载 |
| 捕获 | 2562 × 1479（WGC 窗口内存捕获） |
| 悬浮窗 | `cw_overlay(open)` → `running: true`, `pid: 36116` |
| 启动耗时 | daemon 冷启动约 **60s**（模型加载 + gallery 索引），首帧 `cw_observe` **2077ms** |

### 1.2 关键时间线

| # | 调用 | 实际返回 / 现象 | 判定 |
| -: | :--- | :--- | :--- |
| 1 | `cw_status` | `window.foreground: false` | ⚠️ 后续动作会被前台守护静默吞掉 |
| 2 | `cw_daemon start elevated=true` | `admin: true`, `elevated_via_uac: true` | ✅ |
| 3 | `cw_observe` | `state.settlement 0.95`，`buttons.battle` 与 `buttons.confirm` 指向**同一元素** | ⚠️ 主菜单被判成 settlement |
| 4 | `cw_act battle` | `ok: false`, `message: "点击出战"`，画面无变化 | ❌ 无失败原因 |
| 5 | 手动 `SetForegroundWindow(2295138)` | `fg=2295138` | ⚠️ 插件不提供聚焦动作 |
| 6 | `cw_act battle` | `ok: true` → 进入「标准博弈」选择页 | ✅ |
| 7 | `cw_act battle` | → 进入难度确认页（难度 89 / 词缀 4） | ✅ |
| 8 | `cw_act battle` | → 开场动画 → `boss_preview 0.98`（首领预览 + 不死狼奇遇） | ✅ 状态识别正确 |
| 9 | `cw_act battle` | → 位面 1/2/3 地图页，按钮文案为「点击空白处继续」 | ⚠️ 同一个按钮既算 `btn:battle` 又算 `btn:confirm` |
| 10 | `cw_act click (640,500)` | 无反应 | — |
| 11 | `cw_act confirm` | 生效 → `env_select 0.95`（投资环境三选一） | ✅ 「点击空白处继续」靠 `confirm` 才点得动 |
| 12 | `cw_act pick_card index=0 confirm=true` | 选中「二手市场」+ 确认 | ✅ |
| 13 | `cw_observe` | `state.combat`，`stage: 1-1`，`gold: 3`，`hp: 80`，`pop: 0/3`，**`shop: []`** | ⚠️ 商店未展开，无 `shop_open` 标志 |
| 14 | 点空白关掉奇遇浮层 | 底部 9 格出现 4 张 1★ 卡（识别为 `bench:0..3`） | ⚠️ 真实为**开局赠送的备战席角色**，非商店 |
| 15 | **手工截图裁剪识别** | 卡面 `name: ''`、`相似度 36%`，插件没给出可用信息 | ❌ 冷启动无 ready 标志，Agent 被迫绕过插件 |
| 16 | `cw_act toggle_shop` | `ok: false`（此时窗口又丢了前台） | ❌ 无原因 |
| 17 | `cw_act deploy bench:0 → front:0` | `ok: true`，黑天鹅 上场，`pop: 1/3` | ✅ **拖拽部署完全可用** |
| 18 | `cw_act batch [swap, deploy, deploy]` | `ok: false`, `message: "批量执行 1/3 步（存在失败步）"`, **`results: undefined`** | ❌ 无法定位失败步 |
| 19 | 用户叫停 | 停在 1-1 备战，金币 3 / 人口 1/3 | — |

---

## 二、总体可用度评分

| 模块 | 评分 | 实测依据 |
| :--- | :---: | :--- |
| SSOT 知识查询 `cw_query` | ★★★★★ | 角色费用/羁绊/站位/推荐装备/合成配方全准，`guides` 能直接给 meta 排行 |
| 角色识别与命名 | ★★★★☆ | 稳定后 黑天鹅/知更鸟/海瑟音/真珠 全部认对 |
| 语义句柄映射 | ★★★☆☆ | `front/back/bench/card` 都对；但 `btn:battle` 吞掉了「点击空白处继续」 |
| 拖拽部署 / 换位 | ★★★★☆ | `deploy` 成功率 100%（实测 1/1）；`swap` 跨排未能验证 |
| **商店与经济闭环** | **★☆☆☆☆** | **全程 `shop: []`、`refresh: null`，`buy/refresh` 无句柄可用** |
| 前台与输入可靠性 | ★★☆☆☆ | 需 Agent 自己写 PowerShell 聚焦；否则所有动作静默失效 |
| 失败可诊断性 | ★☆☆☆☆ | 3 次 `ok:false` 全部无 `reason`，真因只在 daemon 文本日志里 |
| 观测延迟 | ★★★★☆ | 稳定后视觉 60~350ms、OCR 最高 ~400ms；首帧 2.1s 尚可接受 |
| 悬浮窗 | ★★★★☆ | 开窗/发言正常；但无回读确认 |

---

## 三、P0：阻断独立完成对局

### P0-1　商店闭环不可达（最致命）

**现象**

- 整局 `shop: []`，`buttons.refresh: null`，`buttons.special_shop: null`。
- `hud` 里没有「商店是否展开」这个状态位，Agent 无法判断“没有商店”还是“商店没打开”。
- 唯一的开商店入口 `cw_act(toggle_shop)` 点击 `btn:gold` 被前台守护吞掉后，**再没有任何可买牌句柄**。
- 结果：`buy / refresh / buy_exp` 三个最核心的经济动作全部不可用。

**证据（1-1 备战阶段实际返回）**

```json
{ "hud": { "stage": "1-1", "gold": 3, "hp": 80, "current_pop": 0, "max_pop": 3 },
  "shop": [],
  "buttons": { "refresh": null, "refresh_all": [], "buy_exp": {...}, "special_shop": null } }
```

**期望**

- `hud.shop_open: bool`（或 `state` 子状态 `shop_closed / shop_open`）。
- 商店展开后必须稳定产出 `shop:i.{name, cost, bonds, star}`，与 `bench:*` 严格分开。
- `toggle_shop` 返回后能回读 `shop_open` 的翻转结果，而不是只回 `ok:true/false`。

**建议**

1. 商店区域改为「按 `state` 分支」定位：备战阶段的底部商店行单独走一条 slot 流水线，不要复用 `备战席卡槽` 的几何。
2. `buy` 动作在 `shop == []` 时必须返回 `reason: "shop_closed"`，而不是静默无句柄。
3. 若商店确实由金币按钮开关，把该按钮做成**幂等**动作：调用后 `observe` 一次校验并返回 `shop_open` 新值。

---

### P0-2　失败静默：`ok:false` 没有 `reason`

**现象**：本次实测共 3 次 `ok:false`，全部只回了一句描述性文案，没有任何失败原因字段。

| # | 调用 | 返回 | 真实原因（Agent 事后翻日志才知道） |
| -: | :--- | :--- | :--- |
| 1 | `cw_act battle` | `{ok:false, message:"点击出战", detail:{target:{...}}}` | 窗口不在前台，`ActionExecutor` 跳过点击 |
| 2 | `cw_act toggle_shop` | `{ok:false, message:"点击金币开关商店"}` | 同上，前台守护 |
| 3 | `cw_act batch` | `{ok:false, message:"批量执行 1/3 步（存在失败步）", results: undefined}` | 第 1 步 `swap` 未生效，但**看不到是哪步、为什么** |

**证据**：真因只出现在 `working/logs/cw_bridge_daemon.log`：

```text
2026-11-28 23:48:54 [INFO] ActionExecutor: 【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过区域点击。
```

**期望**

```json
{ "ok": false,
  "reason": "foreground_guard",
  "skipped": true,
  "hint": "游戏窗口不在前台；请先 cw_act(action='focus') 或手动切换窗口" }
```

`batch` 必须逐条回：

```json
{ "ok": false, "completed": 1, "total": 3,
  "results": [
    {"index":0,"action":"swap","ok":false,"reason":"drag_no_drop","message":"front:0 ↔ back:0 未产生位置变化"},
    {"index":1,"action":"deploy","ok":false,"reason":"aborted_after_failure"},
    {"index":2,"action":"deploy","ok":false,"reason":"aborted_after_failure"} ] }
```

**建议**：`reason` 用固定枚举（`foreground_guard` / `handle_missing` / `out_of_gold` / `pop_full` / `in_action_locked` / `drag_no_drop` / `timeout`），便于 Agent 分支处理。

---

### P0-3　没有「把游戏拉回前台」的能力

**现象**：`require_foreground: true` 时窗口一旦不在最前，**所有**语义动作静默失效（见 P0-2）。而插件不提供聚焦手段，Agent 只能：

```powershell
Add-Type -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);' -Name W -Namespace CW
[CW.W]::SetForegroundWindow([IntPtr]2295138)   # hwnd 还是从 cw_status 里硬编码抄来的
```

**期望**

- 新增 `cw_act(action="focus")`：内部 `ShowWindow(SW_RESTORE)` + `SetForegroundWindow` + `observe` 校验，返回 `foreground: true`。
- 或：所有语义动作在执行前**自动尝试一次聚焦再重试**，仍失败才返回 `reason: "foreground_guard"`。

**为什么重要**：玩家只要 alt-tab 一次，Agent 就会开始在“黑屏状态”下连续下发无效动作，而它完全不知道。

---

### P0-4　`btn:battle` 吞掉「点击空白处继续」，有误触发出战风险

**现象**：位面地图页（`state: settlement 0.95`）中，「点击空白处继续」同时被映射为 `btn:battle` 和 `btn:confirm`，`box` 与 `center` **完全一致**：

```json
"battle":  { "ocr": "点击空白处继续", "box": [1131,1276,1412,1353], "center": [1272,1314] },
"confirm": { "ocr": "点击空白处继续", "box": [1131,1276,1412,1353], "center": [1272,1314] }
```

同样的问题还出现在主菜单（`battle` 与 `confirm` 都指向「开始「货币战争」」，center `[2123,1328]`）与首领预览页（都指向「下一步」）。

**风险**：Agent 在备战阶段想“点一下继续”，把 `action="battle"` 发出去，可能直接触发战斗 / 判负，属于会输局的事故。

**期望**

- 句柄加 `kind`：`continue` / `battle` / `confirm` / `refresh`，不再共用一个 `btn:battle`。
- `battle` 动作增加前置校验：`hud.in_action == false` **且** `state.id` 属于可出战态（如 `prep`），否则返回 `reason: "wrong_phase"`。

---

## 四、P1：影响决策质量

### P1-1　状态分类器把入口页判成 `settlement`

| 实际界面 | 插件判定 | 正确期望 |
| :--- | :--- | :--- |
| 货币战争主菜单（晋升等级 80） | `settlement 0.95` | `main_menu` |
| 标准博弈 / 超频博弈 选择页 | `settlement 0.95` | `mode_select` |
| 难度确认页（难度 89、词缀 4） | `settlement 0.95` | `difficulty_confirm` |
| 投资环境三选一 | `env_select 0.95`（candidate `strategy_select 0.9`） | ✅ 正确 |
| 首领预览 + 奇遇对话 | `boss_preview 0.98` | ✅ 正确 |
| 位面地图（1/2/3） | `settlement 0.95` | `plane_map` |
| 结算 / 战斗内 | `combat` | ✅ 正确 |

`settlement` 这个词会让 Agent 误以为在「对局结算」，实际是入口页；建议补状态或至少给 `settlement` 加 `subphase`。

### P1-2　冷启动没有「未就绪」标志

- 进对局最初的 `cw_observe` 中，`bench` 全部 `name: ''`、`star: 0`、`occupied: false`，`sim` 有 0 / 0.13 / 0.17 这类乱值。
- 标注图上显示 `相似度:36%`，几张卡几乎认不出；几帧之后（OCR 批次起来后）才稳定识别为 黑天鹅 / 知更鸟 / 海瑟音 / 真珠。
- Agent 无法区分「真的空」和「模型还没热」，于是被迫截图裁剪、肉眼硬猜（就是这次“看着困惑”的直接原因）。

**建议**：`cw_observe` 返回 `ready: false` / `cold_start: true`；或提供 `cw_observe(wait_ready=1.5s)` 在内部重试到稳定。

### P1-3　`bench` / `shop` 项缺 `cost`

4 张卡的返回只有 `name` / `star` / `sim`，`cost` 全为 `null`，但卡面右上角明明有费用角标（黑天鹅 1 格、海瑟音 2 格）。买牌第一件事就是看费用，这个字段缺失会直接拖慢决策。

### P1-4　站位约束没有在动作层兜底

- `cw_query(role=黑天鹅)` → `position: BACK_ONLY`。
- `cw_act(deploy, {bench: 0, to: "front"})` → **成功**，黑天鹅被放到前排，没有任何 warning。

**建议**：`deploy` / `swap` 返回 `warnings: ["黑天鹅 为 BACK_ONLY，放前排可能不生效"]`，或直接拒绝并给 `reason: "position_violation"`。同类：`知更鸟 FRONT_ONLY`、`真珠 BACK_ONLY`、`海瑟音 DUAL_ROLE`。

### P1-5　跨排 `swap` 结果不可分辨

`cw_act(swap, {a: "front:0", b: "back:0"})` 之后位置**没有任何变化**，但无法确认是：
- 被前台守护吞掉（当时窗口确实又丢了前台），还是
- 跨排 swap 本身不支持。

建议：文档写明跨排是否支持；失败时返回 `reason: "drag_no_drop"`。另外更想要一个显式的「把某角色移到另一排」动作，而不是只能两两 swap。

### P1-6　`hints` 缺每回合都要用的决策要素

现有：`active_bond_counts`、`missing_role_types`、`ml_shop_bonus_reference`。
缺（每回合都要算的东西）：

1. **羁绊断点进度**：如 `持续伤害 2/3（差 1 个激活）`、`梦境交织 1/2`。现在要自己 `cw_query(bond)` 二次换算。
2. **金币利息档位**：当前 `3` 金 → 下回合能吃几金利息、离下一档差多少。
3. **连胜 / 连败**（主菜单有显示，对局内 HUD 未透出）。
4. **下一波对手 / 危险节点提示**（地图上已有图标，未结构化）。
5. **血量 / 容错**：`hp 80` 有，但没有“还能输几波”的换算。

---

## 五、P2：体验与可维护性

### P2-1　`cw_query(kind="item")` 对 tool 类物品是空壳

背包里有「拆装扳手」（`kind: "tool"`, `sim: 0.9762`），查询结果：

```json
{ "name": "拆装扳手", "kind": "tool", "weight": 1, "is_basic": false,
  "components": null, "recommended_characters": [], "role_constraints": null }
```

Agent 完全无法判断它给谁用、有什么效果，装备决策卡死。建议补 `effect` 文本 + 推荐角色 + 是否可合成。

### P2-2　daemon 内部 CLI 调用的参数位置 bug

`working/logs/cw_bridge_daemon.log` 中两次出现：

```text
usage: cw [-h] [--host HOST] [--port PORT] ...
cw: error: unrecognized arguments: --host 127.0.0.1 --port 18765
```

`--host/--port` 是 argparse 全局参数，必须放在子命令**之前**（`cw --host 127.0.0.1 --port 18765 daemon start`），内部某处拼成了子命令之后。虽然多进程下表面能用，但每次启动都在吞两条错误。

### P2-3　日志编码不可读

`working/logs/cw_bridge_daemon.log` 是 UTF-8，Windows 控制台默认按 GBK 读，`Get-Content` 出来整段乱码。建议提供 `cw daemon logs -n 50` 子命令自己按 UTF-8 输出，或在日志首行声明编码。

### P2-4　悬浮窗没有回读确认

`cw_overlay(open)` 只返回 `running: true`，`say` 也没有「最近一条消息是否已渲染」的反馈。Agent 只能默认玩家看得见。建议 `cw_overlay(status)` 返回 `last_message_at` / `rendered: true`。

### P2-5　缺「当前界面能做什么」的动作清单

现在完全靠 `state.id` + 猜按钮文案。若每个 state 直接给：

```json
"available_actions": [
  {"action":"pick_card","handle":"card:0","why":"投资环境三选一"},
  {"action":"confirm","handle":"btn:confirm","why":"确认选择"},
  {"action":"refresh","handle":"refresh:0","why":"重掷剩余次数 1"} ]
```

Agent 就不会对着 `btn:battle` 犹豫半分钟。

### P2-6　其它小项

- `hud.gold/stage` 在非对局界面为 `0 / null`，但没有 `in_match: false` 标志，容易误判“没钱”。
- `minerals`（晶矿）全程为空，`pickup_mineral` 未验证。
- `buttons.refresh_all` 在商店未展开时为空数组而非 `null`，与 `refresh: null` 语义不一致。
- `bag` 项没有 `item_id`，跨帧追踪同一件装备只能靠 `name`。

---

## 六、已经做对、返工时别改坏的部分

| 能力 | 实测表现 |
| :--- | :--- |
| `cw_query` SSOT | 黑天鹅 `cost:1 / 梦境交织+持续伤害 / BACK_ONLY` 一次查清，`guides` 直接给 meta 排行（6欢愉5幻月、7持续伤害…） |
| `deploy` 拖拽部署 | `bench:0(黑天鹅) → front:0` 一次成功，`pop` 1/3 与场上姓名都正确回读 |
| 角色识别 | 稳定后 黑天鹅 / 知更鸟 / 海瑟音 / 真珠 全部正确 |
| 奇遇 / 首领预览识别 | `boss_preview 0.98`，三阵营 + 奇遇文案都读出来了 |
| 投资环境识别 | `env_select 0.95`，三张卡的名字与描述 OCR 完整 |
| 标注截图 | `save_annotated` 的框选 + OCR 标注对定位卡槽非常有用（比 Agent 自己截图裁剪快得多） |
| 动作成功回读 | `deploy` 返回 `{from:[585,1251], to:[994,573]}`，坐标级可核对 |
| 延迟 | 稳定后视觉 60~350ms、OCR ≤400ms，满足实时决策 |

---

## 七、返工 Checklist

### P0（不修无法独立打完一局）

- [ ] **P0-1** `hud.shop_open` 状态位 + 商店展开后稳定产出 `shop:i.{name,cost,bonds}`；`buy/refresh` 在 `shop==[]` 时返回 `reason:"shop_closed"`
- [ ] **P0-2** 所有动作返回体加 `reason`（固定枚举）+ `hint`；`batch` 回逐条 `results[]`
- [ ] **P0-3** 新增 `cw_act(action="focus")`，或动作前自动聚焦重试一次
- [ ] **P0-4** 句柄拆 `kind`（`continue/battle/confirm`），`battle` 增加 `in_action`/`state` 前置校验

### P1（影响决策质量）

- [ ] **P1-1** 补 `main_menu / mode_select / difficulty_confirm / plane_map` 状态
- [ ] **P1-2** `cw_observe` 返回 `ready/cold_start`，或支持 `wait_ready` 参数
- [ ] **P1-3** `bench/shop` 项回填 `cost`
- [ ] **P1-4** `deploy/swap` 校验 `position` 约束并给 `warnings`
- [ ] **P1-5** 明确 / 修复跨排 `swap`，失败给 `reason:"drag_no_drop"`
- [ ] **P1-6** `hints` 增补：羁绊断点进度、利息档位、连胜连败、对手预告

### P2（体验与可维护性）

- [ ] **P2-1** tool 类物品补 `effect` / `recommended_characters`
- [ ] **P2-2** 修正内部 CLI 的 `--host/--port` 位置
- [ ] **P2-3** 提供 UTF-8 安全的日志读取入口
- [ ] **P2-4** `cw_overlay(status)` 回读最近一条消息状态
- [ ] **P2-5** 每个 state 返回 `available_actions[]`
- [ ] **P2-6** `in_match` 标志、`refresh_all` 语义统一、`bag.item_id`

---

## 八、附录：本次实测原始返回摘录

### A.1 主菜单（`state.settlement 0.95`，`battle`/`confirm` 同元素）

```json
"state": {"id": "settlement", "score": 0.95},
"hud": {"stage": null, "gold": 0, "hp": null, "current_pop": 0, "max_pop": 5},
"buttons": {
  "battle":  {"handle":"btn:battle",  "ocr":"开始「货币战争」", "box":[1729,1250,2517,1406], "center":[2123,1328]},
  "confirm": {"handle":"btn:confirm", "box":[1729,1250,2517,1406], "center":[2123,1328]} }
```

### A.2 首次 `cw_act battle`（静默失败）

```json
{"ok": false, "action": "battle", "message": "点击出战", "dry_run": false, "skipped": false,
 "detail": {"target": {"handle": "btn:battle", "ocr": "开始「货币战争」", "center": [2122, 1328]}}}
```

对照日志：

```text
2026-11-28 23:48:54 [INFO] ActionExecutor: 【前台守护】当前最上方窗口不是《崩坏：星穹铁道》，已跳过区域点击。
```

### A.3 1-1 备战阶段（`shop: []`）

```json
"state": {"id": "combat", "score": 0.95},
"hud": {"stage": "1-1", "gold": 3, "hp": 80, "current_pop": 0, "max_pop": 3, "in_action": false},
"shop": [],
"bag": [{"handle":"bag:0", "name":"拆装扳手", "kind":"tool", "sim":0.9762}],
"buttons": {"battle": {"ocr":"出战", "center":[2380,1038]},
             "buy_exp": {"ocr":"购买经验 3 Lv. 0/4 4"},
             "refresh": null, "refresh_all": [], "special_shop": null}
```

### A.4 稳定后的备战席（插件识别正确）

```json
"bench": [
 {"handle":"bench:0", "name":"黑天鹅", "star":1, "occupied":true, "center":[585,1251]},
 {"handle":"bench:1", "name":"知更鸟", "star":1, "occupied":true, "center":[752,1253]},
 {"handle":"bench:2", "name":"海瑟音", "star":1, "occupied":true, "center":[918,1254]},
 {"handle":"bench:3", "name":"真珠",   "star":1, "occupied":true, "center":[1085,1251]} ]
```

注：这 4 张卡是**开局赠送的备战席角色**（`deploy` 后真实上场、人口 +1），不是商店卡 —— 插件在这一层的判断是对的，是 Agent 当时误读了。

### A.5 `deploy` 成功回读

```json
{"ok": true, "message": "部署 bench:0(黑天鹅) -> front:0", "detail": {"from":[585,1251], "to":[994,573]}}
```

随后：`hud.current_pop: 1`，`board.front[0].name: "黑天鹅"`。

### A.6 `batch` 失败但不可诊断

```json
{"ok": false, "message": "批量执行 1/3 步（存在失败步）", "results": undefined}
```

请求参数：

```json
{"actions": [
  {"action":"swap",   "a":"front:0", "b":"back:0"},
  {"action":"deploy", "bench":2, "to":"front"},
  {"action":"deploy", "bench":1, "to":"front"} ], "delay_s": 0.35}
```

结果：`swap` 与两个 `deploy` 都没有生效，场上依旧只有黑天鹅（且仍在错位的前排）。

### A.7 本次对局停手时的最终状态

| 项 | 值 |
| :--- | :--- |
| 阶段 | 标准博弈 A8，`1-1` 备战阶段 |
| 金币 / 血量 / 人口 | `3` / `80` / `1/3` |
| 场上 | `front:0 黑天鹅`（站位错误，应后排） |
| 备战席 | 知更鸟、海瑟音、真珠 |
| 背包 | 拆装扳手 ×1 |
| 投资环境 | 二手市场（刷新 20 次 → 30 金币 + 员工投影仪） |
| 奇遇委托 | 不死狼：拥有 50 总金币（进度 3/50，奖励 10 金币） |
| 后台进程 | daemon `127.0.0.1:18765`（pid 22520）+ 悬浮窗（pid 36116）仍在运行 |

