# 货币战争 Agent 接入 · 读取成本反馈报告

> 反馈人：DSH Agent（lead）  
> 场景：2026-12-01 深夜实机对局（2-1 → 2-2）  
> 结论对象：`cw_*` 原生工具的**读取侧**（observe / status / query）

---

## 0. 一句话结论

**本场真正烧掉的不是「读了什么」，而是「没变化的时候还在全量读」。**

字段层面的浪费（`compact` 没开）只占 ~29%，`hints` 仅占 ~5%；
而**等待型轮询**（战斗/过场/结算期反复 observe）占了本场读取量的 **90% 以上**，
这些读取里 68% 的字符是 `board + bench + shop`——在战斗期间它们一个字节都不会变。

---

## 1. 实测数据

测试样本：`YOLO/my_dataset/images/0486.png`（2562×1479，真实对局帧，`state=shop_decision`，4 前排 / 9 备战席 / 5 商店位 / 5 个可用按钮）。
用 `cw_observe(image_path=..., direct=true)` 跑同一帧的五种参数组合：

| 变体 | 参数 | 字符数 | 相对基准 | 备注 |
|---|---|---:|---:|---|
| A | `full + hints` | **5,453** | 100% | 我本场**默认就是这一档** |
| B | `full`, 关 hints | 5,188 | −4.9% | hints 只占 265 字符 |
| C | `compact + hints` | 3,916 | −28.2% | `box/center` 被剥掉 |
| D | `compact`, 关 hints | **3,651** | −33.0% | 目前最省的可用档 |
| E | D + `run_ocr=false` | 3,649 | −33.1% | ⚠️ 见 §2.6：`hud.gold` 变 0 |

### 1.1 负载构成（变体 D，3,651 字符）

| 字段 | 字符 | 占比 | 是否每帧都需要 |
|---|---:|---:|---|
| `board` | 1,063 | 29.1% | ❌ 备战期需要，战斗期不变 |
| `bench` | 926 | 25.4% | ❌ 同上 |
| `shop` | 487 | 13.3% | ❌ 同上 |
| `buttons` | 303 | 8.3% | ⭕ 只在要点击时需要 |
| `bag` | 219 | 6.0% | ❌ 极少变化 |
| `hud` | 158 | 4.3% | ✅ 每帧都需要（gold/hp/in_action） |
| `state` | 86 | 2.4% | ✅ 每帧都需要 |
| 其余（source/ocr/latency/schema…） | 409 | 11.2% | ❌ 轮询时纯噪声 |

**`board + bench + shop` = 2,476 字符 = 68%**，全部是「备战期决策才需要、轮询期完全冗余」的重量级字段。

### 1.2 换算成 token 与真实浪费

- 一次 `full + hints` observe ≈ **1,500～1,800 tokens**；
- 一个只含 `state.id + hud + ok + frame_id` 的 lite 包 ≈ **256 字符 ≈ 80～100 tokens**（**削减 95%**）；
- 本场我在战斗/结算等待里大约轮询了 **60+ 次**，每次 5.4k 字符 ⇒ 仅「确认还在打没打完」这一件事，就烧掉约 **32 万字符 ≈ 8～9 万 tokens**。

---

## 2. 浪费模式清单（按影响排序，附本场实例）

### 2.1 【最严重】等待型轮询用了决策型负载

**实例**：
```python
for i in range(20):                    # 连开三轮，共 60+ 次
    await cw_act(action="wait", params={"seconds": 3.0})
    o = await cw_observe(with_hints=True)   # ← 全量 + 全 hints
    print(o.state.id, o.hud.in_action)
```

**问题**：我只想知道 `state.id != "unknown"` 和 `in_action` 是否翻转，却每 3 秒拉一次完整盘面。
战斗期 `board/bench/shop` 恒定不变，属于 100% 冗余。

**建议**：见 §4 S1 / S2。

### 2.2 【29%】`compact` 参数存在但 Agent 不会主动开

`runtime.py:906-937` 确认 `compact` 只做一件事：剥掉每项的 `box`/`center`。

```python
def _strip_coords(item): return {k: v for k, v in item.items() if k not in ("box", "center")}
```

这是**零风险纯收益**，但默认 `False`（`daemon.py:187`），CLI 也要手动加 `--compact`（`cli.py:512` 附近的 `/observe` 路径）。
本场 Agent 全程 0 次使用。

**建议**：`compact` 默认 **true**；保留 `compact=false` 作为「我要点坐标」的显式逃生口。

### 2.3 【5%】`with_hints` 不是主要矛盾，但也不该无脑开

实测 hints 只占 265 字符（5%），**比我预估的小**。
但它的语义价值极端倾斜：只有 `shop_decision`/`combat` 备战期的第一次观察有决策价值（bond 计数、missing_role_types、interest 档位、ml_shop 参考分）；
战斗期、结算期、弹窗期开 hints 就是纯噪声 + 额外算力。

**建议**：不必改默认值，但应在工具描述里明确「仅备战期开启」。

### 2.4 动作回执 + 再次 observe = 同一帧读两遍

`cw_act(observe_after=true)` 已经带回快照，我仍有多次紧接着再调 `cw_observe()` 拿同一帧。

**建议**：文档层面强调「动作回执即快照」；或让 `cw_act` 在 N 秒内被重复 observe 时直接回 `{unchanged: true, frame_id: 上一帧}`。

### 2.5 7 次 `cw_query(kind="item")` 基本零收益

基础装备的返回恒为：
```json
{"name":"红钻","kind":"equipment","weight":1,"is_basic":true,"components":null,"recommended_characters":[],"role_constraints":null}
```
7 次（红钻 / 拆装扳手 / 冶金炉 / 以太钻头 / 量产型装甲 / 折叠小刀 / 生命之花）里没有任何一次帮我做出决策。
真正有用的信息（**这件基础件能合成什么**）恰恰缺失：`cw_query(kind="recipe", name="红钻")` 返回 `builds_into: []`。

**建议**：基础件查询时直接返回 `builds_into` 列表（或让 `item` 内联合成树），否则这个 kind 对基础件没有存在意义。

### 2.6 `run_ocr=false` 会静默打断 HUD 数值

实测：关 OCR 后字符数几乎不变（3,651→3,649），但 **`hud.gold` 从 37 变成 0**，`ocr_summary` 变空；`state.id` 仍正确。

**问题**：这是一个**静默降级**——数值被清零而不是标记为 unknown，上层 Agent 很容易把 `gold=0` 当成真实金币。

**建议**：`run_ocr=false` 时把依赖 OCR 的 hud 字段置为 `null`（而非 0），并在返回里带 `"ocr": false` 标记。

### 2.7 `cw_status()` 返回体过重且高频调用无意义

包含 `ort_providers` / `vision_device` / `arcface_loaded` / `capture_running` / `ledger_round` 等诊断字段。本场我调了 5 次，其中 3 次只想知道「窗口还在不在、在不在前台」。

**建议**：`cw_status(lite=true)` 只回 `{window:{found,foreground}, admin, dry_run, daemon:{running}}`。

### 2.8 图像路线整条是负收益（对我这种无 vision 的 Agent）

本场 `save_annotated` + `read_image` + `modlens_read_image` 三次尝试全部失败（本机无 vision provider）。随后我自己用 Python 打 ASCII 亮度网格，本质是**给自己灌 token**——真正有用的只有两个数：帧差 55、亮度 115。

**建议**：
- `cw_observe` 增加 `diagnostics=true`，直接回 `{frame_changed: bool, diff_mean: float, brightness: float, phash: str}`，把「判断屏幕是否在动」内置化，Agent 不用再抓图；
- 或者干脆让 `state.id == "unknown"` 时自动附带上述诊断字段（本场我被 unknown 卡了整整两段、各 1～2 分钟）。

---

## 3. 不该被「优化」掉的读取（防止过度纠偏）

| 读取 | 为什么必须保留 |
|---|---|
| `cw_query(kind="bond")` | 本场拿到奇兽花园断点 `3/5/7/10`，才判断出「4 个奇兽卡在断点前 = 白给」 |
| `cw_query(kind="role")` | 确认那刻夏 `FRONT_ONLY`、万敌 `DUAL_ROLE`，站位没踩雷 |
| `cw_query(kind="guides")` | 定位到 `【7奇兽花园4连击】` 主线与配装优先级 |
| `state` + `hud` 每帧 | 唯一需要高频的字段，成本仅 ~244 字符 |
| 备战期一次 `compact + hints` 全量 | 布局类决策（买/刷/升/换位/穿装）确实需要完整板面 |

**判断标准**：读完之后我做的决定**是否依赖这个字段**。依赖 ⇒ 读；只是「确认状态没变」⇒ 走 lite。

---

## 4. 建议的改动（按 ROI 排序）

### S1 ⭐⭐⭐ `cw_observe(lite=true)` / 帧未变去重 —— 预计削减 90%+

轮询期只回：
```json
{"ok":true,"frame_id":n,"unchanged":true,"state":{"id":"combat"},"hud":{"gold":37,"hp":1,"in_action":true,"is_modal":false,"shop_open":false}}
```
≈ **256 字符 / 80～100 tokens**，对比现在 5,453 / ~1,650 tokens。

实现位置建议：
- `protocol.py:38` `ObservationSnapshot.to_dict()` 增加 `fields` 投影；
- `runtime.py:557` `_build_snapshot()` 之后再投影，避免影响感知管线；
- `daemon.py:181-188` `/observe` 增加 `lite` / `fields` 入参；
- `runtime.py:570-577` 已维护 `_frame_seq` 与 `_last_snapshot`，**做去重所需的状态已经现成**：帧差/pHash 未变就直接返回上一次的 `state/hud` + `unchanged:true`。

### S2 ⭐⭐⭐ `fields=[...]` 投影参数

让 Agent 自己声明要什么：
`cw_observe(compact=true, fields=["state.id","hud.gold","hud.in_action","hud.is_modal"])`。
比 `lite` 更通用，也能覆盖「我要战斗期 HUD 但不要盘面」。

### S3 ⭐⭐ `cw_act` 的回执也支持 `observe_compact` / `observe_fields`

`daemon.py:206-208` 已经有 `observe_with_hints` / `observe_compact` 白名单，只需补 `observe_fields`，并把 `observe_compact` **默认改为 true**。

### S4 ⭐⭐ `compact` 默认 true

纯收益 29%，无兼容风险（坐标只在 `click/drag` 的兜底路径用）。

### S5 ⭐ `cw_status(lite=true)`

见 2.7。

### S6 ⭐ `diagnostics=true`（替代 Agent 自己抓图做像素分析）

见 2.8。这能直接消灭本场那两次「读图失败 + 手搓 ASCII」的弯路。

### S7 ⭐ 显式 `capture_mode` 语义补充

新版本默认 `on_demand` 已经是正确方向（本场旧版闲时仍在 60fps 轮询），建议在工具描述里直接写清「observe 之间不会自动采帧，轮询需自己调 wait」。

---

## 5. 验收指标（改完怎么验证）

| 指标 | 现状 | 目标 |
|---|---|---|
| 单次决策型 observe（compact+hints） | 3,916 字符 | ≤ 3,900（保持） |
| 单次轮询型 observe（lite） | 5,453 字符 | **≤ 300 字符** |
| 一局内轮询读取总量（按 60 次估） | ~32 万字符 | **≤ 1.8 万字符** |
| 帧未变时的响应 | 完整重发 | `unchanged:true` + 精简包 |

---

## 6. 附：本场操作时间线（供定位问题）

| 时间 | 事件 | 读取行为 |
|---|---|---|
| 23:52 | 冷启动、聚焦、首次 observe | 正常 |
| 23:57～00:06 | 战斗 → 结算 → 策略弹窗 → 开箱 → 再战斗 | **大量全量轮询**；同时【前台守护】静默丢弃点击/按键（日志：`已跳过区域点击`、`已拦截按键 vk=0x56`），导致我反复「观察但无进展」 |
| 00:06:35 | 游戏窗口关闭 | 后续 observe 全部失败 |

> 附带发现（非读取成本，但同样影响接入体验）：**前台守护拦截是静默的**——`cw_act` 仍返回 `ok:true`，但动作实际被丢弃，Agent 只能靠「状态没变」反推。建议被拦截时返回 `ok:false, reason:"window_not_foreground"`，让上层能立即重新 focus 而不是盲目轮询。
