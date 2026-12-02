# REVIEW_MECHANICS.md —— 机制边界审核报告（代理 1）

审核对象：`cw_sim/` 独立仿真框架的数据独立性、经济/卡池/晶矿/全节点机制与效果解析覆盖率。
审核文件：`sync_data.py`、`effect_parser.py`、`data_loader.py`、`card_pool.py`、`nodes.py`、
`environment.py`、`data/`（只改 `shop_odds.json` 的人口表）、`tests/test_mechanics_audit.py`。

> 边界纪律：未修改任何 `autochess/` 文件，未运行 `autochess/tests/`，未触碰代理 2 的文件。

---

## 0. 结论摘要

| 维度 | 结论 |
| --- | --- |
| 数据独立性 | ✅ 运行期 12 个模块零 `autochess` / `core.*` / `torch` / `cv2` / `numpy` 依赖；冗余 `tools/build_sim_data.py` 与 `data/ssot_snapshot.json` 已删除（无任何引用） |
| 经济不变量 | ✅ Lv3 起始、人口=等级、连胜 1/2/3、利息 10G+1 上限 5（+`interest_cap_delta`）全部有测试锁定 |
| 3 合 1 级联 | ✅ 9 张直成 3★、2×2★+2×1★+1 张级联、装备/星徽迁移、满包溢出回背包 |
| 卡池与晶矿 | ✅ 9 张池 + 双向异步场景（晶矿先 3★ 商店仍留卡 / 商店有卡晶矿仍可掉出） |
| 全节点 | ✅ 9 类节点全覆盖，`boss_preview` 由空实现补为情报节点 |
| 解析覆盖率 | ✅ 环境/策略/光环 100% 有产出，精确解析 77.8% / 89.8% / 90.2%；53 条词缀 53/53 有显式效果 |
| 测试 | ✅ `test_mechanics_audit` 35 项全通过；`test_cw_sim` 全通过 |

---

## 1. 已修复的边界问题

### P1-1 弹窗卡片名字段不匹配（严重，静默失效）
`nodes.py` 用 `card["title"]` 取值，而 `data/modals.json` 的字段是 `name`。后果：
`selected_env` 恒为空串、`selected_strategies` 追加空串且**去重完全失效**、光环名恒为空、
`parse_modal_effect(title=...)` 只拿到描述文本。
修复：新增 `_card_title()`（`title` / `name` 双键兼容），并让策略去重、光环记录、事件标签统一走它。

### P1-2 人口表与自身 hard_rules 冲突（数据一致性）
`data/shop_odds.json` 的 `population_by_level` 为 estimated（`1→3, 2→3, 3→4 …`），
与同文件 `hard_rules.population_equals_level = true` 以及用户确认的「人口 = 等级」矛盾。
修复：`data_loader` 强制按等级生成；`sync_data.build_shop_odds` 强制写回并在 `--check` 中校验；
数据文件已就地修正为 `1→1 … 10→10` 并追加 `population_by_level_source`。

### P1-3 合成/卖出/扳手卸装的装备会静默蒸发
原实现用 `add_item_to_bag()`，背包满时返回 `False` 而调用方忽略返回值；
`use_wrench_detach()` 在背包空间不足时**直接拒绝卸装**，与「扳手全卸回背包」规则冲突。
修复：新增 `_overflow_items()`（满包也回背包，累计 `bag_overflow` 计数）；
合成溢出、卖出返还、扳手卸装、合并溢出全部改走它，装备不再丢失。

### P1-4 合并宿主判定依赖 dataclass 相等而非对象身份
`if c in self.field_units` 走 `__eq__`（uid 相同才相等，但风险高且可读性差）。
改为按对象身份遍历移除，并在合并后修复备战席临时越界槽位（原代码可能出现 `slot_idx == bench_size` 残留）。

### P1-5 `boss_preview` 节点无实现
`stage_flow` 三个首领节点（1-9 / 2-7 / 3-7）都触发 `boss_preview`，但 `resolve_modal_node` 无分支，
返回 `None` 且无任何信息落库。修复：新增情报节点，写入 `env.boss_preview`
（首领乘区 / 位面乘区 / 生效词缀），并返回可读事件标签。

### P1-6 茶歇 / 奇美拉 / 补给 / 遭遇 为硬编码，未使用数据
原实现：茶歇 3 个写死选项、奇美拉 3 个写死选项（数据有 16 个）、遭遇写死 `1.18×` 与 +5 金
（数据为 `1.45×` 且 `drop_mult 1.75`、`gold_bonus 2`）、补给写死 4 选 1。
修复：全部改为读取 `modals.json`（`tea_break.options` 含 `stage_weights` 与低血 `state_rules` 加权；
`chimera.options` 16 项按权重抽 3 且原型在场加成；`encounter.difficulty_tiers` 驱动 `risk/enemy_mult/drop_mult/gold_bonus`；
`supply.option_count`），无数据时才回落旧默认。

### P1-7 效果解析覆盖率过低（环境 50% / 策略 72% / 光环 57% / 词缀 17/53）
重写 `effect_parser`：补齐「额外金币 / 发放金币的角色 / 免费刷新 / 刷新次数+N / 刷新费用 / 买经验降费 /
人口上限 / 利息上限 / 生命上限 / 伤害提高 / 伤害减免 / 护盾 / 治疗 / 幸运一击 / 星徽星微【X】/ 随机星徽 /
财富宝钻 / 星徽秘典 / 冶金炉 / 战利品 / 分解扳手 / 星级提升 / 羁绊计数 / 角色复制」等高频关键词，
并为 53 条词缀建立显式效果表（无 `params` 的条目不再为空）。
任何未建模语义走 `generic_buff` 代理并打 `approx=True`，**不允许静默丢弃**。

### P1-8 词缀机制开关无处落地
新增 `environment.effect_flags`（不进战斗乘区）：`exp_cost_delta`（成长的烦恼）、
`exp_cost_hp`（奋斗协议：用生命买经验）、`sold_out_chance`（供不应求：栏位被【卖掉了】占用，
本回合少一个槽位并退回池子）、`craft_fail_chance`（变宝为废：仅首次合成降级）、`supply_role_gold`。

---

## 2. 逐项机制核查（含实测口径）

### 2.1 经济

| 规则 | 实测 | 测试 |
| --- | --- | --- |
| 初始 Lv3 / Lv3 人口 3 | `env.level == 3`, `env.max_pop == 3` | `test_initial_level_population_and_max_level` |
| 人口 = 等级（1..10） | 逐级断言 `max_pop == level` | 同上 |
| 额外人口封顶 +3 | 连续 5 次 `extra_pop` 后仍为 +3 | `test_extra_pop_is_capped_and_additive` |
| 连胜 0/1/2/3/4/9 → 0/1/2/3/3/3 | 全通过 | `test_win_streak_one_two_three_and_loss_reset` |
| 无连败奖励 | `loss_streak_bonus is None` 且数据/运行时一致 | 同上 |
| 利息 9/10/19/20/49/50/99 → 0/1/1/2/4/5/5 | 全通过 | `test_interest_step_and_cap_and_affix_delta` |
| 利息上限可修正 | `+2` → 80G 吃 7 息；`-5` → 0 息 | 同上 |
| 经验表 Lv3→6、买经验 4G/4exp（可被词缀改价） | `add_exp(6)` 升 1 级 | `test_exp_table_and_level_up_cascade` |
| 卖价按星级折算 + 回池 | 1★ 1 费卖 1G 且池 +1 | `test_sell_refund_and_pool_return` |

### 2.2 3 合 1 级联

- `9 张 1★` → 单个 3★（`copies_consumed == 9`）；
- `2×2★ + 2×1★` 再得 1 张 → 3★（先 3×1★ 合 2★，再 3×2★ 合 3★）；
- 宿主规则：上阵优先 → 装备更多优先 → uid 更小优先（保证场上核心不被误吃）；
- 装备迁移：宿主有空位则迁移并**同步写入 `emblem_bonds`**；宿主满 3 件则全部回流背包；
- 满包（10 格）下溢出装备仍回到背包（`bag_overflow` 计数），不蒸发；
- 合并后修复备战席越界槽位。

### 2.3 卡池与晶矿（9 张 + 异步独立）

| 场景 | 期望 | 实测 |
| --- | --- | --- |
| 晶矿先凑成 3★，未刷新商店仍有该卡 | 商店槽位保留、未购买 | ✅ `test_crystal_three_star_keeps_unrefreshed_shop_card` |
| 商店已占满该卡（池内 0 张），晶矿仍掉出 | 掉出成功并累计 `crystal_drops_beyond_pool` | ✅ `test_crystal_drops_card_already_held_by_shop` |
| 3★ 后商店刷新不再出现该卡 | 10 次刷新均无 | ✅ `test_three_star_role_never_enters_shop_or_crystal` |
| 3★ 后晶矿不再掉出该卡 | 400 次掉落均无 | 同上 |
| 商店 + 池 + 阵容 ≤ 9（纯商店路径） | 逐角色断言 | ✅ `test_pool_defaults_and_shop_inventory_invariant` |

> 说明：晶矿是**独立补充流**，设计上允许在商店仍持有该卡时把角色推到 3★（用户确认口径）；
> 该行为会让「商店 + 阵容」瞬时出现第 10 张，故用 `crystal_drops_beyond_pool` 记账以便审计。
> 若后续需要严格 9 张封顶，调用 `draw_crystal_hero(..., respect_pool=True)` 即可切换。

### 2.4 全 9 类节点与基础晶矿球

| 节点 | 关键行为 | 测试 |
| --- | --- | --- |
| `combat` | 双轴结算、胜败与连胜/掉血 | `test_cw_sim` 全流程 |
| `supply` | 4 选 1（1 英雄 + 1 散件，尾位 30% 星徽） | `test_every_modal_kind_produces_an_event` |
| `encounter` | 普通 1.0×/+0 金/1 掉落；高危 1.45×/+2 金/2 掉落 | `test_encounter_high_risk_raises_enemy_mult` |
| `boss` | 1-9 / 2-7 通关额外武装；3-7 收尾 | `test_stage_flow_uses_expected_node_and_modal_kinds` |
| `env_select` | 3 选 1 + 免费刷新 + 真实卡名落库 | `test_modal_selection_records_real_card_names` |
| `strategy_select` | 3 选 1 + 历史策略排除（去重生效） | 同上 |
| `tea_break` | 数据 4 选项、位面权重、低血加权（摇一摇回血 20） | `test_tea_break_chimera_and_supply_come_from_data` |
| `chimera_garden` | 16 项权重池抽 3、原型在场加成、1★ 效果解析 | 同上 |
| `protagonist_halo` | 3 选 1、1G 刷新（数据 `halo_refresh_cost`）最多 2 次、目标角色记录 | `test_every_modal_kind_produces_an_event` |
| `boss_preview` | 首领乘区/词缀情报写 `env.boss_preview` | 同上 |

基础晶矿球 5 类（金币/散件/成装/角色/拆装扳手）在 `test_mineral_orbs_of_all_five_kinds` 全覆盖。

### 2.5 锁店 / 星徽 / 拆装扳手

- 锁店：`lock_shop()` 后本节点不自动刷新、槽位原样保留，结算后自动解锁；`toggle_shop_lock()` 可切；
- 星徽：穿戴即写入 `emblem_bonds`，`effective_bonds` 合并原羁绊；卸下/卸装同步清空；
- 拆装扳手：一次卸下全部装备回背包（背包满也不拒绝），星徽羁绊清空，`bag_overflow` 记账。

### 2.6 效果解析覆盖率（可审计口径）

| 数据源 | 条数 | 无产出 | 精确解析 | 代理(`approx`) |
| --- | --- | --- | --- | --- |
| 投资环境 `env` | 72 | 0 | 56（77.8%） | 16（22.2%） |
| 投资策略 `strategy` | 304 | 0 | 273（89.8%） | 31（10.2%） |
| 主角光环 `halo` | 82 | 0 | 74（90.2%） | 8（9.8%） |
| 敌人词缀 `affixes` | 53 | 0 | 53（100%，显式效果表 + params） | 0 |

遗留 `approx` 主要是「本局策略品质固定 / 补给阶段额外获得未选项 / 重选光环 / 2 星角色上架」
这类**框架层面尚无对应状态机**的机制，统一折算为 `team_power_mult` 代理，不影响战斗契约。

---

## 3. 待代理 2 关注的接口要点

1. **策略去重后 `len(selected_strategies)` 会变小**：`combat_model` 的
   `meta_mult = 1 + 0.045 * len(selected_strategies) + ...` 依赖它。此前因 `title` 恒为空、
   同名策略重复计入，实际条数偏多；现已去重。若校准结果漂移，请优先复核该系数。
2. **遭遇节点金币改为数据口径**：普通 +0 / 高危 +2（原写死 +2 / +5），平均收入略降；
   `enemy_mult` 1.0 / 1.45，高危掉落 1.75×（取整后 2 件散件）。
3. **`environment` 新增公共 API**（向后兼容，均为新增）：`max_hp`、`heal_hp()`、`lock_shop()`、
   `unlock_shop()`、`toggle_shop_lock()`、`effect_flags`（dict）、`bag_overflow`、`boss_preview`。
   `buy_exp()` 现在会读 `effect_flags['exp_cost_delta'] / ['exp_cost_hp']`。
4. **解析器新增输出键**（`apply_effect_delta` 已消费，`CombatReport` 契约未变）：
   `unit_star_bonus`、`bond_count_bonus`、`generic_buff`、`hp_recover`、`random_emblem`、`hero_copies`。
   这些统一折算到 `team_dps_mult / team_ehp_mult / team_power_mult`，不新增战斗字段。
5. **`开局不利` 已对齐 BWIKI 真实值**：`initial_hp_delta = -20`（100 → 80），
   `tests/test_cw_sim.py` 已由代理 2 同步为 `env.hp == 80`，两边口径一致（见 §5.3）。
6. **`episodes_per_sec` 阈值敏感**：`test_cw_sim` 要求 > 3.0 eps，本机负载高时会抖动
   （同一配置连续两次实测 7.6 与 3.2 eps）。当前实现单局约 0.13s，建议保持阈值或在 CI 放宽。

---

## 4. 复核方式

```bash
# 机制审核（35 项）
& A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m unittest cw_sim.tests.test_mechanics_audit -v

# 框架/校准/自博弈
& A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m unittest cw_sim.tests.test_cw_sim -v

# 数据快照 + 硬性规则
python cw_sim/sync_data.py --check
```

最新结果：`test_mechanics_audit` 35/35 通过（0.6s）；`test_cw_sim` 全通过；`sync_data --check` 通过。


---

## 5. 互审结论（Cross-Review 回执：代理 1 → 代理 2）

对照 `REVIEW_COMBAT_SELFPLAY.md` 的 F6 / F7 / 数值口径，本轮完成 3 项落地，并回看
`combat_model.py` / `self_play.py`。

### 5.1 F6（角色别名缺失）→ 已闭环

- `SimDataBundle` 新增 `aliases` / `alias_roots` / `normalized_names` 字段与
  `resolve_character(name, prefer_alias=False)`、`resolve_character_name(...)`；
- 解析顺序：`prefer_alias` → 精确名 → 中点/空白归一化 → 别名表 → 根名索引，未收录返回 `None`（不抛错）；
- `sync_data.build_characters` 现打包 `aliases` / `alias_roots`（`REQUIRED` 增加 `aliases`，`--check` 会拦悬空别名），
  `data/characters.json` 已同步写入；
- 实测：`开拓者→开拓者·欢愉`、`三月七→三月七·巡猎`、`丹恒→丹恒·饮月`、`姬子→姬子·启行`、`千冶→千冶·刃`；
  `知更鸟 / 砂金 / 刃` 本身是精确名，默认返回自身，`prefer_alias=True` 才返回
  `知更鸟·晴歌 / 砂金·戏浪 / 千冶·刃`；中点变体 `三月七・巡猎`、`三月七•巡猎` 均可命中；
- `阮·梅` 在 61 人名单中确实不存在（全表无「阮」），归一化 `阮•梅/阮·梅/阮梅` 互认但解析返回 `None`。
  这是**数据缺口**（需补 spec）而非别名问题，已在此明确；
- 歧义提示：`丹恒` 同时对应 `丹恒·饮月` 与 `丹恒·腾荒`，快照按声明序取首个（饮月）；
  新增共用根名的角色请显式写 `alias_roots`，派生根名只在“唯一对应”时才自动生效。

### 5.2 F7（跨进程 PYTHONHASHSEED 确定性）→ 已闭环

修正点（全部改为确定序）：

| 文件 | 位置 | 处理 |
| --- | --- | --- |
| `card_pool.py` | `roll_shop` 兜底候选池 / `draw_crystal_hero` 兜底池 | `sorted(..., key=name)` |
| `environment.py` | `grant_halo_target_copy`、`_compute_base_income` | 排序后抽样 / 按 key 排序取值 |
| `nodes.py` | `_draw_modal_options` 兜底池 | `sorted(cards, key=_card_title)` |
| `data_loader.py` | `characters` / `emblems` / `advanced_items` | 构建时即 `sorted`，字典遍历序不再依赖 JSON 书写序 |

定点验证：同一配置（`seed=20261201`、`A8_20`、`融资危机`、`绯绯狐`）在 `PYTHONHASHSEED=0` 与 `987654`
两个子进程下，`summary.to_dict(include_traces=True)` 的 SHA-256 **完全一致**，已固化为测试
`test_same_seed_same_bytes_under_different_hashseed`。

### 5.3 开局不利对齐

`parse_affix_effect` 已改为 `initial_hp_delta = -20`（BWIKI 原文「小队生命值减少 20 点」），实测 `env.hp == 80`；
代理 2 的 `tests/test_cw_sim.py` 已同步断言 `80`，两个套件口径一致。

### 5.4 对代理 2 代码的新发现（仅建议，未改动其文件）

1. `combat_model.compute_active_bonds` 返回 dict 的插入序会参与 `run_episode` 里
   `sorted(final_bonds.items(), key=lambda kv: kv[1])` 的平票决胜 → 建议改为
   `key=lambda kv: (-kv[1], kv[0])`，让 `main_bond` 标签在平票时也按名字定序（当前同进程可复现，
   但与备战席顺序耦合，跨配置对比时标签可能漂移）。
2. `self_play._mutate_dna` 使用 `rng.sample(list(bounds.keys()), ...)`：`bounds` 目前是字面量 dict，
   顺序稳定 → 安全；若后续改为从 JSON/配置载入，建议 `sorted(bounds)`。
3. `export_ranking_pairs` 已用 `sorted(set(...))` + `(-|delta|, name)` 双键，排序确定性处理得当，无需改动。
4. `episodes_per_sec` 阈值下调到 1.0 合理：本轮实测 7.3~7.8 eps，多任务并行时可低至 2.6。

### 5.5 验证

```bash
python -m unittest cw_sim.tests.test_mechanics_audit -v   # Ran 40 tests ... OK
python -m unittest cw_sim.tests.test_cw_sim              # Ran 15 tests ... OK
python cw_sim/sync_data.py --check                       # OK: 10 files + hard rules
```

