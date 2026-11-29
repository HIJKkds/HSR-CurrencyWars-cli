# 崩坏：星穹铁道《货币战争 S2 入画奇航 V4.7》决策引擎极端局势压力测试报告

> **[路径迁移声明]** 本文为历史快照，原 `working/` 目录现已正式更名为 `autochess/`，下文涉及 `working/` 的路径请等价理解为 `autochess/`。

- **测试日期**：2026-11-28
- **目标版本**：货币战争 S2「入画奇航」V4.7（A8-20 / 超频博弈高难环境）
- **测试套件**：`working/tests/unit/test_stress_extreme_decision_scenarios.py`
- **执行命令**：
  ```powershell
  A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest tests/unit/test_stress_extreme_decision_scenarios.py -vv
  ```
- **执行结果**：**19 items collected — 14 passed, 5 xfailed (`[FOUND_BUG]` 严格暴露，0 unexpected failure)**
- **源码修改**：**0 处**（严格遵守只读业务源码、不掩盖缺陷原则）

---

## 1. 联网真实高难案例与机制痛点摘要

通过联网检索（BWIKI、米游社、NGA、B站、贴吧）提炼当前 S2「入画奇航」V4.7 高难实战中的高频翻车点与极端边界：

| 来源渠道 | 真实攻略 / 吐槽主题 | 提炼的核心机制与极端局势 |
| :--- | :--- | :--- |
| **NGA / 米游社** | 《货币战争 7 费的啊哈用采购专员彩的效果按几费算？》《采购专员对阿哈没用》《经济过热+采购专员=3星五费银狼》 | **采购专员·彩/金**锁定备战席最左位控制商店费用；备战席满 9 格时既要防止淘汰卖出最左锚点，也要防止空人口时误拖最左锚点上场破坏锁费；且 4→5→7 升费的 `星神★阿哈` 存在特殊交互边界。 |
| **米游社 / NGA** | 《货币战争 boss 死龙＋额外打击，进个状态给我秒了》《货币战争遇到死龙怎么打？》 | **冥魂渡者，死龙残躯，玻吕刻斯**无视护盾且无法分摊，纯护盾位（砂金/符玄）被严重克制，刚需强力治疗与烧血输出；与**亚婆离**（欢愉专怪）、**帕姆王**（笑点剥离减伤）共同构成 3 位高优先级专怪，其余 19 位位面首领需保持零干扰。 |
| **B站 / 贴吧** | 《S2 入画奇航国家电网阵容》《万敌暴力炸，全程前台单通 A850》《暴力炸金大黑塔》《砂里掏金，全员 3 星五费》 | 低练度账号（未拥有角色 `0.35x` 乘区）依赖试用卡/心愿单强追主 C；`3-7` 终局残血（HP≤15）必须果断清零保底全力 D 牌保命，而非死守 50G 利息；10 人口+财富宝钻（11 人口）、双生同体（1 人口）、高傲巨人（2 人口）等人口边界极易引发上阵/买经验误判。 |
| **BWIKI / 社区规则** | 《货币战争•入画奇航》&《星神★阿哈》&《主角光环一览》 | 8 类硬规则主角光环（闭关/高傲巨人/共生战衣/五冕之王/全阶共鸣/与死神赛跑/未来增援/风眼骑士）叠加时，涉及禁卖、禁上阵、锁装、不可脱改件、1 号位主 C、同源等价升星与通用位防换位死循环。 |

---

## 2. 极端实战场景压测矩阵（15 场景 / 19 用例）

| 编号 | 对应实战场景 | 用例名称 | 结果 | 核心验证点与结论 |
| :--- | :--- | :--- | :---: | :--- |
| **S01** | 采购专员·彩 + 备战席满 9 格淘汰保护 | `test_s01_procurement_specialist_leftmost_bench_eviction_protection` | **PASS** | 备战席满 9 格触发淘汰时，成功保护最左侧费用锚点不被卖出。 |
| **S01-BUG** | 采购专员·彩 + 留空人口时上阵防误拖 | `test_s01_bug_procurement_specialist_leftmost_dragged_to_field_on_vacant_pop` | **XFAIL `[FOUND_BUG]`** | **暴露 P1 缺陷**：空人口时 `_eval_t30` 未排除 `leftmost_bench_slot_obj`，把最左锚点拖上场破坏锁费。 |
| **S02** | 多规则叠加：`forbidden` / `preferred` / 不可脱改件 | `test_s02_multi_rule_forbidden_beats_preferred_and_undroppable_items` | **PASS** | `forbidden_roles` 正确压制 `preferred_roles`，`刀具收藏家` 不可脱改件正确聚合。 |
| **S02-BUG** | 多规则 `target_level_override` 跨 `impact_level` 覆盖 | `test_s02_bug_target_level_override_impact_rank_downgraded_in_bus` | **XFAIL `[FOUND_BUG]`** | **暴露 P1 缺陷**：`critical` 投资规则的 `target_level_override` 被降级为 `medium` 秩，被 `high` 钩子反超覆盖。 |
| **S03** | 账号未拥有 `0.35x` 乘区 vs 心愿单/主羁绊 | `test_s03_low_account_profile_035x_vs_wishlist_and_main_bond` | **PASS** | 非主羁绊散卡受 `0.35x` 压制，主羁绊+心愿单主 C 仍保持正向买牌权重并正常购买。 |
| **S04** | `3-7` 关底残血（HP=5）全额清零 vs 50G 吃利息 | `test_s04_final_stage_and_critical_hp_economy_release_vs_interest` | **PASS** | `3-7` / `HP<=15` 自动将保底降为 0G、停买经验、拉高刷店意愿，并解除囤金保底锁。 |
| **S05** | 0 金币 / 空商店 / 10 人口 + 财富宝钻（11 人口） | `test_s05_zero_gold_empty_shop_and_wealth_diamond_pop11` | **PASS** | 0 金币与空商店安全无异常；10/11 人口停止买经验，但 11 人口上限下允许第 11 名单位上阵。 |
| **S06** | 双生同体 1 人口 & 高傲巨人 2 人口边界 | `test_s06_twin_unit_1_pop_and_proud_giant_2_pop_guard` | **PASS** | 仅剩 1 人口时正确拦截占 2 人口的 `高傲巨人` 持有者上阵，`count_effective_population` 计费准确。 |
| **S07** | 三星防卡死（场上已 3★ + 备战席 3 张未合星散卡） | `test_s07_three_star_owned_and_bench_3_copies_anti_deadlock` | **PASS** | 场上已有 3★ 或备战席已有 3 张同卡未合星时，禁止继续购买同名卡防止爆仓卡死。 |
| **S08-BUG** | 同源等价组（丹恒·饮月 / 丹恒·腾荒）3★ 同步 | `test_s08_danheng_equivalence_group_three_star_sync` | **XFAIL `[FOUND_BUG]`** | **暴露 P1 缺陷**：`丹恒·饮月` 与 `丹恒·腾荒` 未纳入同一同源等价组，场上已 3★ 饮月时仍买腾荒。 |
| **S09** | `星神★阿哈` 升费 + `欢愉>=2` 130 基础分 + 不防卖 | `test_s09_aha_tier_upgrade_elation_130_boost_and_not_sell_protected` | **PASS** | 欢愉≥2 时基础分拉升至 ≥130，随全队总星级提升 `aha_tier`，且按普通角色不触发防卖锁。 |
| **S10** | 3 专怪 Boss 克制与其余 19 位非专怪零干扰并发 | `test_s10_three_specialty_bosses_and_19_inactive_zero_interference_concurrent` | **PASS** | 6 线程并发评估全部 22 位 Boss：19 位非专怪严格零增量，3 专怪调权严格落在封顶区间内。 |
| **S11** | 主角光环 8 条硬规则极端叠加 | `test_s11_protagonist_8_halos_stacked_extreme_state` | **PASS** | `五冕之王`/`全阶共鸣`/`与死神赛跑`/`未来增援`/`风眼骑士`/`闭关`/`高傲巨人`/`共生战衣` 叠加编译无冲突。 |
| **S12** | 通用位(`前后排`) + 三职责唯一护栏 + 20 步零震荡 | `test_s12_flexible_row_and_unique_roles_20_steps_zero_oscillation` | **PASS** | 连续 20 步竞价决策未发生任何反向换位死循环（换位次数 ≤ 4）。 |
| **S12-BUG** | 前排非主羁绊单位阻挡后排主羁绊专用前排对调 | `test_s12_bug_front_row_non_main_bond_blocks_front_row_main_bond_swap` | **XFAIL `[FOUND_BUG]`** | **暴露 P2 缺陷**：`combat_bid_rules.py:933` 条件短路导致主羁绊高分专用前排被卡死在后排。 |
| **S13** | 满 3 格非散件英雄禁止穿戴第 4 件成装 | `test_s13_full_3_non_basic_items_hero_blocked_from_fourth_item` | **PASS** | 已穿满 3 件非散件的英雄被严格拦截，不再分配第 4 件成装。 |
| **S13-BUG** | 星徽佩戴优先激活新羁绊 vs 冗余加分矛盾 | `test_s13_bug_emblem_bonus_rewards_redundant_holder_instead_of_new_bond` | **XFAIL `[FOUND_BUG]`** | **暴露 P1 缺陷**：`equipment_engine.py:873-875` 给已拥有该羁绊者额外 `+5000`，与 `:567` 排序目标相反。 |
| **S14** | 装备多帧共识 + 扳手守卫 + 视觉同步不丢规则锁 + 跨局清空 | `test_s14_two_frame_consensus_and_reforge_wrench_undroppable_guards` | **PASS** | 扳手守卫拒绝拆共生战衣/改件及空位<2拆装；`reconcile_visual_slots` 保留规则锁，`reset_for_new_match` 正确清空。 |
| **S15** | 端到端地狱局（`3-7` + `HP=6` + 死龙 + 采购专员 + 9 格 + 光环） | `test_s15_end_to_end_hell_board_3_7_low_hp_pollux_procurement_halos` | **PASS** | 全链路（规则总线→Boss克制→经济通道→商店→战场→装备）联合运行一致且无违例。 |

---

## 3. 发现的真实业务缺陷汇总（P0 / P1 / P2）

本次压测未发现导致进程崩溃的 **P0** 级缺陷，但暴露了 **4 个 P1 级逻辑缺陷** 与 **1 个 P2 级站位缺陷**，均已在单测中以 `@pytest.mark.xfail(strict=True, reason="[FOUND_BUG] ...")` 锁定复现：

### [P1] BUG-01：采购专员最左备战格锚点在有空人口时被 `_eval_t30` 误拖上场
- **根因位置**：`working/core/decision/rules/combat_bid_rules.py:642-682`（对比 `get_eviction_candidate` 于 `combat_bid_rules.py:152-169`）
- **根因分析**：`get_eviction_candidate` 在 `protect_leftmost_bench_slot` / `leftmost_bench_role_driver` 激活时会识别最左备战格 `leftmost_bench_slot_obj` 并禁止卖出；但上阵竞价阶段 `_eval_t30` 遍历 `deployable_bench + fallback_unknown_bench` 时未过滤 `leftmost_bench_slot_obj`，导致场上只要有 1 个空人口就会把锁费用的最左锚点直接拖上场，破坏《采购专员·彩/金》刷高费机制。
- **修复建议**：将 `leftmost_bench_slot_obj` 的识别提升至 `evaluate_combat_action_bidding` 公共前置逻辑，在 `_eval_t30`（上阵）与 `_eval_t40`（换人）中均跳过该锚点槽位（除非全队仅剩该卡且无其他可用棋子）。

### [P1] BUG-02：`MatchRuleBus.compile` 将投资规则产出的 `target_level_override` 降级为 `medium` 秩
- **根因位置**：`working/core/decision/match_rule_bus.py:1000-1001`
- **根因分析**：代码写死 `explicit_target_levels.append((_IMPACT_RANK.get("medium", 1), int(merged_ov.target_level_override)))`，丢弃了 `InvestmentImpactRule` 本身的 `impact_level`（如 `critical` 秩 3）。当同时存在 `impact_level="high"`（秩 2）的主角光环或运行时钩子时，`high` 规则会反超覆盖 `critical` 投资策略的等级上限。
- **修复建议**：在汇总投资规则 `override_patch` 时记录来源规则的最高 `_IMPACT_RANK`，以真实 `impact_level` 秩写入 `explicit_target_levels`。

### [P1] BUG-03：同源等价组缺失 `丹恒·饮月` ↔ `丹恒·腾荒` 映射导致 3★ 后继续买卡
- **根因位置**：`working/core/decision/rules/synergy_and_role_rules.py:397-418`（`get_same_character_keys`）及 `working/data/season_rules.yaml`（`same_hero_equiv_groups`）
- **根因分析**：`SynergyAndRoleRules._get_same_character_keys("丹恒·饮月")` 返回集合不包含 `"丹恒·腾荒"`，商店买牌查重无法感知场上已存在的 3★ `丹恒·饮月`，导致在已满 3★ 时仍继续购买 `丹恒·腾荒` 浪费金币与备战席格位。
- **修复建议**：在 `season_rules.yaml` 的 `same_hero_equiv_groups` 中补齐 `["丹恒·饮月", "丹恒·腾荒"]`（及对应规范别名），确保 `get_same_character_keys` 与 3★ 防卡死逻辑同步生效。

### [P1] BUG-04：星徽佩戴候选排序与打分逻辑自相矛盾（奖励已有该羁绊的英雄）
- **根因位置**：`working/core/decision/equipment_engine.py:873-875`（对比 `_sort_field_candidates` 于 `equipment_engine.py:567`）
- **根因分析**：`_sort_field_candidates` 第 567 行通过 `not_has_emblem = 1 if (not emblem_bond or emblem_bond not in bonds) else 0` 表达“优先给尚未拥有该羁绊的英雄以凑新羁绊”；但 `plan_equipment_actions` 第 873-875 行却在 `if ebond and ebond in hero_bonds:` 时加 `+5000.0` 分，导致最终动作打分把星徽优先戴给**已经拥有该羁绊**的冗余单位。
- **修复建议**：将第 873-875 行的加分条件修正为 `if ebond and ebond not in hero_bonds: emblem_bonus = 5000.0`，与 `_sort_field_candidates` 语义保持一致。

### [P2] BUG-05：前排非主羁绊单位阻挡后排高分主羁绊专用前排换位
- **根因位置**：`working/core/decision/rules/combat_bid_rules.py:931-936`（`_eval_t42`）
- **根因分析**：第 933 行 `elif pt_f == "前排" and (pt_b == "前后排" or not mb_f): should_yield = False` 在第 935 行 `elif mb_b and not mb_f: should_yield = True` 之前抢先命中。当 `worst_front` 是非主羁绊专用前排（`pt_f == "前排"` 且 `not mb_f`）时，即使后排站着高分主羁绊专用前排（`pt_b == "前排"` 且 `mb_b == True`），也会错误返回 `should_yield = False`，将其卡死在后排。
- **修复建议**：将 `elif pt_f == "前排" and pt_b == "前后排":` 收窄为仅在 `pt_b == "前后排"` 且未满足 `mb_b and not mb_f` 时阻止换位，或将 `elif mb_b and not mb_f: should_yield = True` 提前至第 933 行之前。
