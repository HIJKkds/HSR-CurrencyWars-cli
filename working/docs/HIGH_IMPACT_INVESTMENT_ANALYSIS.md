# 高影响投资环境与投资策略全量筛选与专项处理映射报告

> **数据源红线**：本文档及 `data/high_impact_investment_rules.yaml` 100% 严格源自项目内已收录的官方百科 JSON：
> - `data/sr_wiki_investment_environments.json`（全部 72 条官方投资环境）
> - `data/sr_wiki_investment_strategies.json`（全部 304 条官方投资策略）
> - 辅助合法性校验：`data/bonds.json`（29 个羁绊）、`data/characters.json`（61 名角色）
>
> 每条规则均携带官方原始 `content_id`、`title`、`source_type` 与逐字一致的 `official_description`，并通过 `tests/unit/test_investment_special_handler.py` 自动化回溯校验（零编造、零废弃字段、Layer ② 零中文名称硬编码）。

## 1. 全量扫描与筛选统计总览

| 数据源 | 官方收录总数 | 纳入高影响规则数 | 纳入占比 | 剔除数（纯数值/一次性资源） |
| :--- | :---: | :---: | :---: | :---: |
| 投资环境 (`environment`) | 72 | **62** | 86.1% | 10 |
| 投资策略 (`strategy`) | 304 | **189** | 62.2% | 115 |
| **合计** | **376** | **251** | **66.8%** | **125** |

### 按机制类别分布

| 机制类别 (`category`) | 中文含义 | 环境数 | 策略数 | 小计 | Critical 级条目数 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `economy_and_interest` | 经济/利息/卖血与金币门槛 | 2 | 17 | **19** | 10 |
| `reroll_and_leveling` | 刷店/升级人口与经验节奏 | 6 | 24 | **30** | 10 |
| `bond_and_roster_bias` | 概念股/星徽/羁绊锁定与阵容倾向 | 34 | 60 | **94** | 4 |
| `cost_tier_and_star` | 费用段倾向/低费追三四星与升星机制 | 6 | 26 | **32** | 7 |
| `board_and_positioning` | 站位/前后排人数/备战席与场上锁定约束 | 1 | 22 | **23** | 12 |
| `equipment_and_emblem` | 装备合成/散件/拆装与补给机制 | 5 | 27 | **32** | 10 |
| `special_economy_or_streak` | 连胜连败/完胜无伤/遭遇节点与特殊节奏 | 8 | 13 | **21** | 3 |

- **影响等级分布**：`critical` = **56** 条，`high` = **160** 条，`medium` = **35** 条。

## 2. 筛选准入与剔除标准

### 2.1 准入标准（满足任一项即纳入）
1. **经济与利息改写**：改变利息上限、取消利息（买断制）、抬高囤金门槛（80/90/100/180 金）、零消费奖励、生命/金币互换、延后巨额返金、装备变现或理财存款。
2. **刷店与人口节奏**：改写刷店价格、限时/周期免费刷新、锁死最大人口上限（7 级）、卖血买经验、刷新送经验、买经验折扣或升级偷牌/送牌、禁用商店。
3. **羁绊与阵容锁定**：15 个概念股（含 `群攻概念股` 双官方 ID `8612`/`8587`）、17 个星徽邀请、20 个棱彩星徽套组、20 个金色星徽、10 个体系专属策略、多羁绊拼凑奖励、4 人口羁绊硬上限、零羁绊独狼机制。
4. **费用段与追星机制**：定向全 3/4 费商店、商店直出 2 星、低费追 3/4 星、首次买牌升 2 星并移出卡池、2 星密度/3 费 3 星 3 装叠加、5 费返利。
5. **站位/备战席/场上锁定**：参战后永久锁死不可售卖、备战席满席(>=8)/留空(<=4)/上限(3)、备战席最左/最右格定向定价或每回合突变、后排人数门槛(>=4/>=5)、前后排 1 号位联动、团队规模+2/人海>8。
6. **装备与补给机制**：双相同进阶合特权、恰好 2 件送第 3 件、3 件变特权、物品栏每回合随机刷新、空仓拿经验、出售角色拆进阶装、避免重复装备(OOTD)、冶金炉简易变进阶、限时投影仪当回合消耗、补给全拿。
7. **连胜/完胜/遭遇与特殊节奏**：3 倍连胜收益、5 连胜送财富宝钻、完胜加速倒计时/佩佩带装、免死翻盘、遭遇双倍奖励/升档/二极难度、超级次元扑满爆发要求。

### 2.2 剔除标准（不干扰博弈决策树）
- **剔除投资环境（10 条）**：仅改变全局策略品质元数据（`彩虹时代`/`黄金时代`/`白银时代`/`头彩`/`尾彩`/`联席决策`）、纯削弱敌方词缀（`敌后破坏`）或纯一次性开局物资（`火药味`/`特权阶级`/`蓝海`）。
- **剔除投资策略（115 条）**：纯战斗数值加成（如 `战术义眼`、`幸运之子`、`幸运喷雾`、`打通上下游`、`榜样的力量`、`攻防一体`、`爆仓`、`创伤小组`、`前段发力`、`当头一棒`）、纯降低敌人难度（`简单模式`/`难度修改器`/`退化`）、以及无后续运营约束的一次性静态资源包或延迟三选一弹窗（如 `经验到账`、`四费援军`、`黄金期货`、`彩虹期货`、`精密拆装·银/金/彩`、`爆晶矿` 系列）。

## 3. 三层架构与核心 API 设计

### 3.1 模块职责边界
- **Layer ① 纯数据表**：`data/high_impact_investment_rules.yaml`（支持 `DataRepository` 基于 `RLock + mtime_ns` 的无感热加载）。
- **Layer ② 通用处理引擎**：`core/decision/investment_special_handler.py`（零中文条目名硬编码，提供标识归一化匹配、同名双 ID 精准去重、多规则冲突安全归并、以及基于抽象 `behavior_flags` 的 6 类运行时上下文守卫）。
- **Layer ③ 决策引擎集成**：无缝输出标准 `ResolvedSpecialOverrides`（13 维现役有效字段，零废弃字段残留），并通过 `build_override_hook()` 直接对接 `SpecialOverrideRegistry`。

### 3.2 公开 API 摘要
```python
from core.decision.investment_special_handler import (
    InvestmentImpactRule,
    InvestmentImpactAssessment,
    InvestmentSpecialHandler,
    get_investment_special_handler,
)

handler = get_investment_special_handler()
assessment = handler.assess(
    environments=("欢愉概念股",),
    strategies=("利息上调", "阿哈大悦"),
    stage="2-3", gold=60, hp=85, level=7,
)
# assessment.override_patch -> ResolvedSpecialOverrides
# assessment.bond_biases    -> {'欢愉': 85.0}
# assessment.behavior_flags -> {'preferred_main_bond': '欢愉', 'interest_cap_gold': 100, ...}
```

### 3.3 多规则冲突安全归并与运行时守卫规则
| 冲突/上下文场景 | 安全归并策略 |
| :--- | :--- |
| 零利息规则（`no_interest`） vs 利息上调 | 零利息硬约束胜出：`interest_cap_override = 0`；若无非利息囤金目标（如 80/180 金），则同步将 `gold_floor_override` 归零 |
| 多条刷店费用覆写（如 1 金 vs 0 金免刷） | 取最小值 `min(...)`，免刷（0 金）优先 |
| 速升目标（9 级） vs 硬等级上限（7 级） | 由 `max_level_cap` 强制钳制 `target_level_override <= 7`；到达上限后自动置 `buy_exp_weight_mult = 0.0` |
| 卖血买经验 + 低血量（`hp <= buy_exp_hp_min_safe`） | 自动触发 `buy_exp_hp_guard_triggered = True`，置 `buy_exp_weight_mult = 0.0` 防暴毙 |
| 承伤翻倍 / 高额囤金 + 低血量保命阈值 | 自动触发 `survival_override_active = True`，下调 `gold_floor_override <= 20`（极危 <=25 血时归 0）并解除刷新抑制 |
| 备战席满席 vs 留空 / 最左格锚定 vs 突变 / 相同装融合 vs 不重复装 | 自动置入对应 `*_conflict = True` 标志并在 `advisories` 产出中文冲突提示，不抛异常 |
| `群攻概念股` 双官方 ID（`8612` / `8587`）或 `title + content_id` 共传 | 两阶段匹配（先精确 ID 后标题），按 `(source_type, normalized_title)` 去重，杜绝重复叠加 |

### 3.4 推荐集成方式（供协调器挂载）
1. **`core/decision/__init__.py`**：导出 `InvestmentImpactRule`、`InvestmentImpactAssessment`、`InvestmentSpecialHandler`、`get_investment_special_handler`。
2. **`core/decision/special_overrides.py` 或 `core/state_machine/arbiter.py`**：
   - **方式 A（推荐，一行挂钩）**：在 `SpecialOverrideRegistry` 初始化或 `build_currency_war_state_machine()` 启动时注册全局通配钩子：
     ```python
     from core.decision.investment_special_handler import get_investment_special_handler
     get_special_override_registry().register_environment_hook("*", get_investment_special_handler().build_override_hook())
     ```
     （注意：单个 `*` 钩子即可同时接收 `ctx.environments` 与 `ctx.strategies`，无需在 strategy 钩子中重复注册。）
   - **方式 B（显式调用）**：在 `arbiter.py` 的 `_sync_runtime_modifiers_and_overrides()` 中调用 `assessment = get_investment_special_handler().assess(...)`，将 `assessment.override_patch` 合并至 `overrides`，并把 `assessment.bond_biases` / `assessment.cost_tier_bonuses` 同步至 `RuntimePolicyModifiers`。

## 4. 七大机制类别全量高影响条目清单

### 4.1 `economy_and_interest` — 经济/利息/卖血与金币门槛（共 19 条）

_直接改写利息上限、零利息买断、保底金币线、零消费奖励、延后巨额返现、装备变现或生命/金币互换等经济决策树。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8582 | **策略大师** | `medium` | `extra_strategy_scales_gold,extra_strategy_node` | 拥有越多投资策略获金越多且3-5额外给策略，优先选取期货/再议类衍生投资策略。 |
| 环境 | 8559 | **增发货币** | `medium` | `exp_mult=1.15; plane_start_gold_influx` | 每位面开局注入6/8/12金币，可更快吃满50金利息并提速升人口节奏。 |
| 策略 | 8494 | **装备变现+** | `high` | `allow_equipment_selling` | 解锁装备出售变现（含散件/进阶/特权/星徽/宝钻），多余无用装备可及时售卖换取关键利息或D牌资金。 |
| 策略 | 8493 | **装备变现** | `high` | `allow_equipment_selling` | 解锁装备出售变现，冗余装备可折现冲刺利息门槛或关键人口。 |
| 策略 | 8489 | **狸财经狸** | `high` | `gold_floor=20; protect_tanuki_entity` | 狸狸初始20金每回合复利+2金，若自身金币<20会被迫取款；保持自身金币>=20让狸狸复利滚到三位面首领取出。 |
| 策略 | 8487 | **不等价交换** | `critical` | `gold_floor=20; hp_gold_swapped` | 小队生命值与金币互换！若交换后高金低血必须立刻放弃存息全速提战力保命；若低金高血则稳健重建经济。 |
| 策略 | 8486 | **搜打撤** | `critical` | `combat_ov=disable_field_low_score_sell; free_refresh_every_node` | 每节点送1次免费刷新，通关下个首领后返还场上+备战席全部角色等值金币！打完下个首领前尽量把余钱换成高费卡塞满备战席套利。 |
| 策略 | 8481 | **星际和平保险** | `high` | `post_combat_hp_heal,safe_hp_floor_delta` | 已损生命转金币且每次战斗后回10血，续航极强，可适当降低安全血线以更贪经济与升人口。 |
| 策略 | 8474 | **决议：娱乐星球** | `critical` | `gold_floor=180; exp_mult=0.4; gold_milestone_target` | 终极攒钱局：开局+50金但承伤翻倍，凑满180金进战即把剩余非首领节点全变奖励节点！高血量下全力憋钱冲180金，低血量需防暴毙。 |
| 策略 | 8460 | **本金充裕+** | `critical` | `gold_floor=80; non_interest_gold_target` | 超过50金后每多10金每节点送1次免费刷新（最多3次，80金吃满），将经济保底线抬升至80金币！ |
| 策略 | 8459 | **本金充裕** | `critical` | `gold_floor=80; non_interest_gold_target` | 超过50金后每多10金每节点送1次免费刷新（80金吃满3次），将保底线抬升至80金币。 |
| 策略 | 8458 | **买断制** | `critical` | `interest_cap=0; gold_floor=0; exp_mult=1.3` | 硬规则：不再获得任何利息且每节点送4经验！严禁存钱吃息，每回合把多余金币全部转化为人口与场上即时战力。 |
| 策略 | 8457 | **利息上调** | `critical` | `interest_cap=100; gold_floor=100; interest_cap_gold` | 最大利息升至10金（对应100金币档），前期在安全血量下全力储蓄至100金吃满每回合10金高额复利。 |
| 策略 | 8451 | **开源节流** | `critical` | `interest_cap=90; gold_floor=90; interest_cap_gold` | 利息上限升至9金，且若上节点未花费金币直接领满9金最大利息！非关键回合严格执行零消费空过白嫖9金。 |
| 策略 | 8426 | **超发货币** | `critical` | `gold_floor=0; gold_locked_for_nodes` | 当前金币清零并于5节点后返还原金币+70金，未来5节点依靠既有战力稳血度过，返款后直接起飞拉人口搜卡。 |
| 策略 | 8399 | **定期福利** | `medium` | `exp_mult=1.1; passive_gold_per_node` | 每进入新节点稳定+2金币，可持续加快吃满利息与升级人口的运营曲线。 |
| 策略 | 8332 | **保险** | `medium` | `hp_loss_compensation_step,safe_hp_floor_delta` | 每损失20血返5金+1简易装备，降低了连败/卖血过渡的惩罚成本。 |
| 策略 | 8282 | **尾款交付** | `medium` | `final_supply_gold_bonus` | 进入最后一次补给后必得30金币，中后期D牌与拉人口不必过度畏缩保留余钱。 |
| 策略 | 8281 | **存款回报** | `critical` | `zero_spend_turn_reward` | 上节点零消费则下节点白送2次免费刷新（等价4金），过渡回合尽量忍住不花钱以触发零消费红利。 |

### 4.2 `reroll_and_leveling` — 刷店/升级人口与经验节奏（共 30 条）

_改写刷店费用、提供高频/限时免费刷新、锁死等级上限、卖血买经验、买经验折扣、刷新送经验或禁用商店等运营节奏机制。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8585 | **光环采购** | `medium` | `halo_refresh_cost,free_halo_refreshes` | 主角光环刷新固定1金且送6次免费刷新，光环选择节点应积极刷新追求顶配光环。 |
| 环境 | 8584 | **刷刷刷** | `high` | `plane_start_free_refreshes,consume_free_refreshes_first` | 第一/二/三位面开局送2/3/4次免费刷新，进入新位面后优先打完免费刷新补强质量再存利息。 |
| 环境 | 8578 | **成功经验** | `high` | `target_lv=8; exp_mult=1.35; level_milestone_target` | 升到8级后连续3节点共送36经验直通9级，前期优先拉8人口以尽快触发经验雪球。 |
| 环境 | 8566 | **长线利好** | `critical` | `gold_floor=30; reroll_cost=1; paid_reroll_milestone` | 付费刷新满30次后返20金且永久1金刷新，可适度压低保底金币积极刷店加速解锁1金刷店。 |
| 环境 | 8560 | **轮岗** | `medium` | `random_cost_tier_double_odds_each_round` | 每回合随机1个费用段刷出概率翻倍，当目标体系主力费用段翻倍时集中刷店。 |
| 环境 | 8556 | **二手市场** | `critical` | `gold_floor=30; reroll_milestone_target` | 商店刷新满20次立返30金币+员工投影仪，中前期应积极利用多余经济刷店尽早吃下返利。 |
| 策略 | 8480 | **控制规模** | `critical` | `target_lv=7; exp_mult=0.5; cost=2费+25,3费+35` | 硬上限：最大等级锁死7级并送财富宝钻+32金！升到7级后彻底禁用买经验，全部经济投入追2/3费三星阵容。 |
| 策略 | 8469 | **奋斗协议** | `critical` | `target_lv=9; exp_mult=1.6; buy_exp_costs_hp` | 买经验改为消耗6点生命而非金币且首领战后回50血！高血量时可免费卖血狂拉9人口并留住全额金币吃利息，低血量(<28)强制停手防暴毙。 |
| 策略 | 8468 | **高效决策** | `critical` | `reroll_cost=0; exp_mult=0.2; timed_infinite_free_refreshes_sec` | 限时50秒9999次免费刷新！立刻暂停买经验，在50秒内高速连续刷店搜满核心高星卡牌。 |
| 策略 | 8467 | **淘金客** | `critical` | `exp_mult=0.65; paid_reroll_grants_exp` | 每次花钱刷新附赠2点经验，刷店兼具提质量与升人口双重收益，大幅提高主动刷店占比并降低纯买经验权重。 |
| 策略 | 8464 | **晋升名额** | `high` | `exp_mult=1.35; buy_exp_upgrades_shop_card` | 每次买经验都会把商店1张随机牌升1费，优先先买经验再检查商店抓提前刷出的高费核心。 |
| 策略 | 8461 | **节节高升** | `high` | `target_lv=9; exp_mult=1.5; level_up_grants_two_star_unit` | 每次升级赠送1个(等级-4)费的2星角色+1金（8级送2星4费、9级送2星5费），全力速升人口并在升级前留空备战格。 |
| 策略 | 8453 | **概率事件** | `critical` | `reroll_cost=1; reroll_free_proc_chance` | 刷新50%概率返1次免费刷新，期望刷店成本减半至约1金，显著利好赌狗与中后期大搜追星。 |
| 策略 | 8452 | **商业间谍** | `critical` | `target_lv=9; exp_mult=1.75; buy_exp_cost_discount` | 买经验费用-1且每次升级刷新商店并白拿最贵的3个角色！极度强力速升引擎，升级前务必留出3个备战席空位。 |
| 策略 | 8439 | **双手狸开键盘！** | `high` | `auto_shop_helper_active,keep_core_units_fielded_for_autobuy` | Gemi狸每节点免费刷2次并自动买下场上已有角色且叠幸运一击，确保场上只留想追星的核心角色并留足买牌余钱与备战位。 |
| 策略 | 8422 | **大裁员** | `high` | `reroll_cost=0; board_wiped_rebuild_immediately` | 全场与备战席双倍售价清空并送9次免费刷新，必须当回合立刻用完免费刷新重建完整战斗阵容防掉血。 |
| 策略 | 8420 | **市场混乱** | `high` | `reward_node_auto_refresh_4s,avoid_manual_reroll_in_reward_node` | 奖励节点备战阶段商店每4秒自动强制刷新7次，奖励节点禁止手动花钱刷店，专注眼疾手快抓牌。 |
| 策略 | 8419 | **固定理财+** | `medium` | `exp_mult=1.15; plane_start_exp` | 现在及每位面开始送6经验+3次免费刷新，兼顾提速升级与免费提质量。 |
| 策略 | 8418 | **固定理财** | `medium` | `exp_mult=1.1; plane_start_exp` | 现在及每位面开始送4经验+2次免费刷新，稳健加速运营节奏。 |
| 策略 | 8401 | **加油站** | `high` | `free_refresh_every_node,consume_free_refreshes_first` | 每进入新节点必送1次免费刷新，每回合进入商店优先白嫖完免费刷新。 |
| 策略 | 8357 | **刷新连锁+** | `high` | `halo_refresh_grants_shop_refresh,free_halo_refreshes` | 刷新主角光环即送1次免费商店刷新（附带6次免费光环刷新），务必打满免费光环刷新联动赚取免费D牌。 |
| 策略 | 8356 | **刷新连锁** | `high` | `halo_refresh_grants_shop_refresh,free_halo_refreshes` | 刷新主角光环即送免费商店刷新（附带3次免费光环刷新），光环阶段打完免费次数赚取商店白嫖刷新。 |
| 策略 | 8355 | **换角开演** | `medium` | `free_halo_refreshes,can_reselect_protagonist` | 获得重选主角与10次免费光环刷新，可顺应中期已成型的主羁绊重新定向最优主角与光环。 |
| 策略 | 8349 | **免战牌** | `high` | `target_lv=9; exp_mult=1.35; skip_next_combats` | 直接跳过2场战斗并获30经验！2回合零掉血安全发育窗口，全力存息速升8/9人口。 |
| 策略 | 8331 | **钻石商人** | `high` | `target_lv=9; exp_mult=1.4; level_milestone_target` | 升到9级直接奖励【财富宝钻】（+1人口），强烈偏向速9运营路线。 |
| 策略 | 8319 | **成长的快乐** | `high` | `target_lv=9; exp_mult=1.4; level_milestone_target` | 升到8级后买经验降价1金币，优先速8后借折扣低成本冲9/10级。 |
| 策略 | 8309 | **合并同类项** | `high` | `reroll_cost=1; reroll_duplicate_rebate_gold` | 刷新出现2个相同角色返1金币并送4次免费刷新，显著降低D牌净成本，利好低费/中费追星。 |
| 策略 | 8300 | **躺平** | `critical` | `combat_ov=disable_shop_open; disable_shop_for_nodes` | 硬约束：未来3个节点无法在商店买牌和刷新（随后得20金）！3节点内禁止无效点开商店，专注调整既有站位、装备与升级人口。 |
| 策略 | 8297 | **成长基金** | `critical` | `target_lv=9; exp_mult=1.5; level_milestone_target` | 到达9级立刻发放36金币巨额返现！强烈导向速9策略，8级切勿过度D牌浪费经济。 |
| 策略 | 8277 | **免费午餐** | `high` | `free_refreshes_granted,consume_free_refreshes_first` | 直接获得11次免费刷新，在不伤利息的前提下集中刷店追关键二/三星核心。 |

### 4.3 `bond_and_roster_bias` — 概念股/星徽/羁绊锁定与阵容倾向（共 94 条）

_通过概念股概率提升、定向星徽/星徽套组、专属羁绊联动、多羁绊阈值奖励、4人口羁绊上限或零羁绊独狼机制重塑阵容方向。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8617 | **反击概念股** | `high` | `bond=反击+45; preferred_main_bond` | 开局锁定【反击】高刷出概率，优先围绕【反击】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8616 | **欢愉概念股** | `high` | `bond=欢愉+45; preferred_main_bond` | 开局锁定【欢愉】高刷出概率，优先围绕【欢愉】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8615 | **召唤概念股** | `high` | `bond=召唤+45; preferred_main_bond` | 开局锁定【召唤】高刷出概率，优先围绕【召唤】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8614 | **击破概念股** | `high` | `bond=击破+45; preferred_main_bond` | 开局锁定【击破】高刷出概率，优先围绕【击破】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8613 | **连击概念股** | `high` | `bond=连击+45; preferred_main_bond` | 开局锁定【连击】高刷出概率，优先围绕【连击】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8612 | **群攻概念股** | `high` | `bond=群攻+45; preferred_main_bond` | 开局锁定【群攻】高刷出概率，优先围绕【群攻】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8611 | **持续伤害概念股** | `high` | `bond=持续伤害+45; preferred_main_bond` | 开局锁定【持续伤害】高刷出概率，优先围绕【持续伤害】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8610 | **追击概念股** | `high` | `bond=追击+45; preferred_main_bond` | 开局锁定【追击】高刷出概率，优先围绕【追击】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8609 | **千星商会概念股** | `high` | `bond=千星商会+45; preferred_main_bond` | 开局锁定【千星商会】高刷出概率，优先围绕【千星商会】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8608 | **开拓银轨概念股** | `high` | `bond=开拓银轨+45; preferred_main_bond` | 开局锁定【开拓银轨】高刷出概率，优先围绕【开拓银轨】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8607 | **幻月游戏概念股** | `high` | `bond=幻月游戏+45; preferred_main_bond` | 开局锁定【幻月游戏】高刷出概率，优先围绕【幻月游戏】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8606 | **奇兽花园概念股** | `high` | `bond=奇兽花园+45; preferred_main_bond` | 开局锁定【奇兽花园】高刷出概率，优先围绕【奇兽花园】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8605 | **仙舟舰队概念股** | `high` | `bond=仙舟舰队+45; preferred_main_bond` | 开局锁定【仙舟舰队】高刷出概率，优先围绕【仙舟舰队】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8587 | **群攻概念股** | `high` | `bond=群攻+45; preferred_main_bond` | 开局锁定【群攻】高刷出概率，优先围绕【群攻】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8450 | **能量概念股** | `high` | `bond=能量+45; preferred_main_bond` | 开局锁定【能量】高刷出概率，优先围绕【能量】建立主羁绊并在商店与补给阶段优先抓取对应体系角色与星徽。 |
| 环境 | 8604 | **能量邀请** | `high` | `bond=能量+35; preferred_main_bond` | 开局自带【能量】星徽（+1羁绊阶梯），可提前凑出高阶【能量】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8603 | **反击邀请** | `high` | `bond=反击+35; preferred_main_bond` | 开局自带【反击】星徽（+1羁绊阶梯），可提前凑出高阶【反击】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8602 | **欢愉邀请** | `high` | `bond=欢愉+35; preferred_main_bond` | 开局自带【欢愉】星徽（+1羁绊阶梯），可提前凑出高阶【欢愉】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8601 | **召唤邀请** | `high` | `bond=召唤+35; preferred_main_bond` | 开局自带【召唤】星徽（+1羁绊阶梯），可提前凑出高阶【召唤】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8600 | **击破邀请** | `high` | `bond=击破+35; preferred_main_bond` | 开局自带【击破】星徽（+1羁绊阶梯），可提前凑出高阶【击破】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8599 | **连击邀请** | `high` | `bond=连击+35; preferred_main_bond` | 开局自带【连击】星徽（+1羁绊阶梯），可提前凑出高阶【连击】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8598 | **群攻邀请** | `high` | `bond=群攻+35; preferred_main_bond` | 开局自带【群攻】星徽（+1羁绊阶梯），可提前凑出高阶【群攻】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8597 | **持续伤害邀请** | `high` | `bond=持续伤害+35; preferred_main_bond` | 开局自带【持续伤害】星徽（+1羁绊阶梯），可提前凑出高阶【持续伤害】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8596 | **追击邀请** | `high` | `bond=追击+35; preferred_main_bond` | 开局自带【追击】星徽（+1羁绊阶梯），可提前凑出高阶【追击】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8595 | **黄金大饭店邀请** | `high` | `bond=黄金大饭店+35; preferred_main_bond` | 开局自带【黄金大饭店】星徽（+1羁绊阶梯），可提前凑出高阶【黄金大饭店】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8594 | **梦境交织邀请** | `high` | `bond=梦境交织+35; preferred_main_bond` | 开局自带【梦境交织】星徽（+1羁绊阶梯），可提前凑出高阶【梦境交织】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8593 | **小小巨人邀请** | `high` | `bond=小小巨人+35; preferred_main_bond` | 开局自带【小小巨人】星徽（+1羁绊阶梯），可提前凑出高阶【小小巨人】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8592 | **星核猎手邀请** | `high` | `bond=星核猎手+35; preferred_main_bond` | 开局自带【星核猎手】星徽（+1羁绊阶梯），可提前凑出高阶【星核猎手】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8591 | **开拓银轨邀请** | `high` | `bond=开拓银轨+35; preferred_main_bond` | 开局自带【开拓银轨】星徽（+1羁绊阶梯），可提前凑出高阶【开拓银轨】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8590 | **星间旅人邀请** | `high` | `bond=星间旅人+35; preferred_main_bond` | 开局自带【星间旅人】星徽（+1羁绊阶梯），可提前凑出高阶【星间旅人】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8589 | **幻月游戏邀请** | `high` | `bond=幻月游戏+35; preferred_main_bond` | 开局自带【幻月游戏】星徽（+1羁绊阶梯），可提前凑出高阶【幻月游戏】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8588 | **奇兽花园邀请** | `high` | `bond=奇兽花园+35; preferred_main_bond` | 开局自带【奇兽花园】星徽（+1羁绊阶梯），可提前凑出高阶【奇兽花园】羁绊，优先向该体系倾斜并尽快给核心副位佩戴星徽。 |
| 环境 | 8564 | **劳务派遣合同** | `high` | `starting_emblem_granted,boss_node_grants_emblem_unit` | 开局给随机星徽且每次首领节点赠送对应羁绊角色，应顺应获赠星徽定阵并在首领节点前保留备战空位。 |
| 环境 | 8561 | **三星佩佩** | `high` | `protect_peppy_entity,multi_emblem_anchor_count` | 开局携带3个随机星徽的佩佩，务必保护佩佩在场并围绕其3个羁绊拼凑多羁绊联动阵容。 |
| 策略 | 8518 | **守护星徽套组** | `high` | `bond=守护+40; preferred_main_bond` | 棱彩套组直给【守护星徽】+【真珠】+【生命之环】，直接向【守护】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8517 | **治疗星徽套组** | `high` | `bond=治疗+40; preferred_main_bond` | 棱彩套组直给【治疗星徽】+【灵砂】+【生命之环】，直接向【治疗】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8516 | **能量星徽套组** | `high` | `bond=能量+40; preferred_main_bond` | 棱彩套组直给【能量星徽】+【绯英】+【永动机】，直接向【能量】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8515 | **反击星徽套组** | `high` | `bond=反击+40; preferred_main_bond` | 棱彩套组直给【反击星徽】+【云璃】+【高周波电锯】，直接向【反击】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8514 | **欢愉星徽套组** | `high` | `bond=欢愉+40; preferred_main_bond` | 棱彩套组直给【欢愉星徽】+【火花】+【高周波电锯】，直接向【欢愉】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8513 | **召唤星徽套组** | `high` | `bond=召唤+40; preferred_main_bond` | 棱彩套组直给【召唤星徽】+【景元】+【高周波电锯】，直接向【召唤】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8512 | **击破星徽套组** | `high` | `bond=击破+40; preferred_main_bond` | 棱彩套组直给【击破星徽】+【忘归人】+【虫洞掘进钻头】，直接向【击破】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8511 | **连击星徽套组** | `high` | `bond=连击+40; preferred_main_bond` | 棱彩套组直给【连击星徽】+【那刻夏】+【高周波电锯】，直接向【连击】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8510 | **群攻星徽套组** | `high` | `bond=群攻+40; preferred_main_bond` | 棱彩套组直给【群攻星徽】+【瓦尔特】+【高周波电锯】，直接向【群攻】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8509 | **持续伤害星徽套组** | `high` | `bond=持续伤害+40; preferred_main_bond` | 棱彩套组直给【持续伤害星徽】+【桂乃芬】+【星航履】，直接向【持续伤害】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8508 | **追击星徽套组** | `high` | `bond=追击+40; preferred_main_bond` | 棱彩套组直给【追击星徽】+【托帕&账账】+【反卫星狙击枪】，直接向【追击】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8507 | **黄金大饭店星徽套组** | `high` | `bond=黄金大饭店+40; preferred_main_bond` | 棱彩套组直给【黄金大饭店星徽】+【万敌】+【反重力皮靴】，直接向【黄金大饭店】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8506 | **梦境交织星徽套组** | `high` | `bond=梦境交织+40; preferred_main_bond` | 棱彩套组直给【梦境交织星徽】+【黑天鹅】+【光速螺旋桨】，直接向【梦境交织】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8505 | **小小巨人星徽套组** | `high` | `bond=小小巨人+40; preferred_main_bond` | 棱彩套组直给【小小巨人星徽】+【刻律德菈】+【信心注入器】，直接向【小小巨人】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8504 | **星核猎手星徽套组** | `high` | `bond=星核猎手+40; preferred_main_bond` | 棱彩套组直给【星核猎手星徽】+【流萤】+【虫洞掘进钻头】，直接向【星核猎手】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8503 | **开拓银轨星徽套组** | `high` | `bond=开拓银轨+40; preferred_main_bond` | 棱彩套组直给【开拓银轨星徽】+【瓦尔特】+【高周波电锯】，直接向【开拓银轨】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8502 | **星间旅人星徽套组** | `high` | `bond=星间旅人+40; preferred_main_bond` | 棱彩套组直给【星间旅人星徽】+【忘归人】+【虫洞掘进钻头】，直接向【星间旅人】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8501 | **幻月游戏星徽套组** | `high` | `bond=幻月游戏+40; preferred_main_bond` | 棱彩套组直给【幻月游戏星徽】+【火花】+【高周波电锯】，直接向【幻月游戏】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8500 | **奇兽花园星徽套组** | `high` | `bond=奇兽花园+40; preferred_main_bond` | 棱彩套组直给【奇兽花园星徽】+【那刻夏】+【高周波电锯】，直接向【奇兽花园】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8499 | **仙舟舰队星徽套组** | `high` | `bond=仙舟舰队+40; preferred_main_bond` | 棱彩套组直给【仙舟舰队星徽】+【桂乃芬】+【星航履】，直接向【仙舟舰队】大羁绊定阵并及时佩戴星徽。 |
| 策略 | 8378 | **守护星徽** | `high` | `bond=守护+35; preferred_main_bond` | 金色策略直给【守护星徽】与【真珠】，强化【守护】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8377 | **治疗星徽** | `high` | `bond=治疗+35; preferred_main_bond` | 金色策略直给【治疗星徽】与【灵砂】，强化【治疗】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8376 | **能量星徽** | `high` | `bond=能量+35; preferred_main_bond` | 金色策略直给【能量星徽】与【绯英】，强化【能量】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8375 | **反击星徽** | `high` | `bond=反击+35; preferred_main_bond` | 金色策略直给【反击星徽】与【云璃】，强化【反击】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8374 | **欢愉星徽** | `high` | `bond=欢愉+35; preferred_main_bond` | 金色策略直给【欢愉星徽】与【火花】，强化【欢愉】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8373 | **召唤星徽** | `high` | `bond=召唤+35; preferred_main_bond` | 金色策略直给【召唤星徽】与【景元】，强化【召唤】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8372 | **击破星徽** | `high` | `bond=击破+35; preferred_main_bond` | 金色策略直给【击破星徽】与【忘归人】，强化【击破】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8371 | **连击星徽** | `high` | `bond=连击+35; preferred_main_bond` | 金色策略直给【连击星徽】与【那刻夏】，强化【连击】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8370 | **群攻星徽** | `high` | `bond=群攻+35; preferred_main_bond` | 金色策略直给【群攻星徽】与【瓦尔特】，强化【群攻】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8369 | **持续伤害星徽** | `high` | `bond=持续伤害+35; preferred_main_bond` | 金色策略直给【持续伤害星徽】与【桂乃芬】，强化【持续伤害】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8368 | **追击星徽** | `high` | `bond=追击+35; preferred_main_bond` | 金色策略直给【追击星徽】与【托帕&账账】，强化【追击】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8367 | **黄金大饭店星徽** | `high` | `bond=黄金大饭店+35; preferred_main_bond` | 金色策略直给【黄金大饭店星徽】与【万敌】，强化【黄金大饭店】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8366 | **梦境交织星徽** | `high` | `bond=梦境交织+35; preferred_main_bond` | 金色策略直给【梦境交织星徽】与【黑天鹅】，强化【梦境交织】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8365 | **小小巨人星徽** | `high` | `bond=小小巨人+35; preferred_main_bond` | 金色策略直给【小小巨人星徽】与【刻律德菈】，强化【小小巨人】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8364 | **星核猎手星徽** | `high` | `bond=星核猎手+35; preferred_main_bond` | 金色策略直给【星核猎手星徽】与【流萤】，强化【星核猎手】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8363 | **开拓银轨星徽** | `high` | `bond=开拓银轨+35; preferred_main_bond` | 金色策略直给【开拓银轨星徽】与【瓦尔特】，强化【开拓银轨】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8362 | **星间旅人星徽** | `high` | `bond=星间旅人+35; preferred_main_bond` | 金色策略直给【星间旅人星徽】与【忘归人】，强化【星间旅人】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8361 | **幻月游戏星徽** | `high` | `bond=幻月游戏+35; preferred_main_bond` | 金色策略直给【幻月游戏星徽】与【火花】，强化【幻月游戏】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8360 | **奇兽花园星徽** | `high` | `bond=奇兽花园+35; preferred_main_bond` | 金色策略直给【奇兽花园星徽】与【那刻夏】，强化【奇兽花园】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8359 | **仙舟舰队星徽** | `high` | `bond=仙舟舰队+35; preferred_main_bond` | 金色策略直给【仙舟舰队星徽】与【桂乃芬】，强化【仙舟舰队】体系成型速度并提高体系角色抓取权重。 |
| 策略 | 8543 | **独乐乐不如众乐乐** | `high` | `bond=欢愉+45; preferred_main_bond` | 阿哈装备可给角色穿戴且售价+2金并送3欢愉角色，直接围绕【欢愉】体系建队并充分利用阿哈装备。 |
| 策略 | 8542 | **人脉进阶** | `high` | `prefer_wide_synergies,reward_scales_with_active_bonds` | 单场激活越来越多非独立羁绊即可领取递增奖励，应多拼小羁绊与双羁绊挂件刷满阶段奖励。 |
| 策略 | 8540 | **人脉网络+** | `medium` | `prefer_emblem_synergy_pivot,random_emblems_granted` | 获得3个随机星徽与冶金炉，应立刻盘点星徽组合重构主副大羁绊方向。 |
| 策略 | 8539 | **人脉网络** | `medium` | `prefer_emblem_synergy_pivot,random_emblems_granted` | 获得3个随机星徽，应顺应星徽组合快速转阵冲刺高阶羁绊。 |
| 策略 | 8526 | **多元化团队** | `critical` | `target_lv=9; exp_mult=1.2; cost=4费+20,5费+35` | 硬约束：获得2个财富宝钻但所有羁绊上限锁死在4人口！严禁强追6/8/10纵向大羁绊，必须转高费多拼凑阵容。 |
| 策略 | 8445 | **佩佩驾到** | `high` | `protect_peppy_entity,multi_emblem_anchor_count` | 获得携带3个永久星徽的佩佩，务必保护佩佩在场并以其3星徽为核心凑多羁绊。 |
| 策略 | 8409 | **不要小看我们的羁绊** | `critical` | `exp_mult=1.25; synergy_quest_target_count` | 核心任务：凑出8个已激活羁绊并完成1场战斗即可获5个随机星徽！应积极升人口并临时拼凑多羁绊完成任务。 |
| 策略 | 8394 | **羁绊的力量** | `high` | `prefer_wide_synergies` | 每激活1个非独立羁绊全队+5%增伤与+3%减伤，布阵优先多开羁绊数量而非单堆无羁绊白板。 |
| 策略 | 8339 | **团队力量·银** | `medium` | `prefer_wide_synergies` | 每激活1个非独立羁绊全队+3%前后台强度，优先补齐副羁绊挂件。 |
| 策略 | 8266 | **团队力量·金** | `high` | `prefer_wide_synergies` | 每激活1个羁绊全队+6%前后台强度与+4%生命，高收益鼓励多开羁绊拼多多体系。 |
| 策略 | 8257 | **独狼** | `critical` | `cost=4费+25,5费+40; zero_synergy_solo_carry` | 反羁绊核心机制：不激活非独立羁绊的角色获+120%前后台强度与36%减伤！优先混搭单卡强力高费与独立羁绊，故意拆散主羁绊。 |
| 策略 | 8254 | **阿哈大悦** | `high` | `bond=欢愉+40; preferred_main_bond` | 强化【欢愉】体系核心阿哈（+40%增伤+N选1装备模板），优先激活欢愉并抓取星神★阿哈。 |
| 策略 | 8253 | **愈挫愈烈** | `high` | `bond=反击+40; preferred_main_bond` | 【反击王】受击叠反伤倍率至99层，强烈锁定【反击】体系并强化前排承伤续航。 |
| 策略 | 8252 | **伙伴总动员** | `high` | `bond=召唤+40; preferred_main_bond` | 送佩佩且每个非角色成员提升【召唤力】+1，围绕【召唤】建队并保留佩佩等非角色单位。 |
| 策略 | 8251 | **终结加演** | `high` | `bond=能量+40; preferred_main_bond` | 【能量】羁绊终结技效果额外触发1次，强力锁向【能量】大羁绊并优先回能装。 |
| 策略 | 8250 | **全速开拓+** | `high` | `bond=开拓银轨+45; preferred_main_bond` | 每位面送80开拓力且列车240%伤害，强力锁定【开拓银轨】主羁绊。 |
| 策略 | 8249 | **全速开拓** | `high` | `bond=开拓银轨+40; preferred_main_bond` | 每位面送60开拓力且列车200%伤害，强烈偏向【开拓银轨】主羁绊。 |
| 策略 | 8248 | **幻月集结** | `critical` | `bond=幻月游戏+55; preferred_main_bond` | 直接分两批送齐全部【幻月游戏】成员，几乎必转【幻月游戏】体系且3节点后需预留备战空位。 |
| 策略 | 8247 | **舰装焕新** | `high` | `bond=仙舟舰队+40; preferred_main_bond` | 【仙舟舰队】50%概率将简易装备临时升为特权装备，偏向【仙舟舰队】并可给体系单位分散穿戴单件简易散件。 |
| 策略 | 8246 | **奇美成长记** | `high` | `exp_mult=1.3; bond=奇兽花园+40; preferred_main_bond` | 商店升级即送2奇美能量+6金币并赠那刻夏与奇美拉投影仪，绑定【奇兽花园】并显著提高升人口频率。 |

### 4.4 `cost_tier_and_star` — 费用段倾向/低费追三四星与升星机制（共 32 条）

_强制或大幅放大特定费用段（1/2/3/4/5费）价值、提供定向全同费商店、商店直出2星、首次买牌升2星或追3/4星收益。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8586 | **青梅牛马** | `critical` | `target_lv=5; exp_mult=0.75; cost=1费+45` | 开局送2个实习生投影仪，首次同时拥有2个3星1费角色奖励完美投影仪；前期压级追两个1费三星收益极高。 |
| 环境 | 8579 | **人才储备** | `critical` | `target_lv=7; exp_mult=1.05; cost=3费+45` | 开局给3个3费角色且3费升2/3星获巨额攻速增伤，优先在7-8级围绕3费核心追三星。 |
| 环境 | 8577 | **战力飙升** | `medium` | `cost=2费+20; protect_scaling_starter_unit` | 开局获得每节点永久成长的2星2费角色，切勿轻易售卖或替换，优先围绕其羁绊连胜过渡。 |
| 环境 | 8576 | **战力提升** | `medium` | `cost=1费+20; protect_scaling_starter_unit` | 开局获得每节点永久成长的2星1费输出角色，锁定该输出位并优先追3星吃满成长收益。 |
| 环境 | 8567 | **人才下沉** | `high` | `cost=1费+15,2费+20,3费+20; shop_rolls_two_star_units` | 商店直接有概率刷出2星角色，大幅降低合成3星难度，中后期可提高刷店频率积极追3星。 |
| 环境 | 8553 | **人才引进** | `medium` | `cost=4费+25; protect_early_four_cost` | 开局即拥有1个4费角色，应保护该高费核心不被低分误卖并优先围绕其羁绊定阵。 |
| 策略 | 8545 | **超光速提拔** | `critical` | `cost=1费+45; combat_promotes_random_1cost_to_4star` | 战斗开始时随机将场上1个1费角色临时升至4星！务必上阵强力1费主C且尽量减少场上多余1费挂件以防稀释4星目标。 |
| 策略 | 8497 | **分批扩招** | `high` | `cost=4费+35; periodic_4cost_drops` | 分三批共送9个随机4费角色，留足备战席空位并直接转向4费主力为核心追二/三星。 |
| 策略 | 8495 | **中坚接力** | `high` | `cost=3费+30; node_grants_random_3cost` | 每进入新节点稳定送1个随机3费角色，既可围绕3费追星也可稳定折现补经济，每回合留1备战空位。 |
| 策略 | 8488 | **着眼当下** | `critical` | `next_buy_each_cost_becomes_2star_and_removed,avoid_buying_fodder_first` | 关键买牌约束：下一次购买的各费用(1-5费)角色直接升2星但随即从商店移除！切勿先买打工挂件浪费名额，且已被移除的卡不再强追3星。 |
| 策略 | 8477 | **价值投资·彩** | `high` | `cost=2费+35; guaranteed_recurring_unit_copies` | 锁定1个2星2费角色每节点持续送1星、补给后额外送2个，必保该2费C位直追3/4星，禁止提前售卖。 |
| 策略 | 8465 | **公司严选** | `high` | `cost=4费+35; plane_start_all_4cost_shop` | 现在及每位面开始开启全4费专属商店，进入新位面前预留12-16金币直接抓取核心4费。 |
| 策略 | 8446 | **万箭齐发** | `medium` | `scales_with_total_squad_stars` | 开局风箭数量等于小队总星数+8，适当偏向高人口铺场与全员提星放大开局爆发。 |
| 策略 | 8432 | **大扩招** | `high` | `cost=4费+40; four_cost_pivot_spike` | 金币折换大量4费角色+完美投影仪，立刻盘点高数量4费角色定阵主C冲刺3星4费。 |
| 策略 | 8416 | **星变** | `high` | `cost=1费+35; combat_promotes_random_1cost_to_3star` | 战斗开始随机将1个1费变为3星，场上聚焦配置强力1费输出并精简多余低价值1费避免随机歪掉。 |
| 策略 | 8410 | **星级压制** | `medium` | `prefer_higher_star_carries` | 攻击星级低于自身的敌人附带20%真伤，优先提升核心输出位星级而非铺1星高费。 |
| 策略 | 8408 | **市场活力** | `high` | `cost=1费+20,2费+25; shop_rolls_two_star_low_cost` | 商店随等级提升有概率直出2星1/2费，极大降低1/2费追3星成本并便于快速补2星稳血。 |
| 策略 | 8402 | **价值投资·金** | `high` | `cost=1费+35; guaranteed_recurring_unit_copies` | 锁定1个2星1费每节点持续送拷贝，保护该1费主C直到追出3/4星且无需额外花钱搜它。 |
| 策略 | 8400 | **孪生素数** | `high` | `exp_mult=1.15; first_buy_each_cost_grants_exp` | 首次购买1/2/3/4/5费各返2/3/5/7/11点经验（合计28经验）！即使非体系卡也应各买一张吃满首次买牌经验再原价/微损卖出。 |
| 策略 | 8423 | **四费晋升** | `high` | `cost=4费+35; next_4cost_buy_becomes_2star` | 下一次购买的4费角色立刻升2星！严禁随手买打工4费，务必等到目标阵容核心4费主C出现再出手。 |
| 策略 | 8354 | **新人报到** | `medium` | `cost=1费+15,2费+15; post_combat_grants_low_cost_unit` | 每战结束送1个1/2费角色，持续补强经济与低费对子追星。 |
| 策略 | 8343 | **基层贡献** | `high` | `target_lv=5; exp_mult=0.8; cost=1费+45` | 场上每个1费提供6%速度与4%减伤（3星1费提供3倍！），强力1费赌狗策略，前期压级追多个3星1费。 |
| 策略 | 8325 | **实习生培养计划** | `high` | `target_lv=5; exp_mult=0.85; cost=1费+35` | 共送3个实习生投影仪且1费强度+8%，明显导向1费主C追3星打法。 |
| 策略 | 8322 | **星星相印** | `high` | `cost=1费+20,2费+20,3费+20; three_star_craft_gold_rebate` | 每次合成3星角色返5金币并送1投影仪，鼓励在商店留对子追多三星滚雪球。 |
| 策略 | 8308 | **全员晋升** | `high` | `board_transformed_higher_cost,reevaluate_main_bond_and_items` | 场上所有角色永久随机升1费并送3拆装扳手，触发后立刻重算主羁绊、重排站位并用扳手重配核心装备。 |
| 策略 | 8302 | **市场干预** | `critical` | `target_lv=7; cost=3费+50; every_4th_refresh_all_3cost` | 下一次及每4次刷新必出全3费商店并送5次刷新！极强3费主C追三星引擎，卡好4次节奏留足金币买3费。 |
| 策略 | 8291 | **规模效应** | `high` | `cost=1费+20,2费+25,3费+20; eight_copies_grants_perfect_duplicator` | 首次凑齐8张同名卡立送【完美投影仪】，可集中追1个低中费到8张触发奖励（甚至留完美投影仪给5费追星）。 |
| 策略 | 8290 | **返利+** | `high` | `target_lv=9; exp_mult=1.35; cost=5费+40` | 每买3张5费返3金并送6金，相当于5费降价1金，强烈偏向速9九五至尊阵容。 |
| 策略 | 8289 | **返利** | `high` | `target_lv=9; exp_mult=1.3; cost=5费+35` | 每买3张5费返3金，利好速9后高频搜购高费五费卡。 |
| 策略 | 8271 | **高端人才投资** | `critical` | `target_lv=9; exp_mult=1.4; cost=5费+50` | 每节点+2经验且5费前后台强度与增伤各+15%！标准速9九五核心策略，全力保经济冲9人口。 |
| 策略 | 8260 | **三三三** | `critical` | `target_lv=7; cost=3费+45; chase_three_star_cost_tiers` | 3星/3费/穿戴3件装备各自叠加+10%速与+25%强度！围绕3费主C追3星并集中堆满3件套装备可吃满3重加成。 |
| 策略 | 8258 | **中产阶级** | `high` | `prefer_two_star_board_density,avoid_one_star_filler` | 场上每有1位2星角色全队+5%减伤与+15%强度，优先全员升2星铺场，尽量避免上阵1星白板挂件。 |

### 4.5 `board_and_positioning` — 站位/前后排人数/备战席与场上锁定约束（共 23 条）

_约束前后排人数或1号位站位、强制备战席留空/满席、对备战席最左/最右槽位施加突变或定价机制，或上场后永久锁死不可售卖。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8580 | **进化算法** | `high` | `combat_ov=disable_field_low_score_sell; field_units_stack_permanent_stats` | 每进入新节点场上全部角色永久叠加4%强度与2%减伤，应尽早定型核心阵容并禁止频繁低分换人。 |
| 策略 | 8492 | **大变活狸** | `medium` | `rightmost_tanuki_emblem_reroll,protect_tanuki_entity` | 最右侧3个狸狸重随星徽并送2本星徽秘典，注意把想洗星徽的狸狸摆在最右侧3格。 |
| 策略 | 8491 | **狸狸的早晨** | `high` | `protect_tanuki_entity,tanuki_emblem_army` | 获得7个每节点随机佩戴2个星徽的狸狸，注意备战与上阵槽位分配并围绕狸狸星徽动态调羁绊。 |
| 策略 | 8482 | **采购专员·彩** | `critical` | `leftmost_bench_role_driver,leftmost_bench_trigger_refreshes` | 硬站位约束：每5次刷新全店变为与【备战席最左侧1号位】同费用的角色！务必在最左侧备战格锁定放置目标费用（如4/5费或主C费用）并禁止误卖。 |
| 策略 | 8455 | **被动收入** | `critical` | `leftmost_bench_role_driver,protect_leftmost_bench_slot` | 硬站位约束：每进入新节点获得等同于【备战席最左侧角色费用】的经验！务必将最高费（4/5费）卡常驻在备战席最左格并锁定禁卖。 |
| 策略 | 8448 | **三五成群** | `critical` | `min_backline_units,backline_threshold_tiers` | 硬布阵约束：后台达到3/5名角色时全队+5%/30%速与+15%/65%强度！优先调整前后台比例凑满至少3名（中后期必凑5名）后台角色。 |
| 策略 | 8447 | **后勤超响应** | `high` | `backline_star_scaling,prefer_backline_investment` | 后台强度提升=后台总星数×12%，优先铺满后台角色并提升后台单位星级。 |
| 策略 | 8428 | **人才济济** | `critical` | `min_bench_count_target,avoid_bench_eviction_above_floor` | 硬备战席约束：节点开始时备战席>=8名角色获+3经验！非必要禁止清理备战席，宁可用1费卡填满至8格吃满经验。 |
| 策略 | 8427 | **人才空洞** | `critical` | `max_bench_count_target,trim_bench_before_transition` | 硬备战席约束：节点开始时备战席<=4名角色获+3经验！每回合进战前及时清理多余打工牌，将备战席严格压在4人以内。 |
| 策略 | 8413 | **采购专员·金** | `critical` | `leftmost_bench_role_driver,leftmost_bench_trigger_refreshes` | 硬站位约束：每7次刷新全店变为与【备战席最左侧角色】同费用的角色！最左格必须锁定放置目标核心费用卡。 |
| 策略 | 8398 | **扩张的代价** | `critical` | `exp_mult=1.15; team_size_bonus` | 团队规模上限直接+2但战败掉血翻倍！必须立刻上满新增的2个出战人口并拉高战力避免吃双倍掉血。 |
| 策略 | 8397 | **乱成一锅粥+** | `critical` | `leftmost_bench_mutate_slots,keep_preserved_units_right_bench` | 硬槽位约束：每节点备战席最左侧6格会随机变为同费角色！要保留的体系卡务必放到最右侧备战格，不需要的高费卡可放左侧6格白嫖变卡。 |
| 策略 | 8396 | **乱成一锅粥** | `critical` | `leftmost_bench_mutate_slots,keep_preserved_units_right_bench` | 硬槽位约束：每节点备战席最左侧6格随机变为同费角色！保留卡移至最右侧，打工高费卡置入左6格白嫖转换。 |
| 策略 | 8340 | **应援团** | `high` | `min_backline_units` | 硬布阵阈值：后排至少4名角色时全队速度+15%，排兵布阵优先满足后排>=4人。 |
| 策略 | 8314 | **气氛组+** | `medium` | `zero_damage_units_grant_exp` | 战斗结算每2名0伤害角色+1经验，中前期上阵纯辅助/奶盾后台角色可顺带白嫖经验。 |
| 策略 | 8313 | **气氛组** | `medium` | `zero_damage_units_grant_exp` | 战斗结算每2名0伤害角色+1经验，利好携带纯功能辅助位过渡。 |
| 策略 | 8301 | **公司人才流动** | `critical` | `rightmost_bench_mutate_slots,keep_preserved_units_left_bench` | 硬槽位约束：每节点备战席最右侧3格随机变为同费角色！保留卡务必放在左侧备战格，不需要的同费卡塞到最右3格免费转化。 |
| 策略 | 8299 | **节省工位** | `critical` | `max_bench_count_target,bench_cap_nodes` | 硬备战席上限：未来3节点仅剩3个备战席位置！暂停囤积多路对子，只保留最核心的1-3张关键牌。 |
| 策略 | 8286 | **全队的希望** | `high` | `front_slot_1_carry_boost` | 硬站位偏好：前台1号位角色+15%增伤与+15%生命，务必把核心前排主C或主坦置于前台1号位。 |
| 策略 | 8270 | **终身雇佣** | `critical` | `combat_ov=disable_actions,disable_field_low_score_sell; field_lock_permanent` | 极端硬约束：角色参战后永久锁死在场，无法下场或售卖！严禁触发场上低分售卖/替换动作，上阵任何角色前必须慎重选定终局可用体系卡。 |
| 策略 | 8268 | **星魂升华** | `high` | `front_row_eidolon_plus_1,prefer_carry_in_front_row` | 前台角色星魂全部+1阶，可前后排通用的核心输出/关键质变星魂角色优先安排在前台。 |
| 策略 | 8262 | **绕口令** | `high` | `slot_1_front_back_strength_share` | 前台1号位与后台1号位互享30%前后台强度，务必将最高面板前台C与后台C分别放在前后排1号位。 |
| 策略 | 8255 | **人海战术** | `high` | `exp_mult=1.2; bond=召唤+25; min_total_entities_on_board` | 在场角色+忆灵之和>8时全队额外+25%强度，优先拉高人口或搭配【召唤】忆灵体系轻松跨越8单位门槛。 |

### 4.6 `equipment_and_emblem` — 装备合成/散件/拆装与补给机制（共 32 条）

_改变装备合成与穿戴约束（如2件相同进阶合特权、恰好2件送第3件、3件变特权、物品栏每回合随机化、空仓拿经验、售卖拆装、避免重复装备等）。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8572 | **蓝钻贵族** | `medium` | `starting_diamond` | 开局拥有蓝钻与简易武装箱，补给阶段优先合成高价值星徽或钻类特权装。 |
| 环境 | 8571 | **红钻贵族** | `medium` | `starting_diamond` | 开局拥有红钻与简易武装箱，补给与合成优先冲刺财富宝钻（+1人口）或核心钻装。 |
| 环境 | 8562 | **粗星佩佩** | `high` | `protect_peppy_entity,periodic_emblem_drops` | 3星徽佩佩且周期性掉落星徽到物品栏，务必保留物品栏空位、及时给主力穿戴星徽并动态拓展高阶羁绊。 |
| 环境 | 8555 | **人身意外险** | `medium` | `extra_supply_before_boss` | 所有首领节点前额外增加补给阶段，整局装备与角色补给充足，可更注重合成核心神装。 |
| 环境 | 8554 | **过剩经费** | `high` | `supply_units_carry_two_items,high_equipment_density` | 补给阶段角色携带两件装备，选秀/补给应大幅提高装备配方优先级，快速做出多套满装。 |
| 策略 | 8536 | **融合召唤** | `critical` | `prefer_duplicate_advanced_items,same_pair_fuses_to_privilege` | 核心配装改写：同一角色穿戴2件相同进阶装备直接融合为特权装备！故意合成成对相同进阶装并集中给主C穿戴触发融合。 |
| 策略 | 8535 | **脱颖而出** | `high` | `prefer_full_3_item_carries` | 穿戴满3件装备的角色进战时随机1件升级为特权装备！务必集中资源先给核心堆满3件套，切忌分散各装1-2件。 |
| 策略 | 8534 | **分解万物** | `critical` | `all_advanced_items_become_decomposer,ignore_specific_advanced_recipes` | 所有进阶装备全部转化为【物质分解液】（真伤+减伤），合成任意进阶装即生效，优先给高频多段/群攻核心堆满分解液。 |
| 策略 | 8533 | **全都要·彩** | `high` | `supply_grants_all_unpicked,keep_bench_slots_before_supply` | 补给阶段选项-2但选中后额外获得所有未选角色与装备，进补给前留足备战与物品栏空位，优先考虑剩余全包收益。 |
| 策略 | 8530 | **独家代言** | `high` | `endorsed_components_upgrade_to_full_item` | 获得指定进阶装备的任一散件时直接升级为完整进阶装备！补给与武装箱疯狂抓取对应散件可1件顶2件批量量产神装。 |
| 策略 | 8529 | **入职礼包** | `critical` | `equip_exactly_two_items,max_two_item_beneficiaries` | 关键配装改写：至多4名恰好携带2件装备的角色进战自动白嫖第3件推荐进阶装！切勿过早给主力塞满3件，优先把4个主力各配2件装。 |
| 策略 | 8527 | **终身学习** | `high` | `plane_start_emblem_tome` | 现在及每位面开始送【星徽秘典】，可大胆规划高人口顶配大羁绊。 |
| 策略 | 8524 | **公司军火更新·彩** | `high` | `inventory_items_reroll_each_node,equip_wanted_items_before_transition` | 每进入新节点物品栏内装备随机变为同品质其他装备！想要的装备务必当回合立刻穿到角色身上锁定，不想要的留物品栏白嫖重铸。 |
| 策略 | 8522 | **客制化服务** | `high` | `thief_gloves_rolls_recommended` | 【随便骰子】必定随出角色推荐装备列表中的神装，立刻将幸运星与随便骰子提升至最高合成优先级。 |
| 策略 | 8490 | **龙虎兄弟狸** | `critical` | `protect_tanuki_entity,match_tanuki_items_for_gold` | 狸小龙与狸小虎穿【随便骰子】，每节点我方角色每有1件同名装备+4金（我方穿随便骰子必配对），优先合成随便骰子并对齐其装备刷金。 |
| 策略 | 8470 | **临时工合约** | `critical` | `consume_duplicators_immediately,temp_duplicators_count` | 紧急单回合约束：获得的8个员工投影仪在进入下个节点时会全部消失！必须在当前整备阶段立刻用光全部8个投影仪追出高星核心。 |
| 策略 | 8436 | **全都要·金** | `high` | `supply_grants_all_unpicked,keep_bench_slots_before_supply` | 下2个补给阶段额外获得全部未选角色及装备，补给前务必留足备战席与物品栏空间。 |
| 策略 | 8425 | **空仓+** | `critical` | `keep_item_bar_empty,empty_item_bar_exp_reward` | 硬物品栏约束：进入新节点时物品栏与备战席无非消耗品装备即+2经验！每回合进战前务必将所有散件/成装全部穿到场上角色身上。 |
| 策略 | 8424 | **空仓** | `critical` | `keep_item_bar_empty,empty_item_bar_exp_reward` | 硬物品栏约束：每节点清光物品栏非消耗品装备即稳定+2经验，严禁囤积散件在物品栏过回合。 |
| 策略 | 8385 | **升级锅炉** | `high` | `reforge_simple_to_advanced` | 重铸规则改写：对简易装备使用冶金炉直接变成随机进阶装备！务必把2个冶金炉优先砸在单件简易散件上赚取双倍装备价值。 |
| 策略 | 8384 | **回收计划+** | `critical` | `disassemble_on_sell` | 售卖机制改写：出售角色时会将进阶装备拆回简易散件！既可用于重拆不合用的进阶装重做神装，也需注意不要误卖已成型的神装打工仔。 |
| 策略 | 8383 | **回收计划** | `critical` | `disassemble_on_sell` | 出售角色时将进阶装备拆分成简易散件，可主动通过买打工仔穿装再售卖的方式拆装重铸核心神装。 |
| 策略 | 8382 | **公司军火更新·金** | `high` | `inventory_items_reroll_each_node,equip_wanted_items_before_transition` | 每进入新节点物品栏装备同品质随机变化，想要保留的装备当回合穿戴锁定，不合用的散件留包内免费洗牌。 |
| 策略 | 8337 | **全都要·银** | `medium` | `supply_grants_all_unpicked,keep_bench_slots_before_supply` | 下1个补给阶段额外获得全部未选角色与装备，补给前留空备战格与物品栏。 |
| 策略 | 8333 | **自由市场** | `high` | `simple_items_become_selectable_boxes` | 所有随机简易装备全部改为自选【简易武装箱】，可按主C最优推荐表精准定向合成全套毕业神装。 |
| 策略 | 8328 | **公司军火更新·银** | `high` | `inventory_items_reroll_each_node,equip_wanted_items_before_transition` | 每节点物品栏装备同品质随机洗牌，有用装备当回合穿戴锁定，废件留包内重随。 |
| 策略 | 8298 | **武力刷新** | `high` | `craft_item_grants_refreshes,slam_items_early` | 每次合成装备赠送2次免费刷新，切勿长期囤散件，尽早合成可用进阶装换取大量免费D牌次数。 |
| 策略 | 8284 | **打捞人才库+** | `medium` | `extra_supply_drop_after_pick,keep_bench_slots_before_supply` | 每次补给后随机再送1个未选角色及装备，补给前保留至少1个备战席空位。 |
| 策略 | 8283 | **打捞人才库** | `medium` | `extra_supply_drop_after_pick,keep_bench_slots_before_supply` | 每次补给后额外获赠1个未选角色及装备，补给前保留备战空位。 |
| 策略 | 8267 | **钻石恒永久** | `high` | `diamond_item_stacking_carry` | 携带钻石或钻类合成装的角色每节点永久+3%增伤，务必把红钻/钻装尽早给终局主C穿戴并保护该主C不被替换。 |
| 策略 | 8264 | **OOTD·金** | `high` | `avoid_duplicate_items,unique_item_count_scaling` | 防重装约束：小队每穿戴1件【不同】的装备全队+3%生命与+6%强度！合成装备时尽量避开重复成品，最大化装备种类数。 |
| 策略 | 8244 | **好运来** | `critical` | `advanced_items_become_lucky_tokens` | 合成与获得进阶装备全部改为获得【好运令牌】，彻底改变传统进阶装合成路线，需及时使用好运令牌转化战力。 |

### 4.7 `special_economy_or_streak` — 连胜连败/完胜无伤/遭遇节点与特殊节奏（共 21 条）

_放大连胜/完胜/无伤/剩余行动值收益、改写遭遇节点难度与双倍奖励、提供免死翻盘保底或改变奖励节点扑满节奏。_

| 类型 | content_id | 官方名称 | 级别 | 关键覆写/偏置/标志位 | 运营决策摘要 |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 环境 | 8583 | **提前登场** | `medium` | `protagonist_halo_nodes` | 主角光环选择提前至1-6和2-4，需在1-5前尽早确定核心主C方向以匹配光环。 |
| 环境 | 8575 | **银·金·彩** | `medium` | `strategy_modal_fixed_tiers,extra_strategy_refreshes` | 固定策略选择左银中金右彩且刷新+2，策略三选一优先评估右侧棱彩位并善用额外刷新。 |
| 环境 | 8574 | **命运礼物** | `high` | `exp_mult=1.15; perfect_win_accelerates_countdown` | 惊喜盒12节点倒计时，战斗完胜额外-1倒计时；前期拉战力追求完胜提早开盒拿高额资源。 |
| 环境 | 8573 | **英雄登场** | `high` | `exp_mult=1.15; locked_bench_five_cost` | 备战席锁定1个2星5费（19节点解锁，完胜-1），禁止误卖且前中期应尽量保完胜提早解锁5费大核。 |
| 环境 | 8565 | **经济严重过热** | `high` | `exp_mult=1.1; reward_nodes_are_super_trotters` | 所有奖励节点变为逃跑极快的超级次元扑满，切忌空城摆烂，奖励节点前必须拉满爆发输出与前排装。 |
| 环境 | 8563 | **战争边疆** | `high` | `plane3_all_encounters,safe_hp_floor_min` | 第三位面全部战斗变为可自选难度的遭遇节点，中后期需保留充足血量与战力按自身强度阶梯挑遭遇难度。 |
| 环境 | 8558 | **深井角斗场** | `critical` | `gold_floor=20; exp_mult=1.25; five_winstreak_grants_crown` | 首次5连胜即奖励【财富宝钻】（+1人口），开局务必果断升人口合装备保5连胜，切勿贪50金断连胜。 |
| 环境 | 8557 | **经济过热** | `medium` | `reward_nodes_are_trotters,prioritize_burst_dps_for_reward_nodes` | 全部奖励节点变为次元扑满，奖励节点前保持合理输出战力以击杀全部扑满拿满战利品。 |
| 策略 | 8528 | **佩佩客串** | `high` | `exp_mult=1.15; perfect_win_grants_advanced_items_for_5_nodes` | 未来5节点每完美通关1战佩佩即多带1件进阶装离开时全留给你！立刻拉强即时战力冲刺连续完胜赚满装备。 |
| 策略 | 8479 | **藏一手** | `critical` | `cheat_death_available,safe_hp_floor_delta` | 拥有1次免死并回血40+送30经验+80金币的史诗翻盘保底！可大胆压低安全血线贪经济冲高位面大核。 |
| 策略 | 8475 | **伟大征服** | `critical` | `gold_floor=20; exp_mult=1.25; winstreak_gold_mult` | 连胜奖励翻至3倍但敌人随连胜变强，务必持续升级人口、即时合装保持碾压战力滚动3倍连胜暴利。 |
| 策略 | 8471 | **武装突入** | `high` | `encounter_reward_mult,prefer_higher_encounter_difficulty` | 遭遇节点奖励翻倍，战力达标时在遭遇选择界面优先挑战高收益难度阶梯。 |
| 策略 | 8430 | **成本控制** | `medium` | `fast_clear_heals_hp,safe_hp_floor_delta` | 战斗每剩10行动值回1血（最多8血），保持高爆发清场可获得稳定续航。 |
| 策略 | 8429 | **剩余价值** | `medium` | `fast_clear_grants_gold_cap,winstreak_priority` | 战斗每剩30行动值+1金币（最多4金），前期适度压战力打速胜可每回合稳定印钞。 |
| 策略 | 8417 | **嘴硬** | `high` | `winstreak_preserved_on_loss,loss_extra_hp_damage` | 战败额外多扣5血但保留原连胜数，经济不断档但容错下降，需提高安全血线防连续失误暴毙。 |
| 策略 | 8321 | **免费升舱** | `high` | `encounter_reward_tier_plus,prefer_higher_encounter_difficulty` | 遭遇奖励全面提高1档（遭遇4也有额外奖励），遭遇节点性价比飙升，战力充足时积极选高档遭遇。 |
| 策略 | 8320 | **二极管** | `high` | `encounter_only_min_or_max` | 遭遇节点仅剩最低与最高两档难度，需严格依据当前战力与血量做两极风险决策。 |
| 策略 | 8318 | **招财狗** | `medium` | `protect_peppy_entity,lossless_win_grants_gold_per_peppy` | 保护佩佩并力争无掉血胜利以每回合稳定收租，若拥有多个佩佩收益倍增。 |
| 策略 | 8310 | **无伤通关** | `medium` | `bond=守护+15,治疗+15; no_death_win_grants_gold` | 全员存活通关每场+1金币，适当提高前排护盾/治疗角色优先级保证零阵亡。 |
| 策略 | 8294 | **以战养战** | `high` | `encounter_grants_armament_box,prefer_higher_encounter_difficulty` | 遭遇战后额外获赠【简易武装箱】，显著提升遭遇节点装备收益。 |
| 策略 | 8285 | **胜利，还是胜利** | `high` | `gold_floor=20; exp_mult=1.2; instant_winstreak` | 直接空降4连胜起点，当回合必须拉强即时战力守住高连胜利息流。 |
