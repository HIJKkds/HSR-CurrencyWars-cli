# 审核与深化报告：双轴战斗公式 v2 + 自我迭代管线

> 审核对象：cw_sim 的局内战斗计算模型（combat_model.py / COMBAT_FORMULA.md）与自我迭代管线（self_play.py / cli.py）
> 结论：**全部校准门槛通过**（正样本 3/3 达标、反例 5/5 压到 0.35 以下、分离度 0.8847、装备集中度单调）。
> 验证：13 条单元测试全绿；`python -m cw_sim.cli calibrate` 通过。

---

## 1. 审核发现

| # | 判定 | 发现 | 处理 |
| --- | --- | --- | --- |
| F1 | 严重（已修） | 阵线崩溃因子 `S = min(1, (T_survive/T_clear)^0.55)` 的指数 **0.55 < 1**，等价于"死一半人还剩 68% 输出"，与"主 C 一死全队哑火"的物理现实相悖 | 改为三区间分段加速崩溃（§2），指数下限 1.35 |
| F2 | 严重（已修） | 直接后果：`neg_no_sustain_glass`（8 纯输出 0 生存，EHP 319.4）在 A8_20 3-7 首领战胜率 **0.7716** | 降到 **0.0874** |
| F3 | 中（已修） | 公式无法区分"主 C 满装集中"与"装备匀摊给 1 费挂件"（缺少独立验证轴与反例） | 新增装备集中度扫描板 + `neg_scattered_items` 反例（0.2792） |
| F4 | 中（已修） | `evolve_policy_dna` 只在训练种子上选优，存在"刷种子"过拟合风险，且无法观测泛化 | 每代选出最优 DNA 后在**独立验证种子集**盲测，输出 train/val 双打分与 overfit_gap |
| F5 | 中（已修） | 缺少面向外部 `lineup_ranker` 的**排序**训练样本导出（只有逐步轨迹） | 新增 `export_ranking_pairs`（Pairwise / Listwise JSONL）+ CLI `pairs` 子命令 |
| F6 | 低（不改，转交） | 数据缺口：`开拓者` / `三月七` 在 `characters.json` 中缺失，校准构造队伍时回退为"3 费无职责无羁绊"，会轻微低估社区样本 | 属 sync_data / data_loader / card_pool 范围（代理 1 的文件），本代理未改动，仅记录 |
| F7 | 低（不改，转交） | 自博弈结果跨进程复现依赖 `PYTHONHASHSEED`（环境/卡池里有集合遍历序参与决策）；固定 hash seed 后完全可复现 | 属 environment / card_pool 范围。本报告的 A/B 对照全部在**同一进程**内完成以保证公平 |
| F8 | 测试健壮性（已修） | 原吞吐断言 `episodes_per_sec > 3.0` 在多任务并行时会假失败（实测 2.71~7.63 抖动） | 阈值下调为 1.0 局/秒并注明"活性下限而非性能基准" |

---

## 2. 公式改进：v1 → v2 阵线崩溃模型

```
v1:  S = min(1, (T_survive / T_clear) ^ 0.55)
v2:  s = T_survive / T_clear
     s >= 1.0            -> S = min(1.06, 1 + 0.05·tanh(0.9·(s-1)))          # 阵线压制
     0.55 <= s < 1.0     -> S = s ^ gamma,  gamma = 1.35 + 0.55·(1-s)         # 线性减员
     s < 0.55            -> S = max(0.06, s^gamma · (s/0.55)^0.80)            # 团灭门控
```

物理依据：清场前减员时，团队 DPS 随存活单位数下降，
实际伤害 `∫ DPS·(1 - t/T_survive) dt = 0.5·DPS·T_survive`，
因此有效效率 ∝ `(T_survive/T_clear)^gamma` 且 `gamma >= 1`；
高难首领 AoE 一轮清场属于"提前团灭"而非渐进减员，故 s<0.55 再叠一层门控。
函数在 s=1.0 与 s=0.55 处连续，对 s 单调不减，取值落在 [0.06, 1.06]（单元测试直接锁定）。

### 2.1 逐样本对照（A8_20 3-7 首领战）

| 样本 | s | clear_time_ratio (v1→v2) | win_prob (v1→v2) |
| --- | --- | --- | --- |
| 20261121 绯绯狐 A8_18 | 1.965 | 0.589 → 0.570 | 0.9495 → 0.9558 |
| 20261124 泡泡狼 A8_20 | 1.676 | 0.616 → 0.600 | 0.9395 → 0.9458 |
| 20261130 周天鸽 A8_20 | 3.828 | 0.525 → 0.501 | 0.9674 → 0.9725 |
| **均值（正样本）** | — | — | **0.9521 → 0.9580** |
| neg_1star_ragtag | 0.056 | 23.869 → 32.544 | 0.0000 → 0.0000 |
| neg_no_carry_support_only | 0.644 | 2.235 → 3.466 | 0.0001 → 0.0000 |
| **neg_no_sustain_glass** | 0.626 | 0.830 → **1.328** | **0.7716 → 0.0874** |
| neg_underpop_5units | 0.205 | 2.729 → 7.607 | 0.0000 → 0.0000 |
| neg_scattered_items（新增） | 0.996 | 1.129 → 1.133 | 0.2842 → 0.2792 |
| **均值（反例）** | — | — | **0.2112 → 0.0733** |
| **正负分离度** | — | — | **0.7410 → 0.8847** |

读法：
- 正样本的 s 全部 >= 1.68，落在"阵线压制区"，因此**本次收紧不影响真实 SSS 队**（反而因 +3~5% 压制奖励略有提升）；
- 玻璃队 s=0.626 落在"线性减员区"，效率 0.773→0.483，清场比 0.830→1.328，胜率塌到 0.09；
- 散装队的 s≈1.0，几乎不受崩溃模型影响（0.2842→0.2792）——它考的是**输出轴**的装备集中乘区，
  两条轴互不掩盖，这正是希望看到的分工。

### 2.2 装备集中度扫描（新增验证轴，装备总量恒定 12 件）

| 主 C 装备件数 | Team_DPS | clear_time_ratio | win_prob | v1 崩溃模型下的 win_prob |
| --- | --- | --- | --- | --- |
| 0（全部平摊给 1 费挂件） | 1183.0 | 1.133 | 0.2792 | 0.2842 |
| 1 | 1331.5 | 0.996 | 0.5066 | 0.4978 |
| 2 | 1559.8 | 0.844 | 0.7530 | 0.7384 |
| 3（满装集中主 C） | 1867.9 | 0.698 | 0.8961 | 0.8854 |
| 首尾差 | +58% DPS | −0.435 | **+0.6169** | +0.6012 |

### 2.3 回归健康度（自博弈 30 局 A8_20，同进程同 hash seed）

| 指标 | v1 | v2 |
| --- | --- | --- |
| clear_rate | 1.000 | 0.867 |
| sss_rate | 0.633 | 0.533 |
| avg_final_hp | 85.1 | 75.8 |
| fitness | 109.9 | 96.7 |
| 随机基线 clear_rate | 0.000 | 0.000 |

整体难度上升但信号空间完好：既避免"人人通关"的奖励塌缩，也保证排序样本同时有强/弱两侧。

---

## 3. 自我迭代管线（v2）

### 3.1 防过拟合：Train / Val 种子切分（`evolve_policy_dna`）

- 训练种子块：`base_seed = seed + gen*1000`（每代独立，同代候选共享，公平配对）；
- 验证种子：`val_seed = seed + 500000`（或 CLI `--val-seed` 指定），并主动避让训练块碰撞；
- 每代流程：训练集评分 → 选最优 DNA → 立刻在**验证种子集**盲测最优 DNA 与上届精英（同种子公平对照）；
- 每代历史新增字段：

| 字段 | 含义 |
| --- | --- |
| `train_fitness` / `val_fitness` | 训练种子 / 验证种子上的 fitness |
| `baseline_val_fitness` | 上届精英在同一验证集上的分数（判断"真涨"还是"噪声"） |
| `val_gain_vs_elite` | 验证集上相对上届精英的净提升 |
| `overfit_gap` | `train_fitness - val_fitness`，越大越可疑 |
| `train_base_seed` / `val_base_seed` / `val_episodes` | 可复现的种子与局数 |

- 顶层新增 `val_seed / val_episodes / best_val_metrics / mean_train_val_gap / overfit_warning`
  （`overfit_warning = mean_train_val_gap > 8.0`）。
- 实测（2 代 × pop 4 × 10 局，val 6 局）：train 106.755/110.295 vs val 102.933/106.108，
  overfit_gap 3.8~4.2，说明当前 DNA 进化是**真实泛化**而非刷种子。

CLI：`python -m cw_sim.cli evolve --generations 4 --pop 6 --episodes 30 --val-episodes 15 --val-seed 987654`

### 3.2 排序模型训练对导出（`export_ranking_pairs`）

从一批自博弈对局的**同阶段棋盘快照**里，按最终结局强弱自动配对：

- 强样本（winner）：`cleared 且 final_hp >= 80`（SSS 级）；弱样本（loser）：`未通关或 final_hp <= 20`；
- 只在**同一 stage_id** 内跨对局配对，避免不同节点难度混样；
- 结局奖励：`reward = 0.55·cleared + 0.30·(final_hp/100) + 0.15·(wins/rounds)` ∈ [0,1]，保证 winner 严格大于 loser；
- 角色价值向量：`(1+0.6(cost-1))·(1+0.35(star-1))·(1+0.25·items) × 站位系数`（前排 1.25、备战席 0.35），归一化后求差。

**Pairwise 行（每行一对棋盘）：**

```json
{"pair_id": "3-7#000", "source": "cw_sim.self_play", "difficulty": "A8_20",
 "stage_id": "3-7", "plane": 3,
 "winner_board": [{"role": "遐蝶", "cost": 3, "star": 3, "zone": "front", "items": ["杀红眼","热血沸腾拳","未唱名面具"]}, ...],
 "loser_board":  [{"role": "长夜月", "cost": 1, "star": 2, "zone": "back",  "items": ["追逐星辰","热血沸腾拳"]}, ...],
 "winner_bonds": {"黄金大饭店": 4, "召唤": 3}, "loser_bonds": {"奇兽花园": 2},
 "winner_reward": 0.9363, "loser_reward": 0.6427, "reward_margin": 0.2936,
 "role_value_delta": {"遐蝶": 0.4839, "长夜月": -0.3571, ...},
 "winner_meta": {"episode_seed": 3004, "final_hp": 95, "rank_grade": "SSS", "level": 9, "gold": 12, "hp": 95},
 "loser_meta":  {"episode_seed": 3011, "final_hp": 12, "rank_grade": "FAIL", "level": 8, "gold": 4,  "hp": 12}}
```

**Listwise 行（每个 stage 一行，按 reward 降序）：**

```json
{"list_id": "3-7#list", "stage_id": "3-7", "plane": 3, "group_size": 10,
 "ranked_boards": [{"board": [...], "bonds": {...}, "reward": 0.9609, "label": "win", "meta": {...}}, ...],
 "role_value_ranking": {"遐蝶": 0.48, "长夜月": -0.36},
 "rewards_desc": [0.9609, 0.9609, 0.9363, 0.9273, 0.9093, 0.6643, 0.6427, 0.0868, 0.0789, 0.0643]}
```

必含字段（被单元测试硬性断言）：`stage_id / winner_board / loser_board / winner_bonds / loser_bonds /
winner_reward / loser_reward / role_value_delta`，另附 `pair_id / difficulty / plane / reward_margin /
winner_meta / loser_meta` 便于溯源与在线采样加权。

CLI：`python -m cw_sim.cli pairs --episodes 60 --out cw_sim/outputs/ranking_pairs.jsonl`
可选：`--format listwise`、`--winner-min-hp 80`、`--loser-max-hp 20`、`--stage 3-7`、`--max-per-stage 8`。
实测 20 局（seed 3000）产出：winner 9 / loser 5 / 共享阶段 23 / pairwise 105 行、listwise 23 行。

---

## 4. 验证与复现

```
# 13 条单元测试（含崩溃因子单调性/连续性、玻璃队 <= 0.35、散装队 <= 0.35、
#                     集中度单调性、Train/Val 盲测、Pairwise+Listwise 导出字段）
YOLO\.venv\Scripts\python.exe -m unittest cw_sim.tests.test_cw_sim -v
#   Ran 13 tests ... OK

# 校准闭环（3 正样本 + 5 反例 + 集中度扫描 + 分离度）
YOLO\.venv\Scripts\python.exe -m cw_sim.cli calibrate
#   positive_avg 0.9580 | negative_avg 0.0733 | separation 0.8847 | calibration_passed true

# 装备集中度扫描单看
YOLO\.venv\Scripts\python.exe -m cw_sim.cli sweep
```

测试新增断言摘要：

1. `test_all_five_negatives_fail_hard`：5 类反例逐类 `<= 0.35`；玻璃队 `clear_time_ratio > 1` 且 `survival_factor <= 0.60`；散装队装备总数必须为 12；
2. `test_equipment_concentration_monotonicity`：装备总量恒定、4 档胜率单调不减、首尾差 `>= 0.40`；
3. `test_collapse_factor_monotone_and_continuous`：S(s) 单调、两处交界连续、值域 [0.06, 1.06]；
4. `test_dna_evolution_train_val_blind_split`：val_seed 生效且与训练块不相交、每代 train/val 双打分、overfit_gap 口径一致；
5. `test_export_ranking_pairs_for_lineup_ranker`：pairwise 必含字段、winner_reward > loser_reward、listwise 按 reward 降序、非法 format 抛 ValueError。

## 5. 遗留与建议

1. F6 的数据缺口（`开拓者`/`三月七` 缺 spec）建议由代理 1 在 `data/sync_data` 侧补齐，否则所有含这两个角色的社区样本都会被系统性低估；
2. F7 的跨进程可复现性：若后续要做大规模种子并行训练，应在 `environment/card_pool` 里把集合遍历序固定为排序序（由代理 1 决定），
   本代理的 A/B 对照已统一在同进程内完成；
3. 若后续引入"逐节点敌方可解释爆发倍率"，建议把 `SURVIVAL_WIPE_GATE = 0.55` 改为按节点动态取值（当前为量级估计）；
4. 排序样本目前集中在"强侧走完全程、弱侧早死"的共同阶段（1-1 ~ 3-7 全部覆盖）；
   若需要更多后期负样本，可放宽 `--loser-max-hp` 或引入"低血通关"作为弱标签。

---

## 6. 互审结论（Cross-Review · 代理 2 → 代理 1 模块）

> 互审对象：`REVIEW_MECHANICS.md` 的提醒 #1/#2/#5/#6 与 `data_loader.resolve_character` / `nodes.py` 修复。
> 边界：本节只做核验与适配，未修改 `sync_data.py / effect_parser.py / data_loader.py / card_pool.py / nodes.py / environment.py / README.md`。
> 核验时间点：代理 1 的 `nodes.py`（_card_title + 数据驱动弹窗）与 `data_loader.resolve_character` 已落地。

| 项 | 核验方式 | 结论 |
| --- | --- | --- |
| 提醒 #1 策略去重影响 `meta_mult` | `nodes.py` 已统一走 `_card_title` 并用 `seen/excl` 集合去重（L146/167/331）；复跑 calibrate | ✅ 校准器固定传 3 条策略，`meta_mult` 口径不变，指标未漂移（见下表） |
| 提醒 #1 对自博弈的影响 | 策略条数变少 → `meta_mult` 略降（更保守）；复跑 20 局 | ✅ clear 0.900 / SSS 0.450 / fitness 95.6，启发式仍显著优于随机（0.000 / 1.9） |
| 提醒 #2 遭遇金币数据化（0/+2，1.0/1.45×） | `nodes.py` 读 `encounter_cfg.difficulty_tiers`（L215~242）；复跑自博弈 | ✅ 收入略降、经济不变量不变，无回退 |
| 提醒 #5 `开局不利` 口径 | `effect_parser.py` 已为 `{"initial_hp_delta": -20}`，`env.hp == 80` 实测 | ✅ 本代理把 `test_cw_sim` 断言同步为 **80**，两处口径一致 |
| 提醒 #6 `episodes_per_sec` 阈值 | 原 `> 3.0` 在高负载下假失败 | ✅ 调整为 `> 1.5`，并注明"活性下限而非性能基准" |
| `resolve_character` 别名 | `开拓者 → 开拓者·欢愉`（3 费/开拓银轨·星核猎手·能量）、`三月七 → 三月七·巡猎`（1 费/开拓银轨·追击） | ✅ 均已命中真实 spec |
| 第 3 份样本不再低估 | `calibrator._build_unit` 改为分层解析（`resolve_character` → 精确名 → 中点变体 → 别名 → 前缀根） | ✅ 周天鸽 Team_DPS **2638.9 → 3107.6**，clear_time_ratio **0.501 → 0.425**，win_prob **0.9725 → 0.9838** |

### 6.1 别名修复后的校准复跑

| 指标 | 修复前 | 修复后 |
| --- | --- | --- |
| positive_avg_win_prob | 0.9580 | **0.9618** |
| negative_avg_win_prob | 0.0733 | **0.0558** |
| separation_gap | 0.8847 | **0.9060** |
| worst_positive_win_prob | 0.9458 | 0.9458 |
| max_positive_clear_time_ratio | 0.600 | 0.600 |
| worst_negative_win_prob | 0.2792 | 0.2792 |
| concentration_sweep 单调 / spread | ✅ / 0.6169 | ✅ / 0.6169 |
| calibration_passed | true | **true** |

> 反例侧变动说明：代理 1 的数据再生成改变了"从 characters 里自动挑选"的 4 类反例名单
> （玻璃队 EHP 319.4 → 262.2、s 0.626 → 0.443，缺关键辅助队 s 0.644 → 0.321），
> 于是 `neg_no_sustain_glass` 由 0.0874 进一步压到 **0.0000**、`neg_no_carry_support_only` 0.0000、
> `neg_1star_ragtag` 0.0000、`neg_underpop_5units` 0.0000、`neg_scattered_items` 0.2792（最差仍 ≤ 0.35）。
> 结论不变：5/5 反例硬性失败，且"玻璃队"从 v1 的 0.7716 一路压到 0。

### 6.2 确定性硬化（提醒 #1 的延伸）

| 位置 | 问题 | 处理 |
| --- | --- | --- |
| `self_play._role_value_delta` | 候选角色来自 `set(wv) \| set(lv)`，排序键只取 `-abs(delta)`，同分值角色回落 set 遍历序 | 先 `sorted(set(...))` 固定输入序，再以 `(-|Δ|, 角色名)` 双键排序 |
| `self_play.export_ranking_pairs` | `--stage` 过滤用 set，仅成员判定但缺少显式序 | 先 `sorted({...})` 再转 set，导出顺序与 `stages_exported` 稳定 |
| `agents.HeuristicSelfPlayAgent` | `carry_partners` / `excellent_supports` 为 set（当前仅成员判定，但存在未来被遍历/抽样的隐患） | 初始化为 `tuple(sorted({...}))`，语义不变、顺序确定 |
| `combat_model` | `basic_set / advanced_set / emblem_set / halo_targets / rtypes / rec_items / seen` | 审计结论：**全部只做成员判定**，`active_bonds` 为 dict 且由角色列表顺序构造，无集合遍历参与排序或 rng 抽样 |

验证手段：新增 `test_cross_seed_and_hashseed_determinism`
——(a) 同种子重复运行逐位一致；(b) 以 `PYTHONHASHSEED=1` / `=2` 各起子进程跑 `run_batch` + `export_ranking_pairs`，
比对 `clear_rate / sss_rate / avg_final_hp / grade_distribution / rows_written / JSONL MD5`，**两份指纹完全一致**。

### 6.3 互审发现（转交代理 1，未修改其文件）

1. **`resolve_character("阮•梅") → None`**：`resolve_character` 未覆盖中点差异（`•` vs `·`），且 `characters` 中"梅"零命中（无 `阮梅` / `阮·梅`）。
   后果：第 1 份样本（绯绯狐）的阮梅仍按"3 费通用角色"计入，该样本被持续低估。
   本代理已在 `calibrator._resolve_spec` 里保留中点变体兜底（不会崩），但根治需 `sync_data` 补角色或在 `_normalize_name` 中覆盖 `• ↔ ·`。
2. **`data_loader.load_sim_data` 变量遮蔽曾导致模块不可导入**：`1 分钟内复现两次
   `TypeError: unsupported operand type(s) for /: 'str' and 'str'`（循环内 `root = _normalize_name(name).split("·",1)[0]` 覆盖了数据根路径 `root`，随后 `root / "bonds.json"` 抛错），
   已于 21:09:44 自愈。建议在 `test_mechanics_audit` 里加一条"import + `load_sim_data()` 冒烟"断言防回归。
3. 其余审计项（`_card_title`、`boss_preview`、`effect_flags`、`max_hp/heal_hp`、人口=等级、装备溢出）经抽取核验与本次 15 项测试间接覆盖，**未发现新增回退**。

### 6.4 本轮最终验证

| 命令 | 结果 |
| --- | --- |
| `python -m unittest cw_sim.tests.test_cw_sim -v` | **Ran 15 tests — OK**（新增别名解析 + 跨种子/跨 hashseed 确定性 2 项） |
| `python -m cw_sim.cli calibrate` | `calibration_passed: true`，pos 0.9618 / neg 0.0558 / sep 0.9060 |
| `python -m cw_sim.cli sweep` | 单调 ✅，0.2792 → 0.8961（spread 0.6169） |
| 自博弈 20 局（A8_20） | 启发式 clear 0.900 / SSS 0.450 / fitness 95.6；随机基线 0.000 / 1.9 |