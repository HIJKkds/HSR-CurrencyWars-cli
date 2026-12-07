# 货币战争推理模型 v2.0 训练与大模型蒸馏策略

> **适用目标**：替代当前 5.42M 过参数化且缺乏棋盘/装备/词缀上下文的 `lineup_ranker.onnx`（schema 1.3），构建一套 **「大模型深度探路蒸馏先验 → 同源高密度特征 → 轻量稳定工作推理模型」** 的完整训练方案。
>
> **重要声明**：本文档中出现的所有具体词缀、装备、角色与体系名称（如扣血词缀、第一位面强化、成长装、独立乘区装等）**仅作为思考方向的启发式举例，绝非穷举清单，严禁照抄敷衍**。执行探路任务的大模型必须以仓库最新 SSOT 知识库为基座，并主动结合联网搜索与社区实战风评完成全量独立推演。

---

## 1. 当前 v1.3 模型的瓶颈诊断

对照 `autochess/data/ml/models/lineup_ranker.meta.json`、`autochess/core/ml/feature_extractor.py`、`dataset_builder.py` 与 `lineup_model_scorer.py`，当前版本存在以下核心短板：

1. **视觉已识别、但特征层丢失大量关键上下文**：YOLO 与 `BoardLedger` 已稳定识别前后排实际占用、血量（`num_hp`）、精细回合（`num_stage`）、棋子星级、背包与场上装备（普通装 vs 消耗装/徽章）、本局 Boss 与词缀，但 `feature_extractor.py` 压成 40 维向量时丢掉了这些信息（`board_roles` 更被压成了纯角色名列表，星级与装备归属全部丢失）。
2. **「差 1 人激活有用羁绊」信噪比低**：现有 `triggers_new_breakpoint` 把所有无关杂羁绊和陷阱羁绊混在一起统计，且统计的是含备战席的总持有量而非「场上此刻差 1 人即可点亮」。
3. **规则层与模型层割裂且存在双倍叠加**：环境/策略/伙伴加成与单卡静态规则分在模型外硬叠加（`lineup_model_scorer.py:825-840`），同时 `base_score_norm` 直接泄露规则分，导致模型在 `best_epoch = 5` 就早停复读规则，而不是自主权衡局势。
4. **过参数化与分布脱节**：40 维表格特征配 5.42M 参数明显过剩，攻略验证集 `top1_hit = 96.29%`，但真实自博弈验证集仅 `77.67%`（`ndcg3 = 0.7017`）。
5. **跨源特征缺失与无负组监督**：攻略样本缺少血量/装备/词缀/站位上下文，自博弈样本中 `items=()`、`bench_roles=[]`、`lock_context=None`；且所有训练组必含正样本，模型缺少「全商店都不买（保利息）」的绝对阈值监督。

---

## 2. 阶段一：大模型探路与深度调研规范（禁止照抄举例）

小参数工作模型无法从几十个浮点数里凭空推导出「词缀机制 ↔ 角色/体系联动」「装备成长曲线/独立乘区差异」或「版本真实实战风评」。因此训练前必须先由高能力大模型（Teacher）完成一轮系统性探路，并输出结构化先验表。

### 2.1 强制调研流程（4 步缺一不可）

1. **全量盘点仓库 SSOT 知识库（禁止遗漏，含特殊羁绊参数）**
   - 完整读取 `autochess/data/`（或通过 `cw_query` 全 18 类接口）中的全部角色、羁绊、普通装备、消耗品/工具道具、敌方词缀、三阶段 Boss、投资环境、投资策略、主角光环、奇遇伙伴与现有攻略，**逐条建档，不允许只处理文档里举过的几个例子**。
   - **特别覆盖特殊羁绊参数需求**：如 **奇兽花园招募奇美拉**（`chimera_garden_weights.json`）、**开拓银轨商店 / 列车商店**（`season_rules.yaml`）、**织梦**（`dreamweave_weights.json`）、**幕间茶歇**（`tea_break_weights.json`）等带专属子机制与参数偏好的羁绊，必须在先验中显式建模其联动需求与权重。
2. **主动联网搜索版本实战风评与高难复盘**
   - 针对当前赛季（Season 2）及高难模式（如 A8_20），主动检索社区（如 NGA、米游社、Bilibili、贴吧、BWiki 讨论区等）关于：
     - **角色真实风评**：区分「纸面机制看似不错但实战出伤慢/卡手/容易暴毙的陷阱卡」与「公认前期打工神卡 / 泛用百搭神辅 / 后期绝对大核」；
     - **装备实战强度梯度**：区分局内成长型装备、稀有独立乘区装备、常规数值装、纯功能装，以及哪些角色能真正吃满高频/成长/特殊乘区；
     - **词缀与环境实战应对**：高难实局中哪些词缀会导致前期暴毙必须提速锁血、哪些词缀反而能被特定机制反向利用（变害为利）；
     - **消耗品/工具道具的战术价值**：拆装类、重铸类、转职徽章类、随机机制类消耗品分别如何改变前期过渡与后期转阵的容错率；
     - **投资环境 / 投资策略（含描述不清的彩色策略）/ 主角光环**：对文本描述含糊的彩色投资策略主动查证真实局内效果与社区风评，校准内置权重表。
3. **机制推演与风评交叉验证**
   - 每一条机制关联必须同时经过 **「文本机制逻辑推演」+「社区实战风评印证」**。若纸面理论与玩家实战风评冲突（例如某角色机制看似契合某词缀，但社区普遍反馈高难扛不住或数值不够），必须如实记录分歧并以实战表现修正评分，不得生搬硬套。
4. **强制溯源与置信度标注（防敷衍、防幻觉）**
   - 每条蒸馏记录必须附带 `reasoning`（具体机制因果，禁止空泛套话）、`community_sentiment`（社区风评摘要）、`evidence_sources`（知识库条目 ID 或检索来源）与 `confidence`（`0.0 ~ 1.0`）。
   - 对缺乏足够风评或未查证的冷门词条，必须如实给低置信度并保持中性权重，**严禁编造效果或照抄本文举例凑数**。

### 2.2 思考引导清单（启发维度，非穷举）

大模型在逐条分析词缀、装备、角色时，应围绕但不限于以下正交维度展开联想：

- **词缀 × 机制正负耦合**：
  - *例（仅启发）*：攻击/受击扣血类词缀可能利好依赖高频烧血启动的输出核心，同时压制脆皮无回复阵容；减疗/禁疗类词缀压制纯治疗位、抬高护盾/免伤位；高频多动/反击类词缀如何影响召唤/追击/反击体系。请对**每一条**敌方词缀都独立思考「它克制谁、又反向成就了谁」。
- **词缀 × 分位面节奏压迫**：
  - *例（仅启发）*：若出现「第一位面强化」这类前期高压词缀，一位面必须向即时战力、低费强势打工卡、快速 2★ 与前排坦度倾斜，防止前期被一脚踢死；反之若词缀压力集中在三阶段 Boss，前中期可更安心吃利息与追成长。请逐一评估所有词缀在 1 / 2 / 3 位面的压迫曲线。
- **普通装备的本质分层（超越“是否推荐”）**：
  - *例（仅启发）*：同样是输出推荐装，具有**局内持续成长属性**的装备（如火力风暴潮、反螺旋皮靴、反重力皮靴、冷笑话引擎等）在 1～2 位面拿到并配给高频输出核心时价值极高，但到 3 位面才来则来不及叠层；而具备**稀缺独立乘区**的装备（如高周波电锯等）往往显著强于单纯加常规攻击/增伤的数值装。请按**全量装备库**重新做机制分层与角色吃满率评估，而非只标这几件。
- **消耗装备与普通装备的职责隔离**：
  - 消耗品/工具（拆装类、重铸类、徽章类、骰子类等）不直接提供常规面板，但极大改变决策弹性：例如持有拆装类工具会显著降低前期把核心装给打工仔过渡的沉没成本；持有重铸类工具可容忍早期散件/成装不契合主 C；持有转职徽章直接前移羁绊断点。请对所有非普通装备逐一建模其战术弹性。
- **特殊羁绊专属参数与角色真实生态位（风评校准）**：
  - 区分「前期强势打工王（1～2 费强过渡）」「全阶段万金油神辅」「极度依赖特定装备/星级/羁绊的后期大核」「高难风评较差/容易卡经济的陷阱卡」。
  - 针对奇兽花园（奇美拉招募权重）、开拓银轨商店（列车商店权重）等特殊羁绊，显式记录其羁绊联动收益与专属参数需求。

### 2.3 阶段一产出物与旧先验收口（落盘至 `autochess/data/ml/priors/`）

| 文件 | 核心字段（Schema 要点） | 推理期用途 |
| :--- | :--- | :--- |
| `affix_priors.json` | `affix_name`, `plane_pressure: [p1, p2, p3]`, `mechanic_deltas: {tag: float}`, `role_overrides: {role: float}`, `boss_counters`, `reasoning`, `community_sentiment`, `evidence_sources`, `confidence` | 按 `boss_preview` 识别到的词缀与 Boss O(1) 查表汇总 |
| `equipment_tier_priors.json` | `item_name`, `category: "normal" \| "consumable" \| "emblem"`, `normal_tier: "scaling_growth" \| "rare_multiplier" \| "flat_stat" \| "utility"`, `consumable_role: "wrench" \| "reforge" \| "dice" \| ...`, `power_score`, `early_scaling_bonus`, `reasoning`, `community_sentiment`, `evidence_sources`, `confidence` | 区分普通装分层与消耗装弹性 |
| `role_mechanic_tags.json` | `role_name`, `mechanic_tags: [...]`, `early_tempo_power`, `late_ceiling_power`, `scaling_equip_affinity`, `rare_mult_affinity`, `special_bond_params`, `community_tier`, `community_sentiment`, `evidence_sources`, `confidence` | 与词缀、装备、阶段压力及特殊羁绊参数做交互 |

> **先验单一真源（SSOT）收口原则**：上述 3 张表落盘后，作为 v2.0 推理与训练的统一先验真源；逐步替代/合并旧的 `autochess/data/ml/models/llm_distilled_knowledge.json` 以及 `lineup_model_scorer.py:23-28` 中硬编码的 `_AFFIX_AVOID_BONDS` / `_AFFIX_AVOID_CARRY_ROW` / `_AFFIX_SURVIVAL_SET`，避免多套先验源互相冲突。

---

## 3. 阶段二：特征空间重构（v2.0，目标 48～52 维）

### 3.1 删减与替换的旧特征（消除冗余与规则泄露）

| 原特征 | 处理方式 | 原因 |
| :--- | :--- | :--- |
| `is_front_only`, `is_back_only`, `is_flex_pos` | **合并为 1 维 `pos_slot_fit`** | 孤立静态站位无意义，必须结合场上前后排实际占用比 |
| `is_functional_support_or_sustain` | **删除** | `is_role_support OR is_role_sustain` 的纯线性冗余 |
| `is_dual_bond_bridge` | **删除** | `in_main_bond AND in_support_bond` 的二阶乘积，SwiGLU 可自行学出 |
| `missing_role_type_ratio` | **删除** | 同商店 5 张卡为相同常量，对组内排序贡献极弱 |
| `triggers_new_breakpoint`, `min_breakpoint_gap_norm` | **替换为有用羁绊特征** | 原版混入无关杂羁绊与陷阱羁绊，信噪比低 |
| `guide_max_jaccard`, `guide_opening_compat` | **精简保留 `guide_weighted_support` + `guide_stage_match`** | 静态攻略相似度高度共线 |
| `base_score_norm` | **移除（或仅留作对照实验）** | 防止模型偷懒复读规则引擎静态分，掩盖真实局势信号 |

### 3.2 新增的高信噪比特征（全部同源接入 `feature_extractor.py` 与 `cw_sim`）

1. **有用羁绊即时激活（3 维，核心新增）**
   - `field_triggers_useful_bp`：仅按**当前场上棋子 + 已持有转职徽章**计算，差 1 人立刻激活主/辅/锁定攻略羁绊（排除陷阱羁绊）的新档位时为 `1.0`。
   - `useful_bp_tier_gain`：新激活档位的阶数与质变权重（高档质变 > 2 人凑数，多羁绊同时点亮可叠加）。
   - `has_emblem_for_cand_bond`：是否持有与候选卡羁绊匹配的转职徽章。
2. **棋盘空间、星级质量与经济约束（8 维）**
   - `pos_slot_fit`：基于 `BoardLedger` 当前场上前排/后排真实占用比与候选卡站位类型的适配度。
   - `breaks_interest_tier`：显式给出 `gold // 10 > (gold - cost) // 10`（解决神经网络难学取模阶梯函数的问题）。
   - `completes_2star` / `completes_3star`：拆分「差 1 张立刻合 2★（即时锁血）」与「差 1～2 张合 3★ 主 C」。
   - `avg_board_star_norm` / `has_2star_frontline`：透传场上棋子星级质量（区分「全员 1★ 残血急需锁血」与「已有 2★ 前排可安心贪经济」），不再在特征入口丢弃 `board_roles` 的星级与装备归属。
   - `bench_fill_ratio`：备战席拥挤度。
   - `has_free_pop_slot`：由 `num_pop` 计算当前是否存在空余人口位。
3. **血量与精细回合节奏（2 维）**
   - `hp_norm`：当前血量归一化（残血锁血 vs 满血贪经济）。
   - `stage_round_norm`：由 `num_stage`（如 `1-3`、`2-6`）映射的精细回合进度。
4. **普通装备分层 vs 消耗装弹性（5 维）**
   - `scaling_equip_fit`：已持有成长装 × 候选角色成长吃满率 × 位面衰减因子（1～2 位面高、3 位面衰减），区分背包待分配与主 C 已穿戴状态。
   - `rare_mult_equip_fit`：已持有稀缺独立乘区装 × 候选角色适配度。
   - `normal_equip_fit`：常规输出/功能装契合度与锁定主 C 装备槽饱和度（`carry_equip_fill_ratio`）。
   - `has_wrench_or_reclaim`：是否持有拆装类消耗品（降低前期过渡穿装的沉没成本）。
   - `has_reforge_furnace`：是否持有重铸类消耗品（降低当前装备不契合时的惩罚）。
5. **词缀 / Boss / 环境统一先验（4 维）**
   - `affix_mechanic_synergy`：当前局敌方词缀对候选角色/体系的综合正负收益（查 `affix_priors.json`）。
   - `affix_pressure_x_early_power`：当前位面词缀压迫度 × 候选角色前期即时战力（高压位面自动抬升强打工与锁血卡）。
   - `boss_counter_fit`：本局 3 位面 Boss 机制克制需求匹配度。
   - `env_strat_partner_affinity`：投资环境 + 投资策略 + 奇遇伙伴的统一连续亲和度（替代规则层后处理硬加减）。

> **同源与防双倍叠加铁律**：
> 1. `cw_sim` 生成自博弈样本与 `autochess/core/ml/feature_extractor.py` 实机推理必须调用**同一套特征提取函数**，避免任何字段默认值或归一化公式不一致。
> 2. v2.0 上线后，**必须剥离或大幅降权 `lineup_model_scorer.py:825-835` 中对 `env_bond_bias` 与 `_affix_candidate_delta` 的外部硬加减**（仅保留极端硬禁忌护栏），防止同一份词缀/环境信号在模型内外双倍叠加导致 `bonus` 饱和截断。

---

## 4. 阶段三：数据配比与稳定训练超参

### 4.1 训练数据升级与防偏移机制
- **扩充 `cw_sim` 真实自博弈对**：覆盖多难度（重点 A8_20）、多词缀组合、多装备开局，生成至少 **2,000～5,000 组**胜负排序对（远高于当前 518 条），并确保每个样本携带完整上下文（`episode_id`/`match_id`、`hp`、`stage`、`front/back` 占用、星级、普通装/消耗装列表、本局词缀与 Boss）。
- **优先反事实同源分叉 & 杜绝先验循环自证**：`cw_sim` 优先导出同盘面买卡 A vs 买卡 B 的胜率/血量差排序对；自博弈标签保留真实胜负与血量梯度，**不再用大模型先验二次篡改或硬过滤自博弈标签**，防止确认偏误。
- **跨源上下文对齐 + Modality Dropout**：攻略样本构造时按位面合理采样 `hp`、`stage_round`、装备与词缀上下文，避免攻略全 0、自博弈非 0 诱发域捷径；训练期对装备、词缀等上下文列施加 `15%–20%` 的 **Modality Dropout**，确保信息缺失时推理稳健。
- **显式加入「保利息 / Pass」全负组监督**：在训练集中混入一定比例的全负组（商店无关键卡且买卡会破利息线），配合 Pointwise BCE 校准绝对买/不买阈值，使「利息线守护」真正学稳。
- **混合配比与严格分组切分**：攻略蒸馏数据与自博弈排序对按 **`55 : 45`** 权重混合训练；严格按 `guide_id` 与自博弈 `episode_id`/`match_id` 分组切分训练/验证集，杜绝同局或同攻略跨集泄露。

### 4.2 模型容量与训练超参（抗过拟合、稳定收敛）

| 配置项 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| 网络结构 | `WideDeep_SwiGLU_ResMLP` | 保持宽深门控残差架构，兼顾线性直连与高阶交互 |
| 隐藏层与深度（网格对照） | 主选 `hidden_dim = 128 / 192 / 256`, `num_blocks = 2 ~ 4`, `expand_ratio = 2` | 在 **150K～1.6M 参数**区间做轻量网格对照（不锁死 256×4），选取 `self_play_val` 泛化最优且 CPU 延迟最低的档位 |
| 优化器与学习率 | `AdamW(lr=1e-3, weight_decay=2e-2)` + 5% 线性 Warmup + Cosine 衰减至 `1e-5` | 避免前期剧烈震荡与过早过拟合 |
| 正则化 | `dropout = 0.25`，连续特征加 `0.01` 高斯抖动，上下文列 `15%–20%` Modality Dropout，梯度裁剪 `1.0` | 提升对真实 OCR/识别微小噪声与缺字段场景的鲁棒性 |
| 复合损失 | `0.50 * Pairwise + 0.30 * ListNet(temp=1.0) + 0.20 * Pointwise BCE` | 兼顾组内相对排序与绝对买卖/保利息分界 |
| **选模与早停标准** | **`0.6 * self_play_val_ndcg3 + 0.4 * guide_val_ndcg3`**，`patience = 15` | 强制以真实自博弈泛化能力为主指标，不再只盯已饱和的攻略验证集 |

---

## 5. 验收门禁与回归清单（全部通过方可替换线上模型）

### 5.1 离线定量门槛
- `self_play_val`：`top1_hit` 显著超过 v1.3 的 `77.67%`，`ndcg3` 超过 `0.7017`，`trap_avoid_rate = 100%`。
- `guide_val`：保持 `top1_hit >= 95%`、`ndcg3 >= 0.95`。
- 收敛健康度：最佳 epoch 落在 `15 ~ 45` 之间（避免 `best_epoch <= 5` 的瞬时过拟合）。
- 导出一致性：`onnx_max_abs_diff < 1e-5`，单条与批量推理最大误差 `< 1e-5`，极端输入无 `NaN / Inf`。

### 5.2 定向场景单元测试（写入 `autochess/tests/` 自动回归）
1. **差 1 人开有用羁绊**：场上差 1 人激活主/辅/攻略高档羁绊时，凑羁绊卡显著高于无关同费/高费卡。
2. **高压前期词缀 + 低血量锁血**：第一位面高压词缀且低 HP 时，即时战力 / 凑 2★ / 奶盾显著高于后期慢启动高费卡。
3. **词缀机制正向利用**：特定机制利好词缀出现时，对应机制核心卡得分较无词缀基线显著上浮。
4. **普通装分层与消耗装弹性**：1～2 位面持有成长装或稀缺独立乘区装时，高吃满率主 C 显著加分；持有拆装工具时过渡打工卡权重合理提升。
5. **利息线守护**：金币卡在 `20 / 30 / 40` 整数利息线边缘时，非关键低费挂件不会无脑压过保利息门槛。

### 5.3 工程与 CI 门禁
- `python scripts/ast_guard.py --check` 与 `--check-prod-paths` 通过；
- `python autochess/tools/verify_data.py --strict` 通过；
- `pytest autochess/tests cw_sim/tests` 全绿。

---

## 6. 执行顺序速览

1. **阶段一预准备（当前阶段，不启动训练）**：启动多子代理，全量读取仓库 SSOT 知识库（含奇兽花园/开拓银轨等特殊羁绊参数）+ 联网调研当前版本角色/装备/词缀/彩策略风评，生成 3 张带溯源与置信度的先验表，并同步审查/修正内置投资环境、投资策略与主角光环权重。
2. 按 **第 3 节** 同步改造 `autochess/core/ml/feature_extractor.py`、`dataset_builder.py`、`lineup_model_scorer.py` 与 `cw_sim` 特征提取，确保同源并消除双倍叠加。
3. 用 `cw_sim` 跑新一批带 `episode_id` 的多词缀/多装备自博弈排序对（2,000+ 组）。
4. 按 **第 4 节** 启动轻量网格训练与 ONNX 导出，跑完 **第 5 节** 全部验收与定向场景回归测试后再替换线上 `lineup_ranker.onnx`。

---

## 7. v2.1 → v2.2 重训准备：实机复盘、仿真校准与软性惩罚维护（2026-12）

> 说明：当前线上权重已升级至 **v2.1 Multi-Head**（51 维选牌头 + 26 维宏观经济头 `economy_actions = [hold_close, buy_exp, refresh_shop, open_shop, buy_card]`，`lineup_ranker.meta.json` `schema_version = "2.1"`）。准备发起新一轮重训前，已完成以下仿真器数据校验、站位防抢拐建模、软性惩罚对齐与前置门禁维护。

### 7.1 实机复盘闭环（知识库 + 在线站位 + 仿真内核）

- **公共知识库与长期记忆更新**：
  - `autochess/data/knowledge/currency_wars_s2_kb.json` 与 `autochess/data/knowledge/agent_lessons_memory.md` 已同步记录：
    - `昔涟` 对 `那刻夏` / `黄金裔` 体系提供定向拉条与充能增益，优先级高于泛用挂件或无关 1★ 外部输出（如 `3-7` 终局勿买 1★ `飞霄` 稀释阵容）；
    - `千冶·刃` 常规全队增益优于 `藿藿`（仅在差 1 人开 `4 小小巨人` 等关键羁绊时优先补 `藿藿`）；
    - `3-7` 终局决战阶段强制零保息全搜战力。
- **`DUAL_ROLE`（前后排）非绝对主 C 防抢拐站位闭环**：
  - 在线决策（`autochess/core/decision/currency_war_policy.py`、`shop_rules.py`、`combat_bid_rules.py`）：已锁定绝对主 C 时，将同属主 C 但 `position = 前后排` 的非绝对主 C（如 `镜流` 配 `那刻夏`）强制置入后排，避免自动战斗 AI 因自拐高面板把 `星期日` / `花火` 等单体拐错判给副 C。
  - 双端仿真同步（`cw_sim/combat_model.py` & `cw_sim/environment.py` ↔ `cw-core/src/sim/combat.rs` & `cw-core/src/sim/env.rs`）：
    - `deploy_unit` / `replace_field_unit` 默认将非主 C 且 `preferred_row == "both"` 的纯主 C 落位到 `back`；
    - 战斗评估新增 `front_subcarry_hijack_count`，当非主 C 且 `preferred_row == "both"` 的副 C 仍站前排且场上存在辅助拐时，施加输出抢拐折损（1 / 2 / ≥3 名分别 `×0.96 / 0.92 / 0.90`）并取消前排 `1.15×` 免费 EHP 红利。

### 7.2 仿真器数据校验与校准基线维护（`cw_sim/sync_data.py` & `cw_sim/calibrator.py`）

1. **SSOT 快照重同步**：已重跑 `cw_sim/sync_data.py` 刷新 `cw_sim/data/` 全部 11 份快照与 `meta.json`，消除先前 `equipment.json`、`modals.json` 及权重指纹漂移，`python cw_sim/sync_data.py --check` 验证全绿（`OK: 11 rebuilt artifacts match on-disk content + fingerprints + hard rules`）。
2. **新增副 C 站位反事实校准项（`evaluate_subcarry_positioning_check`）**：
   - 纳入 `cw_sim/calibrator.py` 的 `evaluate_calibration_suite()` 静态门禁（`static_passed` 强约束）；
   - 在 A8_20 `3-7` Boss 样本（`那刻夏 3★(3装)` + `镜流 2★` + 辅助/生存核心）上验证：
     - `镜流` 在前排：`front_subcarry_hijack_count = 1.0`，`team_dps = 2432.5`，`team_power = 1786.6`，`win_prob = 0.9658`；
     - `镜流` 移至后排：`front_subcarry_hijack_count = 0.0`，`team_dps = 2702.8 (+270.3)`，`team_power = 1907.2 (+120.6)`，`win_prob = 0.9767`；
   - 同步为 `community_samples.json` 正样本装配 `_build_sample_units`（遵循与 `_default_deploy_row` 一致的非主 C 前后排置后逻辑）。
3. **当前全量校准实测基线（`python -m cw_sim.cli calibrate`）**：
   - `positive_avg_win_prob = 0.9508`（最弱正样本 `0.9304 ≥ 0.85`，最大清场时间比 `0.637 ≤ 0.80`）
   - `negative_avg_win_prob = 0.0`（5 类反例全 `0.0 ≤ 0.35`）
   - `separation_gap = 0.9508 ≥ 0.70`
   - `concentration_sweep`：单调递增，`0.0 → 0.9412`（`spread = 0.9412`）
   - `live_log_calibration`：`passed = true`（`max_ks = 0.1962 ≤ 0.35`、`bias_score = 0.0725 ≤ 0.45`、`combat_win_rate_gap = 0.0523 ≤ 0.20`）

### 7.3 软性惩罚与角色先验维护（Python ↔ Rust `agent.rs` 双端同分）

已在 `cw_sim/agents.py`、`cw_sim/rust_bridge.py` 与 `cw-core/src/sim/agent.rs` 同步落地以下规则（已重新编译 `cw_sim_fast` Release 二进制并验证通过）：

- **`DEFAULT_EXCELLENT_SUPPORTS` 补全**：加入 `千冶·刃`，经 `rust_bridge.py` 写入 `CF_EXCELLENT_SUPPORT` 标志位；
- **`DEFAULT_CARRY_PARTNERS["那刻夏"]` 补全**：加入 `昔涟`，经 `default_cp_mask` 透传至 Rust 快速引擎；
- **`SOFT_EXCELLENT_SUSTAIN_ROLES` 对齐**：加入 `丹恒·腾荒`，与 `autochess/core/ml/dataset_builder.py` 的 `DEFAULT_PREMIUM_SUSTAIN` 保持一致；
- **晚期主C拥挤与纯前排副C软性惩罚**：
  - `SOFT_EXTRA_CARRY_CROWDING_PENALTY = 14.0`：当 `plane >= 2`、已锁定合格主 C 且已 ≥ 2★、场上已有 ≥ 2 名不同主 C 时，对未持有的非绑定、非功能位额外主 C 施加软惩罚（`plane == 3` 时按 `1.4×` 即 `-19.6` 抑制终局稀释）；
  - `SOFT_FRONT_SUBCARRY_CROWDING_PENALTY = 10.0`：上述条件下对 `preferred_row == "front"` 且无法退后排的非绑定副 C 追加 `-10.0` 惩罚；
  - `cw-core/src/sim/agent.rs` 在 `EnvSnap` 中新增 `carry_count: u8` 并在 `score_role` 实现完全镜像的分支与数值；
- **既有 Stage-2 低费主C纪律保持不变**：`镜流`、`飞霄`、`万敌` 等仍维持于非豁免惩罚集合，不纳入 `SOFT_CARRY_EXEMPT_ROLES`。

### 7.4 新一轮重训前置校验与执行清单

在仓库根目录 `<repo_root>` 下按顺序执行（`PYTHONUTF8=1`，`PYTHONPATH="<repo_root>;<repo_root>\autochess"`）：

1. **工程与仿真校验前置门禁**：
   - `YOLO\.venv\Scripts\python.exe cw_sim/sync_data.py --check`
   - `YOLO\.venv\Scripts\python.exe -m cw_sim.cli calibrate`
   - `YOLO\.venv\Scripts\python.exe scripts/verify_llm_stage2_priors.py`
   - `YOLO\.venv\Scripts\python.exe scripts/ast_guard.py --check`
   - `YOLO\.venv\Scripts\python.exe scripts/ast_guard.py --check-prod-paths`
   - `YOLO\.venv\Scripts\python.exe autochess/tools/verify_data.py --strict`
   - `YOLO\.venv\Scripts\pytest.exe cw_sim/tests/test_cw_sim.py autochess/tests/test_lineup_ranker_v2.py -q`
2. **（若修改了 Rust 仿真源码）重编高速引擎**：
   - `cd cw-core ; cargo build --release --bin cw_sim_fast`
3. **刷新自博弈训练样本与蒸馏产物（按需）**：
   - 阶段二自博弈课程：`YOLO\.venv\Scripts\python.exe scripts/run_stage2_training.py`
   - 导出与知识蒸馏：`YOLO\.venv\Scripts\python.exe scripts/sync_stage2_outputs.py`、`scripts/distill_stage2_knowledge.py`
   - 产物质检：`YOLO\.venv\Scripts\python.exe scripts/qa_llm_distilled_artifacts.py` 与 `scripts/verify_distilled_artifacts.py`（注意：`verify_distilled_artifacts.py` 要求 `llm_distilled_lineups.jsonl` 中同时包含正结构记录与 `carry_penalized` 模拟记录，重跑蒸馏流程即可自动满足）
   - 宏观经济轨迹（v2.1 双头）：`YOLO\.venv\Scripts\python.exe autochess/core/ml/economy_dataset.py`
4. **启动 `lineup_ranker` 重训与 ONNX 导出**：
   - 全量重训选牌头：`YOLO\.venv\Scripts\python.exe autochess/core/ml/train_lineup_model.py`（支持 `--self-play-pairs` / `--pass-groups` / `--hidden-dim 192 --num-blocks 2`）
   - 联合/迁移微调宏观经济头（v2.1 Multi-Head）：传入 `--init-card-onnx autochess/data/ml/models/lineup_ranker.onnx --economy-dataset autochess/data/ml/economy_trajectories.npz`
5. **上线前验收**：确认 `lineup_ranker.meta.json` 导出误差 `< 1e-5`、自博弈与攻略验证集指标均不退化、且 `test_lineup_ranker_v2.py` 全绿后再覆盖生产权重。

### 7.5 v2.2 审计修复后重训记录（2026-12-07）

1. **三项训练/特征缺陷修复**：
   - `autochess/core/ml/feature_extractor.py`：`_build_lineup_context` 补存 `"hp": eff_hp`，修复第 57 维 `plane2_hp_pivot_urgency` 在训练与推理期恒为 `0.0` 的问题（2-x 低血量 `hp=25` 时现正确输出 `> 0.5`）。
   - `autochess/core/ml/dataset_builder.py`：`v22_account_signal_aug` 将 `rel_tr` 截断上限由 `3.0` 提升至 `4.5`，避免核心正样本（`4.0 ~ 4.3`）被反向截低；新增 `v22_plane2_hp_pivot_align` 对 2 位面低血量正/负样本做对称标签对齐，消除静态攻略随机血量采样造成的符号反转。
   - `autochess/core/ml/train_lineup_model.py`：对极稀疏条件特征（`1e-5 <= raw_std < 0.10`，如 `plane2_hp_pivot_urgency` 的 `std ≈ 0.032`）设置归一化标准差下限 `0.25`，避免推理期 25σ 级放大及训练期被 `feat_noise_std=0.015` 淹没。
2. **重训基线（全量 9 份 pairs + 157,765 条经济轨迹，`seed=2026` 数据切分 / `lr=7e-4, seed=1337` 卡头 / `seed=42` 经济头，`distilled_knowledge_used=true`）**：
   - 选牌头：`best_composite_ndcg3 = 0.8843`；攻略验证集 `top1_hit = 0.9874 / top3_hit = 0.9979 / ndcg3 = 0.9804 / mrr = 0.9923 / trap_avoid = 1.0`；自博弈验证集 `top1_hit = 0.8634 (+2.0% vs 0.8434) / top3_hit = 0.9945 / ndcg3 = 0.8203 / mrr = 0.9243`。
   - 第 57 维方向实测（`stage_plane=2, hp=25`）：`风堇 (+0.850)` 原始打分净增量 **`+1.0074`**，`流萤 (-0.850)` 原始打分净增量 **`-0.4437`**，正负方向与先验完全一致。
   - 经济头：`economy_val_metrics: accuracy = 0.8779 / macro_f1 = 0.8916`（高于原版 `0.8764 / 0.8903`）；ONNX 数值最大误差 `card <= 1.4e-6`、`economy <= 4.8e-6`。
   - 全量校验：`test_lineup_ranker_v2.py`、`test_v22_upgrades.py` 与 `test_p1_p2_p3_audit_fixes_regression`（总计 138 项 Python 测试 + 20 项 `cw_sim` 测试）100% 通过。


