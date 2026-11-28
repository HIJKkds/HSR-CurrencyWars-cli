# 开局条件清洗 · 歧义清单（Batch 2）

- 生成时间：2026-11-28
- 覆盖范围：`official_curated_lineups.jsonl` 由 114 套扩充至 260 套后新增的 **146 套**（`post_id` 去重；首 114 行逐字节未改动）
- 产出：`opening_conditions_cleaned_draft.jsonl` 追加 146 条（合计 **260 行 / 260 个唯一 post_id**）；`official_curated_lineups.jsonl` 已回填 260 条；Batch 2 的 146 个 id 固化在 `data/ml/opening_conditions_batch2_ids.json`
- 结论：**无阻断性歧义（0 项必须先拍板才能落盘）**；共 **7 组低影响待确认** + **4 个未入表的新黑话候选**。新增 146 套的角色/羁绊/环境/策略/装备均 100% 命中标准词表；`required_opening_roles` 与过渡羁绊 100% 来自语义草稿，未被正则二次臆断污染。

## 一、已并入 `tools/apply_cleaned_opening_conditions.py` 的新别名（7 条，零风险）

补充前已核验：这些字符串在原 114 套 `title+description` 中出现 **0 次**，因此单独放入 `ROLE_ALIASES_BATCH2`（在既有别名扫描之后追加），不会改变原 114 套的抽取结果或顺序；且均在同一篇攻略的 `roles` / `main_carries` / 阶段阵容中 100% 交叉印证。

| 口语/错别字 | 标准名 | 交叉印证来源 |
| --- | --- | --- |
| 剑三月 | 三月七 | 【1巡海游侠3追击】瓦尔特不动脑轮椅队；【1巡海游侠3小小巨人】老杨神力 |
| 小三月 | 三月七 | 【2双龙吟8开拓银轨】开拓银轨；【3星核猎手3持续伤害】渐冻寒潮 |
| 那老师 | 那刻夏 | 【4连击3奇兽花园】梦境转那刻夏 |
| 夏师 | 那刻夏 | 【2连击2小小巨人】第134次轮回结束的前夜 |
| 千刃 | 千冶·刃 | 【1巡海游侠4群攻】一e秒了？核爆大黑塔 |
| 周天哥 | 星期日 | 【5幻月游戏5欢愉】看我英小妹大吸特吸 |
| 瑕蝶 | 遐蝶 | 【7奇兽花园6召唤】完整记忆队 |

> 已存在、本次直接复用的别名：`虚照→星神★阿哈`、`水鸟→知更鸟·晴歌`、`水砂→砂金·戏浪`、`小桂子→桂乃芬`、`老杨→瓦尔特`、`卡妈→卡芙卡`、`霍霍→藿藿`、`SP刃/千冶刃→千冶·刃` 等。

## 二、待用户拍板的低影响歧义（7 组）

均未做硬映射；字段落盘未受影响，相关原文只保留在 `summary_condition` / `evidence_quotes`。

1. **「鲨鲨」**（【6击破2仙舟舰队】鲨鲨超级击破）
   推断为 **波提欧**（该套 `roles`/`main_carries` 以波提欧为首，且为击破体系鲨鱼意象），但无 100% 文本锚点。
   处理：`recommended_opening_roles=[波提欧]`，`confidence=low`，summary 注明"按阵容推断为波提欧，见歧义清单"。
2. **「刀哥」**（【4小小巨人2群攻】S2最轮椅阵容！刀哥A820）
   社区中「点刀哥」指 **刃**，「火刀哥/SP刃」指 **千冶·刃**，本套 carry 同时含两者，无法唯一判定。
   处理：未加入别名表、未硬映射；summary 用"刃（刀哥）"并保留歧义。
3. **「芝麻酥开场」**（【6反击2云上五骁】牢刃起尸流）
   疑为主角光环/开局选项的口语名，标准词表（角色/羁绊/环境/策略/装备）均无对应。
   处理：不映射；summary 保留原文引用。
4. **「孤独的疗愈」**（【1巡海游侠4击破】听炮仗）
   疑为主角光环，`equipment.json` 179 件装备中无此名。
   处理：不写入 `key_starting_items`；仅保留在 summary/引文中。
5. **「风暴潮剧本」**（【5星核猎手3持续伤害】星核猎手大家庭）
   疑为"剧本/环境"类机制口语，71 个标准投资环境中无对应项。
   处理：不写入 `favorable_environments`；**同时纠正了一处误映射**：原草稿把"风暴潮剧本"写成了装备【火力风暴潮】，本次已从 `key_starting_items` 移除。
6. **「采购专员」不带档位**（【1双龙吟7奇兽花园】刷羁绊第一弹）
   `采购专员·金` / `采购专员·彩` 两级并存，原文"采购专员是极好的"未指档位。
   处理：不映射（【6千星商会3欢愉】明确"-彩"的那条已映射为 `采购专员·彩`）。
7. **「静流」**（【6星间旅人5小小巨人】静流与镜流同篇混写）
   明确是 **镜流** 的错别字，但该篇 `roles`/`main_carries` 未列镜流，无法按"同篇 100% 交叉印证"入表。
   处理：**未并入** `ROLE_ALIASES_BATCH2`（这与本文件早先"8 条"的草稿说明不同，以最终 7 条为准）；该套只用 `镜流` 标准名落盘，summary 保留"静流/镜流"原文。

## 三、未入表的其它新黑话候选（出现 1–3 次，未达"高频"门槛）

| 候选 | 次数 | 判定 | 未入表原因 |
| --- | --- | --- | --- |
| 敌 / 蝶（"拿到敌和蝶"） | 1 | 疑为 万敌 / 遐蝶 的单字缩写 | 单字子串匹配会误伤（如"敌人"），风险高 |
| 萤（"景杨2萤"） | 3 | 疑为 流萤，但该套 roles 无流萤 | 同篇无交叉印证 |
| nkx | 1 | = 那刻夏（语境"不及nkx轮椅"） | 英文缩写，仅 1 次，未达高频 |
| 少乐 | 1 | = 少女乐队 | 仅出现在标题括号内，正文不入解析 |

如后续攻略集中出现上述黑话（≥3 套且同篇可交叉印证），建议再拍板并入 `ROLE_ALIASES` / `BOND_ALIASES`。

## 四、本次口径执行确认（与既有 114 套保持一致）

- **双分支搜牌/目标等级取较低值**：如"8或9开d"→`roll_level=8`；"6-7级卡利息"→`roll_level=6`；"9or10级"→`target_level=9`。
- **星琼/图鉴/三星五费胡局不填开局硬条件**：全库命中 **28 套**，其中新增 **17 套**（原 114 套中 11 套）。`apply` 对 28 套统一清零并写标准 summary。新增 17 套中有 2 套草稿曾带硬条件（【6千星商会5欢愉】把把三星啊哈、【1巡海游侠10奇兽花园】三星翡翠），已在草稿层清零。
- **试用友好**：新增 146 套中仅 **7 套** `trial_friendly=false`：
  1) 2魂老杨（6af94a50）；2) 奇缘景元（6af6bbe1）；3) 奇缘星魂景元（6afe89b6）；4) 6魂特供（6af85763）；5) 刚需高练度高命座大黑塔（6af4756a）；6) 需要老杨本体（6af840f1）；7) 白厄"有配置再玩"（6af6c19e，配置硬门槛）。
  两个易误判项已纠正为 `true`：风堇"**推荐**二命以上（4命爽）"（6af413fa）、大黑塔"标题写明试用轻松过关、仅 A8 高难需练度"（6af5666d）。
- **连败/卖血**：新增仅 2 套 `allow_lose_streak=true`（6af85763 "第二面肯定会卖血"；6b02af9c "前两关战斗扣血也不要紧"）。
- **否定句显式处理**："二连击不刚需"、"不需要dot羁绊和卡妈"、"无需星徽"、"不建议选风暴骑士"、"没有也/没有获得/没有奶/就换"等均不产生对应硬条件。
- **正文为空**：新增 17 套 `description` 为空（仅有结构化阵容），`confidence=empty`，14 字段保持空值，`summary_condition` 统一写"攻略正文为空，仅保留三阶段结构化阵容；无开局运营信息"，避免下游回填空摘要。

## 五、Batch 2 回填护栏与引文 grounding

- **护栏**：对 `opening_conditions_batch2_ids.json` 中的 146 个 `post_id`，`required_opening_roles` 与 `opening_transition_bonds` **只认语义草稿**，不再由正则从 `description` 二次推断；`recommended_opening_roles` 仍允许合并文本中的过渡角色。原因：正则会把"还没有输"（→瓦尔特/大黑塔/缇宝）、"如果没有昔涟就换花火"（→藿藿/昔涟/花火/风堇）、"6千星商会"（终局羁绊→过渡羁绊）等误判为硬条件。护栏后新增 146 套的 `required` 仅 4 套（景元×2、瓦尔特、大黑塔），过渡羁绊 39 套，与草稿逐字段一致。
- **原 114 套**：草稿首 114 行逐字节一致；回填侧有 25 套仅角色列表**顺序**不同、集合完全一致（0 条语义变化），不涉及新增 146 条的清洗结果。
- **引文 grounding**：修复 15 条不可检索引文（`[tempo_tag]` 合成标签、`【标题】` 前缀、弯引号、`……` 省略）。现 129 条有正文的条目全部引文可在 `title+description` 中逐字检索；17 条空正文条目不造引文。

## 六、字段覆盖率对比（计数）

| 字段（非默认值） | 原 114（草稿） | 新增 146（草稿） | 新增 146（回填后） |
| --- | ---: | ---: | ---: |
| required_opening_roles | 0 | 4 | 4 |
| recommended_opening_roles | 53 | 60 | 75 |
| opening_transition_bonds | 29 | 39 | 39 |
| favorable_environments | 7 | 2 | 108 |
| favorable_strategies | 1 | 1 | 103 |
| key_starting_items | 0 | 28 | 40 |
| roll_level | 39 | 45 | 48 |
| roll_stage | 8 | 11 | 11 |
| target_level | 28 | 54 | 61 |
| tempo_mode ≠ balanced | 37 | 89 | 91 |
| allow_lose_streak=true | 1 | 2 | 2 |
| trial_friendly=false（硬需） | 1 | 7 | 7 |
| requires_emblem=true | 6 | 8 | 8 |
| summary_condition | 111 | 146 | 146 |

> 回填后环境/策略覆盖率大幅上升，是因为 `apply` 会把攻略结构化字段 `recommended_environments` / `preferred_strategies` 合并进开局条件，且严格过滤到 71 个标准环境 / 304 个标准策略名；这不是语义草稿的臆断。

## 七、校验与测试结果

- `official_curated_lineups.jsonl`：**260 行 / 260 个唯一 post_id**；`load_lineup_records_jsonl` 正常加载 **260** 条。
- `LineupModelScorer`：`enabled=True`、`has_guides=True`；按设计过滤 28 套胡局后加载 **232** 套非胡局攻略。`recommend_top_guides`、`score_candidates`、`suggest_dual_bonds` 三个入口均实测返回正常。
- 标准名校验：260 条的 `required_opening_roles` / `recommended_opening_roles` 非标准名 **0**；`opening_transition_bonds` 非标准羁绊键 **0**。新增 146 套的环境/策略/装备非标准名 **0**。（原 114 保留 1 条历史策略 `爆晶矿·银`，与标准 `爆晶矿・银` 仅中点分隔符差异，按"不改原有 114"冻结。）
- `pytest tests/unit/test_p0_p1_p2_batch.py tests/contract -q`：**21 passed, 128 subtests passed**（6.62s，exit 0）。
- `apply_cleaned_opening_conditions.py` 统计：total 260、胡局清零 28、过渡羁绊 98、开局角色 159、装备 81、roll_level 93、roll_stage 20、target_level 96、非试用硬需 14、刚需星徽 15。

## 八、用户终审拍板记录（已全部落地收敛）

| 原条目 | 用户拍板结论 | 落地处理 |
| --- | --- | --- |
| 二.1 鲨 / 鲨鲨 | 波提欧 | 已入 `ROLE_ALIASES_BATCH2` + 语境单字匹配；更新 `6af42e7d18ff7ce3661bbf9a`（`recommended_opening_roles=["波提欧"]`, `confidence=medium`） |
| 二.2 刀哥 | 刃 | 已入 `ROLE_ALIASES_BATCH2`（跳过 `火刀哥` 防冲突）；更新 `6b06a3ac06e303699664d5ac`（`confidence=high`） |
| 二.3 芝麻酥 | 刃的别名 | 已入 `ROLE_ALIASES_BATCH2`；更新 `6af43d2c06e303699664cfa5`（`recommended_opening_roles=["刃", "万敌"]`） |
| 二.4 孤独的疗愈 | 光锥名，不需要管 | 保持忽略，不入 `key_starting_items` |
| 二.5 风暴潮剧本 | 未知，不需要管 | 保持忽略 |
| 二.6 采购专员 | 需操作配合：D 牌时将目标费用角色放备战席最左侧 | 规则层 `high_impact_investment_rules.yaml`（彩/金）与 `investment_special_handler.py` / `combat_bid_rules.py` 已接入 `leftmost_bench_role_driver: shop_cost_match` 与 `protect_leftmost_bench_slot: true` |
| 二.7 静流 | 镜流 | 已入 `ROLE_ALIASES_BATCH2` |
| 三.1 敌 / 蝶 | 万敌 / 遐蝶，可入表 | 已加入防误伤语境匹配（排除 `敌人/敌方/无敌/蝴蝶` 等词） |
| 三.2 2萤 | 2 命流萤前期过渡，不需要管 | 保持忽略，不入表 |
| 三.3 nkx | 那刻夏 | 已入 `ROLE_ALIASES_BATCH2`（大小写均支持） |
| 三.4 少乐 | 少女乐队 | 已入 `BOND_ALIASES` |
