# StarRailAutoChess（货币战争助手）项目完成度盘点与深度技术评审报告

> **[路径迁移声明]** 本文为历史快照，原 `working/` 目录现已正式更名为 `autochess/`，下文涉及 `working/` 的路径请等价理解为 `autochess/`。

> **评审日期**：2026-11-28  
> **审计范围**：全仓（`working/` 后端业务、决策引擎、状态机、感知管线、ML 推理与训练、Web 控制台、Tauri 桌面端、`YOLO/` 视觉模型与图库、`docs/` 与工具链）  
> **审计方式**：双子智能体只读深度审计（完成度盘点 + 首席评审员代码审查）+ 本地全量 `pytest` 基线与关键源码逐行交叉核验  
> **测试基线**：`pytest -q` → **`362 passed, 5 failed, 1 skipped, 160 subtests passed`**（`40.10s`）

---

## 目录

1. [一、项目完成度总体评估](#一项目完成度总体评估)
2. [二、待补全与完善事项（按 P0 / P1 / P2 分级）](#二待补全与完善事项按-p0--p1--p2-分级)
3. [三、核心逻辑正确性深度审查](#三核心逻辑正确性深度审查)
4. [四、规则覆写优先级链路与冲突审查](#四规则覆写优先级链路与冲突审查)
5. [五、推理 / 视觉模型与代码的功能重复与精简建议](#五推理--视觉模型与代码的功能重复与精简建议)
6. [六、可执行修复与发布路线图（Checklist）](#六可执行修复与发布路线图checklist)

---

## 一、项目完成度总体评估

| 子系统 | 目录 | 当前现状 | 完成度 | 核心缺口 |
| :--- | :--- | :--- | :---: | :--- |
| **后端核心业务** | `working/core/` | 感知 → 状态机 → 决策 → 执行主链路已闭环；ONNX 阵容推理中枢、3 专怪 Boss 克制、去背景 1~4★ 透明模板、装备多帧共识、DirectOnnxYolo 均已接通 | **85%** | `pytest` 存在 5 处失败（含真实逻辑回归）；`equipment_engine.py:173-175` 视觉同步误清规则锁；`equipment_engine.py:330` 保留视觉几何归属 `TODO` |
| **数据与模型资产** | `working/data/`, `YOLO/`, `working/assets/` | 61 角色 / 29 羁绊 / 手工分类 / 22 Boss / 星级模板 / 114 套已清洗攻略 / ONNX 模型与特征库已就绪 | **82%** | `equipment_codex_official.json` 有 **55/154 (35.7%)** 低置信度条目；权重与 UI 关键词表残留 **9 处 `TODO_`**；存在过时 `.bak.onnx` / `.bak.jsonl` 与未归档切片 |
| **Web 与桌面端** | `working/api/`, `working/web/`, `working/desktop/` | FastAPI 已暴露 `/engine/lineup-model`；Desktop 已加攻略与 Boss 克制卡片；Web 已集成角色/羁绊分类器与特殊规则笔记页 | **75%** | **发布二进制过期**：根目录 `currency-war-desktop.exe` 与 `working/desktop/dist/` 停留在 `11-26`，落后于 `11-27` 更新的 `HomePage.tsx`；Web 与 Desktop 功能互有割裂 |
| **公开发布与工具链** | `working/tools/`, `docs/`, `.gitignore` | `settings.py` 与 `user_account_profile.json` 已完成账号无关解耦；根目录 `README.md` 已更新为单仓结构 | **55%** | **缺失 `working/requirements.txt`**；工作区 **428 项未提交变更**；个人规则笔记与含本机路径的对局日志未进 `.gitignore`；子目录文档与 19 个工具脚本滞后 |
| **测试覆盖度** | `working/tests/`, `working/desktop/` | 共 62 个 Python 测试文件，362 用例 + 160 子测试通过 | **78%** | 当前 **5 failed**；`working/core/` 111 个模块中有 **20 个零测试引用**；Desktop 前端零自动化测试 |

---

## 二、待补全与完善事项（按 P0 / P1 / P2 分级）

### P0：必须补全（阻断业务闭环或公开发布）

#### P0-1. 修复 `pytest` 实跑暴露的 5 个失败用例
| 失败用例 | 失败现象 | 已核验根因 |
| :--- | :--- | :--- |
| `working/tests/unit/test_new_states_plan_verification.py:340` (`test_04_special_multi_select_scoring_and_five_branches`) | 巡海游侠分支返回 `'special_dreamweave_picked'` 而非 `'special_ranger_picked'` | **真实生产 Bug**：`DreamweaveHandler`（`working/core/state_machine/nodes/modals/dreamweave.py:104`, `priority=60`）优先于 `GalaxyRangerHandler`（`galaxy_ranger.py:29`, `priority=70`），且 `dreamweave.py:175` 的 `native_hits >= 1` 过于宽泛；只要巡海游侠弹窗未扫出标题词且候选前排含任一梦境/戴星徽角色（如流萤），即被梦境交织误抢，导致选 2 人且漏记巡海游侠临时羁绊 |
| `working/tests/unit/test_m1_perception.py:146`, `:196` | `extra_info.get("hp")` 返回 `None` 而非 `88` / `70` | `working/core/perception/_recognizer/slot_ocr_pipeline.py:522` 新增右上角几何防误检 `in_hp_hud = (cx_hp >= fw * 0.55 and cy_hp <= fh * 0.28)`，拒收了测试里位于左上角的 `hp_box` |
| `working/tests/unit/test_m1_perception.py:244` | `extra.get("special_shop_texts")` 返回 `[]` 而非 `['BOSS商店 50']` | `slot_ocr_pipeline.py:385` 将批处理触发条件改为 `len(missed_entries) >= 1` 使单框扁平 `slot_special_shop` 走了 `recognize_rois_bypass_batch`（测试仅 mock 了 `roi_map`）；同时 `:649-660` 在批处理返回空串时缺少 DBNet 单框回退（与 `num_pop`/`num_stage` 不一致） |
| `working/tests/unit/test_settings.py:21` | `GLOBAL_SETTINGS.timing.key_press_hold_s` 实际 `0.04` != 预期 `0.05` | `working/core/settings.py:346` 调整了按键按住时长为 `0.04`，契约测试未同步 |

#### P0-2. 补全运行依赖声明 `working/requirements.txt`
- `working/` 当前仅有 `working/requirements-dev.txt`（仅含 `pytest`、`pytest-cov`），全仓无 `pyproject.toml`。
- 源码实际依赖的 `fastapi`、`uvicorn`、`pydantic`、`flask`、`requests`、`pywin32`、`mss`、`pyyaml` 等均未在 `working/` 声明，外部用户无法仅凭依赖清单重建运行环境。

#### P0-3. 隔离个人数据与清理本机路径硬编码
- **个人规则笔记未忽略**：`working/data/user_special_rule_notes.json`（未跟踪）含作者个人编写的 8 条规则笔记。
- **实机对局日志含绝对路径与个人截图**：`working/data/ml/live_match_logs/`（未跟踪）内含个人对局截图及 `.jsonl` 日志（均内嵌本机绝对路径 `snapshot` 字段）。
- **代码绝对路径兜底**：`working/core/infra/config.py:55` 存在本机绝对路径兜底 `fallback_yolo = Path(r"A:\StarRailAutoChess\YOLO")`，需改为相对仓库根目录推导。
- **`.gitignore` 遗漏**：
  - 根目录 `.gitignore`：需补充忽略 `currency-war-desktop.exe`（9.19 MB，应走 Release 分发而非入库）、`*.bak.onnx`、`*.bak.jsonl`。
  - `working/.gitignore`：需补充忽略 `data/user_special_rule_notes.json`、`data/ml/live_match_logs/`、`data/ml/*.bak.jsonl`。
  - `YOLO/.gitignore:49`：规则 `!deep_metric/models/*.onnx` 过宽，误放行 `metric_mobilenetv3.pre_distill.bak.onnx`（3.57 MB），需显式排除 `*.bak.onnx`、`deep_metric/_archive_unlabeled_items/` 与根目录临时 PNG。
- *合规确认*：`working/data/user_account_profile.json` 检查为**干净**（仅含 3 个 `__template_*__` 占位模板，未绑定个人账号练度）。

#### P0-4. 重新构建并同步桌面端产物
- 根目录 `currency-war-desktop.exe`、`working/desktop/src-tauri/target/release/currency-war-desktop.exe` 与 `working/desktop/dist/index.html` 构建于 `2026-11-26`，而 `working/desktop/src/pages/HomePage.tsx`、`types/api.ts`、`services/apiClient.ts` 于 `2026-11-27` 更新了 `active_guide_summary` 与 `boss_counter_plan` 展示，现行可执行文件已过期。

---

### P1：重要完善（明显影响实战效果或用户体验）

1. **官方装备图鉴低置信度收口**：`working/data/equipment_codex_official.json` 共 154 条，其中 **`low_confidence_count = 55`（35.7%）**；且与 `working/data/equipment.json`（179 件）存在 25 件差额（主要为转职徽章/特殊装备）。需复核低置信度映射，降低 DeepMetric 与配装决策误匹配率。
2. **补全 9 处 `TODO_` 权重/关键词占位**：
   - `working/data/chimera_garden_weights.json`：3 处 `TODO_`
   - `working/data/tea_break_weights.json`：2 处 `TODO_`
   - `working/data/ui_keywords.yaml`：4 处 `TODO_`
   - 目前代码虽已做防崩溃过滤，但对应分支实战中无法命中生效。
3. **打通 Web 控制台与 Tauri 桌面端功能割裂**：
   - Desktop 端缺少：`role_classifier`（角色职责分类）、`bond_classifier`（羁绊类型分类）、`special_rules`（特殊规则笔记）、`user_account_profile`（账号练度配置）入口。
   - Web 控制台缺少：`/engine/lineup-model` 的 `active_guide_summary` 与 `boss_counter_plan` 实时状态展示卡片。
4. **完善场上装备几何归属校验**：`working/core/decision/equipment_engine.py:330` 保留 `TODO(视觉配装匹配预留)`，目前 `get_hero_equipped_items` 仍主要依赖穿戴记忆与槽位记忆兜底，换位或卖卡后缺少基于 `slot_item` 几何归属的实时校验。
5. **清理失效/临时资产并分批提交 428 项变更**：清理 `YOLO/deep_metric/_archive_unlabeled_items/`（79 文件，1.12 MB）、临时 UUID 截图、`gallery/character_alias.json.bak`、`working/data/ml/official_curated_lineups.pre_clean.bak.jsonl` 及清洗中间草稿。

---

### P2：工程卫生、文档与测试补强

1. **补齐 20 个零测试后端模块与 Desktop 前端测试**：
   - 感知与推理：`core/perception/_recognizer/direct_onnx_yolo.py`、`frame_reporter.py`、`core/infra/ort_providers.py`
   - 决策与账本：`core/decision/mechanics/bid_scheduler.py`、`equipment_tracker.py`、`ledger_snapshot.py`
   - 离线 ML：`core/ml/dataset_builder.py`、`feature_extractor.py`、`guide_parser.py`
   - 赛季与状态机：`core/season/_manager/dataset_builder.py`、`loaders.py`、`core/state_machine/_runner/telemetry_hook.py`、`legacy_compat.py`、`alias_expander.py`、`env_select_node.py`、`modal_guard.py`、`modals/equipment_choice.py`、`settlement_node.py`、`strategy_select_node.py`、`three_card_selector.py`
   - Desktop 前端：`working/desktop/package.json` 仅有 `tsc --noEmit && vite build`，无单测/组件测试。
2. **统一子目录文档与工具脚本说明**：
   - `working/README.md`、`YOLO/README.md`、`working/docs/USER_FILL_TEMPLATES.md:250`、`working/docs/CORE_MODULARIZATION_AND_MAINTENANCE_PLAN.md:75`、`working/tools/README.md` 均残留旧双仓路径 `A:\working` / `A:\YOLO` 与死链接；`working/tools/README.md:97` 引用了已不存在的 `start_alias_tuner.bat`。
   - `working/tools/` 中 **19 个**新增脚本（含 `colab_train_lineup_model.py`、`distill_metric_mobilenetv3.py`、`build_star_templates.py`、`record_live_match.py` 等）未写入文档；14 个脚本 docstring 残留作者个人路径示例。
3. **杂项结构清理**：移除空目录 `working/core/control/`；清理 `working/start_desktop.bat:5` 注释中的本机路径示例。

---

## 三、核心逻辑正确性深度审查

### 1. 买卡 / 卖卡 / 站位 / 装备 / 经济逻辑缺陷

| 严重度 | 缺陷标题 | 代码位置 | 问题说明与影响 |
| :---: | :--- | :--- | :--- |
| **Critical** | `reconcile_visual_slots` 末尾误清空全部规则总线装备覆盖 | `working/core/decision/equipment_engine.py:158-176` | 第 173–175 行调用了 `_rule_locked_equip_roles.clear()`、`_rule_undroppable_items.clear()`、`_rule_item_weight_bonuses.clear()`；而紧邻上方的 `reset_for_new_match()`（docstring 声明跨局清空规则覆盖）反而未清理这三项——明显是三行代码粘贴错方法。导致每次视觉帧调和槽位，规则总线注入的装备锁、不可脱改件与装备加权都会瞬间失效。 |
| **High** | 买卡辅助羁绊判定只读单值 `support_bond`，与多辅助羁绊打分口径分裂 | `working/core/decision/rules/shop_rules.py:583, 688, 828` vs `synergy_and_role_rules.py:774-789` | `derive_support_bonds` 支持不限个数 `engine.support_bonds`，打分也遍历全列表加 `+25.0`，但 `ShopRules.plan_shop_decision` 仍写死单值 `engine.support_bond`，导致第 2 个及以后的辅助羁绊在 `has_support_bond` 与 A1.5 同名升星保护中静默丢失。 |
| **High** | 备战席淘汰因“辅助羁绊不限个数”产生保护膨胀 | `synergy_and_role_rules.py:941-950`, `combat_bid_rules.py:237-278` | 商店/备战席只要出现 1 张任意非陷阱辅助羁绊角色即进入 `support_bonds`，而 `get_eviction_candidate` 将 `active_sup_bonds` 与 `main_bond` 等同记为排序第一键 `is_main_b = 1`，导致凑数低费卡挤占保护位，优先淘汰更高价值的过渡牌/功能牌。 |
| **High** | 梦境交织弹窗抢跑巡海游侠弹窗 | `modals/dreamweave.py:104, 175` vs `modals/galaxy_ranger.py:29` | 详见 P0-1。`priority=60` + `native_hits >= 1` 会在标题未扫出时劫持含梦境/星徽角色的巡海游侠选卡弹窗。 |
| **High** | `client_override_bonds` 短路选主羁绊存在无序 `set` 随机性与陷阱未校验 | `synergy_and_role_rules.py:620-623` | `next(iter(engine.client_override_bonds))` 从无序 `set` 取首元素，且跳过 `is_trap_bond` 过滤；传入多羁绊时结果不确定。 |
| **Medium** | 通用位（`"前后排"`）在部署与调位间前后排拉扯 | `combat_bid_rules.py:405-430` vs `:847-935` | `_eval_t30/_eval_t40` 调用 `get_guide_row_preference` 按攻略先验放后排，但 `_eval_t42` 只查 `_eff_pos_type in ("前排", "前后排")` 完全忽视攻略站位先验，前排有空或分数低时会立即拖回前排；此外 `:910-911` 可能把纯前排非主羁绊单位换到后排。 |
| **Medium** | `derive_main_bond` 存在 `1.25 < board_max < 2.0` 转阵死区且缺星徽/通配计数 | `synergy_and_role_rules.py:703-731` | 已锁 `main_bond` 且无开局环境/策略信号时，模型介入要求 `board_max >= 2.0`，使场上 1 + 备战 1（`1.5`）落入死区；且 `suggest_dual_bonds` 调用未传入 `_active_synergies` 的星徽/通配计数。 |
| **Medium** | `recommend_top_guides` 对陷阱主羁绊攻略仅 `* 0.15` 而非硬剔除 | `working/core/decision/lineup_model_scorer.py:462-465` | 候选池稀疏或高契合时陷阱主羁绊攻略仍可能进入 Top-K，污染投资三选一、主角光环与装备推荐。 |
| **Medium** | 三星防卡死仅按 `bench_counts >= 3` 计数，未结合星级与同源等价组 | `shop_rules.py:563-569, 686, 796` | 场上已 3★ 但备战席为空时不拦截；备战席 3 张未合 1★ 反而误拦截；未复用 `same_hero_equiv_groups` 与 `board_ledger.can_upgrade()`。 |
| **Low** | 买经验 `field_full` 用场上人头数代替有效人口 `cur_p` | `shop_rules.py:218-219` | `len(occupied_field_units) >= max_p` 未计入双生同体（占 1 人口）或规则 `unit_pop_costs` 翻倍场景。 |

### 2. 项目核心业务公约专项核查

| 公约项 | 合规状态 | 核查证据与残留隐患 |
| :--- | :---: | :--- |
| **`星神★阿哈`（`虚照`）按普通角色处理**（仅保留 4→5→7 升费及场上 `欢愉>=2` 拉升基础分至 130） | **基本达标，有 2 处代码隐患** | 数据侧 `season_rules.yaml:86-109` 已解除全部特权，`synergy_and_role_rules.py:1091-1106` 正确实现 `欢愉>=2 -> 130`。**隐患 1 [High]**：`synergy_and_role_rules.py:45-54` `is_special_protected_unit` 优先信任 `unit["is_special_entity"]` 布尔标志直接返回 `True`，绕过 `TraitRegistry.is_protected_from_sell`（`protagonist_node.py:82` 亦透传 `det.get("is_special")`）。**隐患 2 [Medium]**：`board_ledger.py:261` 调用 `SpecialEntityTrait.calculate_aha_tier(tot_stars)` 漏传 `role_name`，跳过了 `season_rules.yaml` 阈值配置而落回 `traits.py:293-298` 硬编码兜底。另 `README.md` 与 `architecture_overview.md` 仍写旧版防卖描述。 |
| **Boss 专怪克制仅 3 位专怪生效，其余 19 位零干扰** | **达标（1 处低概率匹配风险）** | `boss_counters.json:1-314` 严格仅 3 位专怪 `active: true`，`boss_counter.py:224-226` 严格过滤，其余 19 位零干扰。**隐患 [Medium]**：`boss_counter.py:172-176` 兜底子串匹配条件为 `len(nk) >= 2`，若 OCR 误出 2 字噪声串（如 `"残躯"`、`"帕姆"`）可能误触发专怪克制，建议收紧至 `>= 3`。 |
| **公版 ONNX 严格账号无关，个人练度留在运行时层** | **完全达标** | `feature_extractor.py:19-50`（30 维特征）、`dataset_builder.py`、`train_lineup_model.py` 与 `lineup_ranker.meta.json` 均不接触 `account_profile`；`UserAccountProfile` 仅在运行时 `synergy_and_role_rules.py:1277-1285` 后置缩放。仅 `feature_extractor.py:3` 注释仍写“27 维”需更正为 30 维。 |
| **动作后 `DirtyMask` 失效与装备多帧共识** | **存在明确 Bug** | `equip_consensus.py:14-183` 与 `equipment_tracker.py:143-230` 架构清晰，但受 `equipment_engine.py:173-175` 视觉同步清规则锁的 Critical Bug 影响。 |
| **Layer 2 AST 守卫**（`mechanics/*.py` 与 `flows.py` 禁硬编码中文业务名） | **已检部分合规** | `mechanics/` 已审文件无具体中文角色/羁绊/伙伴/光环硬编码；AST 守卫相关单测在本次全量 `pytest` 中全部通过。 |

---

## 四、规则覆写优先级链路与冲突审查

### 1. 实际生效优先级链路图

#### 场景 A：动态选阵 / 主攻羁绊推演（`SynergyAndRoleRules.derive_main_bond`）

```mermaid
flowchart TD
    S0["[0] 白名单过滤: get_offensive_bonds() 排除陷阱与 base_weight<=0"] --> S1
    S1["[1] 客户端显式覆写: client_override_bonds (短路返回，待补排序与陷阱校验)"] --> S2
    S2["[2] 棋盘存量计数: 场上+1.0 / 备战+0.5 / 星徽与通配+1.0"] --> S3
    S3["[3] 规则总线偏置: bond_biases (+bv/30) & preferred_main_bond (保底1.5)"] --> S4
    S4["[4] ONNX 攻略模型推荐: suggest_dual_bonds (+0.35~+1.35，含滞回门控)"] --> S5
    S5["[5] 3 专怪 Boss 克制: evaluate_match_boss_plan ([-1.0, +1.35])"] --> S6
    S6["[6] 防抖锁定与同分仲裁: max_c<=1.0 保旧主羁绊，否则最高分胜出"]
```

#### 场景 B：角色打分与四大消费端合并链路

```mermaid
flowchart TD
    R0["[0] 硬禁用门禁: special_overrides.forbidden_roles -> 0.0 (直接 skip)"] --> R1
    R1["[1] 静态基础分: 默认100 (星神★阿哈且欢愉>=2 -> max(base, 130))"] --> R2
    R2["[2] 羁绊乘区: client_override_bonds=50.0 / 非主非override 封顶<=1.8"] --> R3
    R3["[3] 静态体系奖励: 主羁绊+35 / 任意辅助+25 / 主羁绊主C+65 / 心愿+1000"] --> R4
    R4["[4] Boss 3专怪调权: [-12, +16] + need_healer +8"] --> R5
    R5["[5] SpecialOverrides: 乘 multipliers -> 加 bonuses -> preferred_roles +200"] --> R6
    R6["[6] MatchRuleBus: 逐羁绊累加 bond_biases + cost_tier_bonuses"] --> R7
    R7["[7] 个性化与账号层: + runtime_modifiers -> 整体乘 account_profile (0.35~2.0)"]
    R7 --> C1["商店买卡: + missing_role_bonus(+25) + 1.0 * ONNX ml_bonus"]
    R7 --> C2["备战淘汰: (+ 0.85 * ONNX ml_bonus) * max(1, star) (第一键受主/辅助羁绊锁定)"]
    R7 --> C3["场上替换: + 0.85 * ONNX ml_bonus"]
    R6 -.-> C4["主角光环拖动排序: 仅调 calculate_role_score (跳过 [7] 个性化与账号乘区)"]
```

#### 场景 C：投资环境 / 投资策略三选一（`three_card_selector.py`）
`静态图鉴 Matcher 权重` → `+ ONNX 攻略模型加分 (score_investment_environment/strategy)` → `+ 心愿单加分 (target_strategy_bonus)` → `- 策略防踩坑冲突扣分 (-25 羁绊偏置冲突 / -40 已选环境策略冲突)`。

### 2. 优先级倒挂、双重计分与静默失效清单

| 严重度 | 类型 | 位置 | 详细分析与修复方向 |
| :---: | :--- | :--- | :--- |
| **High** | **优先级倒挂** | `working/core/decision/special_overrides.py:141-156` | `merge_patch` 处理 `preferred_roles` 时执行 `self.forbidden_roles.discard(r)`，采取“后合并者覆盖前者”而非“硬禁用永远优先”。后编译的低优先级偏好会静默解除前序硬禁用。**修复**：`forbidden_roles` 集合永久优先，合并 `preferred_roles` 时禁止 `discard` 已被禁用的角色，且若已在 `forbidden_roles` 中则忽略加入 `preferred_roles`。 |
| **High** | **乘区倒挂压垮显式偏好** | `synergy_and_role_rules.py:1162-1163, 1277-1285`, `settings.py:200` | 若角色 `base=100` 经 `preferred_roles` 加 `+200` 变为 `300`，随后被未拥有账号乘区 `0.35x` 乘为 `105.0`，刚好卡死在商店购买门槛 `score > 105.0` 无法购买。**修复**：`account_profile` 乘区仅作用于基础分与体系分，规则显式 `preferred_roles` / 心愿单加分置于账号乘区之后。 |
| **High** | **双重计分放大** | `core/ml/feature_extractor.py:19-50`, `shop_rules.py:664-680`, `synergy_and_role_rules.py:1124-1194` | ONNX 30 维输入已含 `base_score_norm`、`in_main_bond`、`in_support_bond`、`is_main_bond_carry`、`fills_missing_*`、`is_pair_upgrade`，但买卡在规则静态 `+35/+25/+65/+25` 后直接再加全额 `ml_bonus`；同时 `bond_biases` 按每个羁绊循环累加，多羁绊卡叠加双份。**修复**：下调重叠的静态加分权重（让 ONNX 承担残差排序），`bond_biases` 改取 `max` 或封顶合并。 |
| **High** | **规则静默失效** | `equipment_engine.py:173-175` | 视觉同步每帧擦除规则总线装备锁/禁脱/加权（见第三节 Critical 缺陷）。 |
| **Medium** | **消费端口径不一致** | `shop_rules.py:675-680` vs `combat_bid_rules.py:234, 390-394` vs `protagonist_node.py:137` | 买卡带 `+25` 补缺与 `1.0x ml_bonus`，卖/替无补缺且用 `0.85x ml_bonus`，临界补缺卡易出现“买后即卖”；主角光环排序调用 `calculate_role_score` 跳过个人练度与运行时修饰。**修复**：抽离统一的角色有效评估入口供四处消费端复用。 |
| **Medium** | **标量覆写末位胜** | `working/core/decision/match_rule_bus.py:1349-1350` | `target_level_override` 直接取 `explicit_target_levels[-1]`，后阶段低影响规则可覆盖前阶段 `critical` 规则。**修复**：按影响等级 `_IMPACT_RANK` 仲裁取最高优先级，同级再取后写入者。 |
| **Low** | **非运行时文件预期差** | `working/data/user_special_rule_notes.json`, `web/templates/special_rules.html:499` | 该文件定位为“转译 YAML 前的人工备忘录”，新增未转译的条目不会自动在运行时生效，需在 UI/文档显著提示。 |

---

## 五、推理 / 视觉模型与代码的功能重复与精简建议

### 1. 推理侧：ONNX 阵容推理模型 vs 传统规则代码

| 归类 | 具体模块与位置 | 建议动作 |
| :--- | :--- | :--- |
| **功能重叠 / 互相打架（需收敛）** | ① `calculate_role_score` 静态 `+35/+25/+65`、`shop_rules` `+25` 与 ONNX 30 维特征重叠并双重叠加；<br>② `combat_bid_rules._eval_t42` 忽视攻略站位先验，与 `_eval_t30/_eval_t40` 拉扯 | 统一买/卖/替评分公式，收敛传统静态体系加分让 ONNX 做残差排序；`_eval_t42` 对通用位复用 `_eff_is_front`（含攻略站位先验） |
| **死代码 / 配置漂移（建议清理）** | ① `economy_willingness.py:256-266` 恒零 `main_bond_urgency_bonus = 0.0`；<br>② `synergy_and_role_rules.py:994-999` 恒 `1.0` 乘数；<br>③ ONNX 加减分上限在 `settings.py:225-226`（`35.0/20.0`）与 `currency_war_policy.py:105-106`（`45.0/25.0`）不一致；<br>④ 阿哈 `is_special_entity` 历史兼容分支与过时文档 | 移除恒零/恒 1 废弃参数，彻底清理阿哈旧特判与过时文档；以 `GLOBAL_SETTINGS` 作为唯一超参 SSOT |
| **不可替代的确定性护栏（严格保留）** | ① 陷阱羁绊一票否决（`is_trap_bond`）；<br>② `forbidden_roles` 与 `MatchRuleBus` 硬约束；<br>③ 三职责唯一单位防误卖/误替（`_breaks_sole_role_coverage`, `is_sole_field_role_provider`）；<br>④ 濒死保血 / 3-7 经济清零通道（`economy_willingness.py`）与前排空位保底（`_eval_t65`）；<br>⑤ 3 专怪 Boss 硬调权（`boss_counter.py`）与运行时账号练度乘区（`account_profile`）；<br>⑥ 装备限定与拆装重铸规则（`can_equip_item_on_role`, `reforge_engine`） | **严格保留并加固**，不交由概率模型替代 |

### 2. 视觉侧：YOLO / DeepMetric / OCR / 模板匹配 / 多帧共识

#### 协作边界合理（应保留）
- **YOLO 15 类取框**（`DirectOnnxYoloRunner` 直通 ORT + `ultralytics` GPU 回退）→ **空槽方差极速预剔除**（0.02ms）→ **DeepMetric 向量检索** → **商店卡名牌 OCR 交叉复核**（与 DeepMetric 互补而非冗余）→ **`slot_front/slot_bench` 去背景透明模板星级识别**（`StarTemplateRecognizer` + 槽位摘要 LRU 缓存）→ **装备多帧共识临时表**（`equip_consensus.py`）。

#### 存在的冗余、双份实现与精简建议
1. **跨目录双份模块与别名表（高维护风险）**：
   - 代码双份：`working/core/perception/metric_engine.py` vs `YOLO/deep_metric/metric_engine.py`；`working/core/perception/ocr_engine.py` vs `YOLO/rapid_ocr/ocr_engine.py`。
   - 数据双份：`working/data/character_alias.json` vs `YOLO/deep_metric/gallery/character_alias.json`。
   - **建议**：以 `working/core/perception/` 与 `working/data/` 作为唯一运行时 SSOT，`YOLO/` 收敛为纯离线训练与提特征目录。
2. **双骨干模型与历史训练备份堆积**：
   - `YOLO/deep_metric/models/` 同时存放 5 份模型（`dinov2_vits14.onnx`、`metric_mobilenetv3.onnx`、`.pt`、`.pre_distill.bak.onnx`、`mobilenet_v3_small.pth`），`gallery/` 同时维护普通特征库与 `_dinov2` 双特征库（当前 `settings.py` 默认 `backbone="dinov2"`）。
   - `YOLO/runs/my_model/weights/backups/` 与 `YOLO/runs/archive/` 堆积多代历史权重。
   - **建议**：明确线上单一默认骨干，将备选骨干与历史 `.pt/.pth/.bak.onnx` 归档出运行仓库。
3. **废弃 HSV 星级常量残留**：`working/core/perception/_recognizer/slot_metric_matcher.py:3, 30-33` 仍残留未使用的 `_STAR_GOLD_*` / `_STAR_SILVER_*` HSV 阈值常量与旧 docstring（现已完全由 `StarTemplateRecognizer` 接管），建议直接删除。
4. **OCR 批处理回退路径不对称**：`slot_ocr_pipeline.py:649-660` 对扁平 `slot_special_shop` 批处理返回空文本时应与 `num_pop`/`num_stage` 一致，补充 DBNet 单框回退，避免实机偶发漏读。

---

## 六、可执行修复与发布路线图（Checklist）

### 阶段 1：P0 高危 Bug 止血与全绿测试基线
- [ ] 将 `equipment_engine.py:173-175` 的 3 行规则锁 `.clear()` 从 `reconcile_visual_slots` 移回 `reset_for_new_match`
- [ ] 修复 `modals/dreamweave.py` 误抢 `GalaxyRangerHandler`（收紧无标题匹配条件或调整优先级）
- [ ] 修复 `special_overrides.py:141-156` 使 `forbidden_roles` 永久压过 `preferred_roles`
- [ ] 调整 `synergy_and_role_rules.py:1277-1285` 使 `account_profile` 乘区不压垮 `preferred_roles` / 心愿单加分
- [ ] 修复 `slot_ocr_pipeline.py` 的 `slot_special_shop` 批处理回退，并对齐 `test_m1_perception.py`（3 例）与 `test_settings.py:21`
- [ ] 实跑 `pytest` 恢复 100% 全绿

### 阶段 2：P1 决策一致性与业务公约彻底收口
- [ ] 将 `shop_rules.py:583, 688, 828` 对齐为消费全量 `get_active_support_bonds()`
- [ ] 收紧 `combat_bid_rules.py:242-245` 备战席淘汰第一顺位，防止辅助羁绊不限个数造成保护膨胀
- [ ] 让 `combat_bid_rules.py:847-935` `_eval_t42` 复用攻略站位先验；统一买/卖/替/主角光环评分口径并缓解规则与 ONNX 双重计分
- [ ] 在 `lineup_model_scorer.py:462-465` 硬跳过陷阱主羁绊攻略；在 `derive_main_bond` 对 `client_override_bonds` 排序并校验陷阱
- [ ] 修复 `is_special_protected_unit` 严格以 `TraitRegistry.is_protected_from_sell` 为准；修复 `board_ledger.py:261` 补传 `role_name`；收紧 `boss_counter.py:174` 子串匹配至 `>= 3`
- [ ] 将 `MatchRuleBus.target_level_override` 改为按 `_IMPACT_RANK` 仲裁；统一 ONNX 加减分上限默认配置 SSOT

### 阶段 3：P0/P1 公开发布准备与前后端同步
- [ ] 新增 `working/requirements.txt` 完整声明后端/Web/API 运行时依赖
- [ ] 更新根目录、`working/`、`YOLO/` 三处 `.gitignore`，隔离 `user_special_rule_notes.json`、`live_match_logs/`、`currency-war-desktop.exe`、`*.bak.*`、`YOLO/deep_metric/_archive_unlabeled_items/`
- [ ] 移除 `working/core/infra/config.py:55` 本机绝对路径兜底
- [ ] 重新执行 `working/desktop` 构建与 Tauri Release 编译，同步更新 `dist/` 与 `currency-war-desktop.exe`
- [ ] 复核 `equipment_codex_official.json` 中 55 个低置信度条目与 9 处 `TODO_` 权重/关键词占位
- [ ] 清理跨目录双份模块/冗余权重备份、删除废弃 HSV 星级常量，并分批提交当前 428 项重构变更

### 阶段 4：P2 文档同步与测试补强
- [ ] 同步 `working/README.md`、`YOLO/README.md`、`working/tools/README.md` 与 `feature_extractor.py:3` 注释（清除旧双仓路径，补全 19 个工具脚本说明）
- [ ] 优先为 `direct_onnx_yolo.py`、`equipment_tracker.py`、`three_card_selector.py`、`settlement_node.py` 补齐单元测试
- [ ] 按需补齐 Web 控制台的 `/engine/lineup-model` 卡片与 Desktop 端的分类/规则/账号配置入口
