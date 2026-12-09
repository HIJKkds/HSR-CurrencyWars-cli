# StarRailAutoChess — v3.2 开发与实机联调交接文档

- **交接时间**：2026-12-08
- **基线提交（Git `HEAD`）**：`953b7b2`（当前工作区包含 v3.2 知识库重修、模型重训、实机桥接修复与前端改版，**尚未 `git commit` / `git push`**）
- **运行环境**：Windows PowerShell 5.1（不支持 `&&`/`||`）
- **项目专用 Python 虚拟环境**：`A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe`（系统默认 `python` 缺少 `onnx`/PyTorch，务必用 `.venv`）

---

## 一、本阶段已完成的核心工作

### 1. S2 社区攻略知识库重修与 8 项审查修复
- 对照 B 站 / 社区主流 S2 攻略重修知识库与装备表，清除所有 S1 攻略污染与「给无输出辅助穿输出装 / 错装光速螺旋桨」问题：
  - `autochess/data/knowledge/currency_wars_s2_kb.json`
  - `autochess/data/character_equipment.json`、`autochess/data/equipment.json`
  - `autochess/data/boss_counters.json`（合并去重为统一 10 Boss 列表并对齐 `active_count`）
  - 新增数据驱动跨排站位与零输出护栏 SSOT：`autochess/data/ml/priors/positioning_tech_priors.json`（如刻律德菈 1★ 无电磁弹射器放前排、有电磁弹射器或 2★+ 放后排；零输出辅助禁穿纯输出装等），并在 `cw_sim/combat_model.py` 与 `autochess/core/ml/iterative_awr_v3.py` 中实现零硬编码读取。
  - 修复外部审计发现的全部 8 项 KB / CLI 问题（电磁弹射器分桶冲突、大丽花首选装同步、海瑟音/砂金/灵砂/希露瓦 4 位主 C 档案补全、`cw query kb` 默认仅返目录、`economy_and_tempo_rules` 独立索引、清理旧管线文案、统一兼容 `--max-chars`）：`autochess/core/agent_bridge/coach_monitor.py`、`autochess/core/agent_bridge/cli.py`。

### 2. Unified Policy v3.2 重训与离线评测
- 采样并合并 150,219 条 S2 社区蒸馏池（`autochess/data/ml/distill_v3/v32_community_pool_merged.npz`），经 3 轮 AWR / DAgger 迭代训练导出：
  - 模型权重：`autochess/data/ml/unified_policy_v3.onnx`（7.72 MB，2,006,728 参数）
  - 元信息：`autochess/data/ml/unified_policy_v3.meta.json`（`schema_version: "3.2"`，`final_train_pool: 167,292`）
- **核心指标（vs v3.1）**：
  - `val_top1 = 94.21%`、`val_top3 = 99.37%`
  - 120 局盲测总通关率 **95.83% (115/120)**（v3.1 为 94.17%），其中 `standard` 100%、`A8_20` 95.83%、`A8_50` 90.0%（v3.1 为 83.3%）。

### 3. 去掉「强制单一主羁绊」与前端提示文本全面更新
- **后端默认自由构筑**：
  - `autochess/core/settings.py`：`BenchSettings.enable_main_bond_lock = False`
  - `autochess/core/decision/rules/synergy_and_role_rules.py`：`derive_main_bond()` 默认不强锁/不随机抽取单一 `main_bond`（保留 `_live_field_bond_counts` 与显式 `client_override_bonds` 兼容）。
  - `autochess/api/routers/studio.py`：`/api/lineup-model-status` 新增 `unified_v3` 实时指标摘要。
  - `autochess/api/engine_service.py`、`autochess/desktop/src/utils/format.ts`：双端将 `UnifiedPolicyV3 executed v3_*` 及状态机英文提示全面转为中文，并接入 `DecisionPanel.tsx` 与 `HudOverlayPage.tsx`。
- **前端去除主羁绊锁定与 v2/英文残留**：
  - 更新 `LineupCard.tsx`、`EngineSection.tsx`、`SavedSessionBanner.tsx`、`WeightsEditor.tsx`、`ClassifiersEditors.tsx`、`StudioPage.tsx`、`AccountProfileEditor.tsx`、`StrategyPage.tsx`、`SettingsPage.tsx`、`EquipmentEditor.tsx`、`SpecialRulesEditor.tsx`、`AliasesPartnersStagesEditors.tsx`、`HalosTeaBreakEditors.tsx`、`types/api.ts`。
  - 已完成 `npm run build`，`autochess/desktop/dist/` 为最新产物。

### 4. 实机运行日志排障与 6 项 P0 桥接层 / 护栏修复（最新完成）
结合 `autochess/logs/api_server.log`（20:12–20:25 实机对局日志）定位并修复了以下实机异常：
1. **已穿戴装备误认成背包装备**：`autochess/core/state_machine/unified_v3_bridge.py` 新增 `_iter_right_bag_slot_item_dets()`，通过 `resolve_item_owner_slot` + `right_zone_x_ratio=0.75` 严格剥离英雄身上已穿戴的 `slot_item` 图标。
2. **新旧引擎双脑打架（v3.2 把整备权交回老 v2.1 `CombatStateNode`）**：`unified_v3_bridge.py` 在 `COMBAT` 未开店且检测到 `num_gold` 时直接执行 `v3_shop_open`（不再把整回合整备交给老规则拆家/卖备战席），仅在 `num_gold` 缺失时回退。
3. **38 秒内连卖 6 个场上角色 + 上下阵抽风**：
   - `autochess/core/decision/unified_v3_guard.py` 新增 `sell_field` 单回合防抽风护栏（非超人口时单回合最多 `sell_field` 1 次，且禁止卖出场上最后 1 名角色）；
   - `unified_v3_bridge.py` 在实机 `board_prep` 下，只要备战席有空位且未超人口就屏蔽 `sell_field`（强制走 `retract` 而非直接卖主力）；
   - `autochess/core/decision/board_ledger.py` 新增 `record_retract()` 并在 `v3_retract` 执行后同步更新账本。
4. **穿装备机械重复两次（弹回不拉黑）**：`unified_v3_bridge.py` 新增单帧弹回检测 `_check_stagnant_feedback()`，下一帧检测到同类装备仍在背包则立即封禁该 `(bag_idx->unit_idx)` 与 `(item_name, role_name)` 对，不再白拖第 2 次；并同步调用 `equipment_mgr.record_recent_equip`。
5. **`v3_buy_exp` 连续 3 次无效狂点触发 15 秒熔断**：`_check_stagnant_feedback()` 检测 `v3_buy_exp` 后若下帧 `gold` 未降且 `level` 未升，立刻在本回合余下时间禁用 `buy_exp`。
6. **静默字段拼写 Bug（实机 Boss / 词缀 / 星魂读空）**：
   - `unified_v3_bridge.py` 修复读取 `GLOBAL_MATCH_STATE` 的真实属性 `match_bosses`、`enemy_affixes`（兼容旧测试 mock 的 `bosses`/`affixes`）；
   - `autochess/core/ml/unified_policy_v3.py` 的 `_account_power_for_role` 修复读取 `user_account_profile.json` 的 `"characters"` 键（兼容旧 `"roles"`），尊重 `"enabled": false` 并计入 `qiyuan_eidolon` / `signature_lightcone`；
   - `unified_v3_bridge.py` 为每次实机动作补充 `UnifiedPolicyV3 live <action> target=<角色/装备> gold=<金币> pop=<当前/上限> conf=<置信度>` 结构化日志，方便后续快速读日志排障。
7. **幕间茶歇（`TEA_BREAK`）无法识别并死循环点「返回」**：
   - 根因定位（`api_server.log` 22:06–22:07 + `screen_state_distill.jsonl`）：① YOLO 仅检出右侧 3 个纵排 `btn_battle` 选项框（漏检左侧伙伴大框），原有 `_eval_tea_break` 未覆盖该构型；② `board_ledger.last_combat_started_ts` 战后结算未清零，导致 `combat_window_active` 持续 240 秒锁死全屏 OCR 兜底；③ OCR 兜底帧触发 2 帧确认门禁时，下一帧先判 `UNKNOWN` 会把 `_same_candidate_streak` 清零形成活锁。
   - 已修复：`autochess/core/state_machine/_scorer/state_rules.py` 新增 `_has_tea_break_right_column_options()` 并屏蔽 `SETTLEMENT`/`LOBBY`/`BOSS_PREVIEW` 误抢；`autochess/core/decision/board_ledger.py` 在 `on_settlement_confirmed()` 清零 `last_combat_started_ts`；`autochess/core/state_machine/runner.py` 放行含交互按钮的 `UNKNOWN` 帧全屏 OCR 并修复 2 帧确认活锁（`_ocr_confirm_pending`）。

---

## 二、当前验证状态（全部通过）

| 检查项 | 命令 | 结果 |
| --- | --- | --- |
| 后端全量单测（含 Stage 11/12 与幕间茶歇回归用例） | `YOLO\.venv\Scripts\python.exe -m pytest autochess/tests -q -k "not test_mcp_server_and_installer_edge_cases"` | **161 passed**, 1 deselected (Windows 非管理员符号链接单测) |
| 模拟器 `cw_sim` 单测 | `YOLO\.venv\Scripts\python.exe -m pytest cw_sim -q` | **25 passed** |
| AST 中文硬编码守卫 | `YOLO\.venv\Scripts\python.exe scripts/ast_guard.py` | **91 files passed** |
| 前端单测（Node + Vitest） | `cd autochess/desktop; npm test` | **16/16 Node + 16/16 Vitest passed** |
| 前端 TypeScript + 生产构建 | `cd autochess/desktop; npm run build`（详见下文 Windows `TEMP` 注意事项） | **0 errors**, `dist/` 已生成 |

---

## 三、下一步建议与待办事项（供下一位 Agent 接手）

### P0（立刻可做 — 实机验证与收口）
1. **实机跑 1–2 局验证本次 6 项修复并复查 `autochess/logs/api_server.log`**：
   - 重点观察新日志中的 `UnifiedPolicyV3 live ... target=... gold=... pop=...` 行，确认：
     - 不再出现 `deferred COMBAT step to CombatStateNode to open shop first` 导致的旧引擎乱卖卡；
     - 不再出现连续 `v3_sell_field` 卖光场上；
     - 不再出现同装备连拖两次、也不再出现 `v3_buy_exp` 连点 3 次触发 `ProgressWatchdog` 熔断；
     - 若桌面端通过打包好的 Tauri `.exe` 运行，需在 `autochess/desktop` 执行 `npm run tauri build` 将新 `dist/` 打入安装包。
2. **清理临时调研文件并按模块整理提交**（**仅在用户明确要求时 commit/push**）：
   - 根目录下存在本轮调研产生的未跟踪临时文件/目录：`.tmp_s2_audit/`、`scratch/`、`scratch_s2_bwiki_kits.json`，提交前应清理或确认不纳入版本库。

### P1（核心架构根治 — 消除两层 UI 分布差）
- **根因**：`cw_sim` 训练时商店与棋盘同屏（`shop_slots` 与棋盘动作同时合法），而实机分为互斥的 `shop_overlay` 与 `board_prep` 两层。即使加了护栏，模型在 `shop_overlay` 里仍可能因为棋盘动作全被掩码为 `0` 而过度倾向扫空 `buy_slot` 或盲目刷新。
- **建议方案（v3.3 微调 / 重训）**：
  1. 在 `autochess/core/ml/iterative_awr_v3.py`（或训练数据生成器）中，对 25%～35% 的 `board_prep` 训练样本注入**两层 UI 互斥掩码增强**：
     - 商店层样本：保留 `shop_slots`、屏蔽所有棋盘/背包动作，将专家的“商店买完进入整备”映射为 `end_prep`（对应实机 `v3_shop_close`）；
     - 棋盘层样本：置空 `shop_slots`、屏蔽所有商店动作，监督模型在关店后专注 `deploy / swap_zone / equip / wrench_detach / end_prep`。
  2. 同时在实机 `build_live_v3_observation` 补齐真实 `exp` / `level` 读取（目前 `shop_overlay` 下若 `exp_progress` 未识别，模型看到的 `exp` 恒为 0），降低商店层误判 `buy_exp` 概率。

### P2（可考虑扩展给模型的新操作边界）
- 若继续扩展动作空间，优先考虑**高杠杆、低失误率**项：如 `supply` / `strategy_select` / `encounter` 弹窗语义打分接入 v3 统一价值头；**不建议**把纯确定性工具（如掉矿拾取、武装箱点击、动画防抖、结算确认）交由神经网络决策，继续留给确定性状态机最稳妥。

---

## 四、铁律与避坑提醒（务必遵守）

1. **严禁修改或提交以下运行时/个人文件**：
   - `autochess/data/user_account_profile.json`
   - `YOLO/deep_metric/gallery/gallery_meta_dinov2.json`
   - `autochess/data/ml/screen_state_distill.jsonl`
2. **AST 与零硬编码守卫**：
   - `unified_v3_bridge.py` 等受检文件**严禁新增中文字符字面量**（每次改完必须跑 `YOLO\.venv\Scripts\python.exe scripts/ast_guard.py`）。
   - `unified_policy_v3.py` 与 `iterative_awr_v3.py` 中**严禁出现具体角色名 / 星徽名硬编码**（`test_stage10` 有自动断言）。
3. **前端测试契约**：
   - `autochess/desktop/src/pages/HudOverlayPage.test.tsx` 明确断言 `"Agent 接管中"` 和 `"F9 显隐 · Agent 接管中"`，不要改动该文案。
4. **Windows Vite/esbuild 构建避坑**：
   - 在本机 `C:\Users\...\AppData\Local\Temp` 下跑 `vite build` 可能触发 `esbuild` 临时文件 `Access is denied` 锁冲突；构建时把 `$env:TEMP` / `$env:TMP` 指向同盘目录（如 `A:\StarRailAutoChess\autochess\desktop\node_modules\.tmp`）即可稳定 2 秒编过（编完删除该临时目录）。
5. **模型备份位置**：
   - v3.1 原始备份仍在会话 scratch 目录中；当前仓库内 `autochess/data/ml/unified_policy_v3.onnx` 为最新 v3.2 权重。
