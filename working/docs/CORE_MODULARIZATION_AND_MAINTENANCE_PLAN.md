# 《货币战争：入画奇航》核心代码盘点与高稳模块化改造方案

> **文档状态**：v1 全量基线审计盘点（第 1–7 章保留原貌） + **v2 终版 `/grill-me` 架构裁决（见第 8 章，已进入工程实施）**  
> **审计基线**：基于 [`README.md`](file:///a:/working/README.md)、[`docs/architecture_overview.md`](file:///a:/working/docs/architecture_overview.md)、[`docs/AUDIT_REPORT_AND_ROADMAP.md`](file:///a:/working/docs/AUDIT_REPORT_AND_ROADMAP.md) 及 `core/`、`gui/`、`web/`、`tools/`、`main.py`、`gui_app.py`、`tests/` 实码交叉核验  
> **核心原则**：**只梳理结构、不扭曲原意；严禁将“有效链路内未完成/预留代码 (B 类)”误判为死代码；Facade 100% 向后兼容；先加固再拆分，每步可回归验证。**

---

## 第 1 章 全局架构与有效代码全景盘点

当前 `A:\working` 工程共含 6 个核心领域子包（`core.infra`、`core.perception`、`core.season`、`core.decision`、`core.telemetry`、`core.state_machine`）及表现/工具层（`gui/`、`web/`、`tools/`、`main.py`、`gui_app.py`）。以下严格按 **(A) 已生效核心部分** 与 **(B) 有效链路内未完成/预留扩展口（严禁误删）** 分包列明，并附文档与代码现状差异对照表。

### 1.1 分包有效代码全景表 (A 类 + B 类)

#### 1. 顶级门面与全局配置 (`core/` & 入口层)

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/__init__.py`](file:///a:/working/core/__init__.py) | 218 | 聚合导出 5 大旧子包核心符号与 `GLOBAL_SETTINGS`、`__version__ = "2.4.1"`（`L12-118`），供 `main.py` 等入口导入。 | 需补齐 `core.telemetry` 及 6 个扩展配置类、`DialogueStateNode`、`ProtagonistSelectStateNode`、`MatchSessionStore` 到 `__all__`（`L78,84-85,101-116,173-201`）。 |
| [`core/settings.py`](file:///a:/working/core/settings.py) | 451 | 15 个配置 Dataclass（`EconomySettings`..`GameSettings`）、`GLOBAL_SETTINGS`（`L88-346`）；从 `season_rules.yaml` 动态加载主羁绊与高费辅助（`L32-85`）；通用槽位解析 `extract_slot_role_name` / `extract_slot_center` / `extract_slot_id`（`L353-426`）。 | `VisionSettings`（`L290-296`）部分字段已接入 `LiveGameRecognizer`；`DeepMetricSettings`（`L301-316`）中 `hnsw_ef_construction`、`prune_inactive_gallery`、`multiscale_ambiguous_only` 为待透传的架构预留参数；`CaptureSettings.target_width/target_height/aspect_ratio/use_win32_printwindow`（`L269-272`）待确认接入或清理。 |
| [`main.py`](file:///a:/working/main.py) | 242 | 统一 CLI 门面（`--gui`/`--status`/`--web`/`--pipeline`/`--war`/`--reroll`/`--pick-strategy`/`--validate-season`/`--diagnose`/`--now`/`--test-image`）与 `.venv` 自举（`L35-43`）。 | — |
| [`gui_app.py`](file:///a:/working/gui_app.py) | 154 | PyQt6 控制台统一启动门面、`.venv` 自举（`L36-53`）及 `CurrencyWarTacticalGUI`/`IPCTacticalConsole`/`run_app`/`create_app` 兼容重导出（`L62-150`）。 | — |

#### 2. 基础设施子系统 (`core/infra/`) 与外部 `A:\YOLO` 底座依赖

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/infra/__init__.py`](file:///a:/working/core/infra/__init__.py) | 58 | 聚合导出配置、提权、几何、抓图、执行器核心符号（被 `core/__init__.py` 引用）。 | — |
| [`core/infra/config.py`](file:///a:/working/core/infra/config.py) | 144 | `SystemConfig` 多路径探测（`SR_*` > 同级 `../YOLO` > `A:\YOLO`）及 `ensure_environment()`（`L25-144`）。 | — |
| [`core/infra/elevation.py`](file:///a:/working/core/infra/elevation.py) | 129 | `is_admin`、`ensure_system_context`（进程级 Per-Monitor v2 DPI + 线程级输入桌面同步与 `CloseDesktop` 防泄漏，`L35-129`）。 | `request_elevation()`（`L66-91`）供契约测试与按需自提权保留。 |
| [`core/infra/geometry.py`](file:///a:/working/core/infra/geometry.py) | 319 | `WindowGeometry`、`CoordinateTransformer`（`get_geometry`, `capture_to_screen`, `capture_box_to_screen`, `get_gaussian_roi_point`）、`UILayoutAnchors`、`get_anchor_pos`（`L37-311`）。 | `capture_to_client`（`L196-232`）服务 `ClickMode.BACKGROUND_MSG` 预留。 |
| [`core/infra/capture.py`](file:///a:/working/core/infra/capture.py) | 848 | **唯一生产在役抓图主链路**：`StarRailCapture`、`_BitBltSurface`、`normalize_capture_backend`、`get_shared_capture`（`L48-848`），已复用 `LockFreeTripleBuffer` 与 `GeometryCache`（`L24,209-212,393,586`）。 | `StarRailCapture.get_cached_geometry()`（`L235-240`）已预留但尚未被 `CoordinateTransformer` 消费。 |
| [`core/infra/high_performance_capture.py`](file:///a:/working/core/infra/high_performance_capture.py) | 260 | `LockFreeTripleBuffer`（`L36-118`）与 `GeometryCache`（`L121-168`）被 `capture.py` 生产直接复用。 | `HighPerformanceCaptureService`（`L171-260`）目前仅测试使用（见第 6 章争议项）。 |
| [`core/infra/action.py`](file:///a:/working/core/infra/action.py) | 686 | **唯一生产执行主链路**：`ActionExecutor`（`PHYSICAL`/`FAST_RESTORE`/`click_box`/`drag`/`press_key`/`press_v`/`press_esc`/`check_kill_switch`/`cursor_clip_guard`/`abort_all`/`reset_abort`）、`EmergencyAbortException`、`ClickMode`（`L48-686`）。 | `ClickMode.BACKGROUND_MSG`（`L446-469`）为后台消息点击预留通道。 |
| [`core/infra/async_action_executor.py`](file:///a:/working/core/infra/async_action_executor.py) | 503 | `MicrosecondTimer`（`L107-133`）与 `AdaptiveWindMouse`（`L136-257`）被 `action.py:24,199,647` 直接复用。 | `AsyncActionExecutor`（`L260-503`）目前仅测试使用（见第 6 章争议项）。 |
| [`core/infra/hotkey_manager.py`](file:///a:/working/core/infra/hotkey_manager.py) | 137 | `SystemHotkeyManager`（`L40-137`）独立 Win32 消息泵线程，已接入 `gui/ipc_console.py:489-506`（`F8` 暂停、`F9` 抓拍、`Shift+Esc` 熔断）。 | — |

> **跨仓 `A:\YOLO` 依赖核查**：主运行链通过 `config.ensure_environment()` 导入 [`core/perception/metric_engine.py:12`](file:///a:/working/core/perception/metric_engine.py#L12)（`deep_metric.metric_engine.DeepMetricEngine, imread_unicode`）、[`core/perception/ocr_engine.py:16`](file:///a:/working/core/perception/ocr_engine.py#L16)（`rapid_ocr.ocr_engine.RapidOCREngine, safe_read_image`）、`ultralytics.YOLO`（权重 `best.pt` / `best.onnx`）并共享读写 `A:\YOLO\deep_metric\gallery\character_alias.json`；`training.train_weighted` 仅在 `tests/` 中被验证，非生产运行时依赖。

#### 3. 视觉感知与遥测子系统 (`core/perception/` & `core/telemetry/`)

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/perception/__init__.py`](file:///a:/working/core/perception/__init__.py) | 45 | 导出识别器、渲染器、外部度量与 OCR 门面符号。 | — |
| [`core/perception/metric_engine.py`](file:///a:/working/core/perception/metric_engine.py) | 14 | 桥接 `A:\YOLO\deep_metric\metric_engine.py`。 | — |
| [`core/perception/ocr_engine.py`](file:///a:/working/core/perception/ocr_engine.py) | 34 | 桥接 `RapidOCREngine` 并提供线程安全单例 `get_shared_ocr_engine`（`L25-31`）。 | — |
| [`core/perception/html_reporter.py`](file:///a:/working/core/perception/html_reporter.py) | 128 | `generate_html_report`（已做 `html.escape`）与 `print_terminal_summary`（`main.py --now` 消费）。 | — |
| [`core/perception/visualizer.py`](file:///a:/working/core/perception/visualizer.py) | 493 | `COLOR_PALETTE`（15 类，`L17-33`）、`ChineseLabelDrawer`（`L143-272`）、`render_full_annotations`（`L291-388`）、双联比对卡（`L391-493`）。 | — |
| [`core/perception/recognizer.py`](file:///a:/working/core/perception/recognizer.py) | 1633 | `CLASS_NAMES`/`CLASS_CN_NAMES`（15 类，`L45-79`）、`parse_population_text`/`parse_ocr_decision`/`encode_frame_to_bytes_io`、`LiveGameRecognizer` 主识别循环（`recognize`, `count_detections`, `process_and_identify`, `capture_frame`, `switch_device`, `release`）。 | ① `estimate_star_from_roi`（`L1325-1361`）：HSV 金/银星级视觉估计预留，待配合 `DiscrepancyArbiter` 接入；<br>② `recognize_rois_ocr`（`L1246-1323`）：批量 Det-skip 局部 OCR 封装预留；<br>③ `is_static_frame`/`skip_if_static`（`L743-788`）：静态帧跳过 YOLO 推理通道预留；<br>④ `A:\YOLO\deep_metric\gallery\partners\`（11 张切片）：当前 `slot_partner` 仅走 OCR，待按需接入度量检索。 |
| [`core/telemetry/combat_analytics.py`](file:///a:/working/core/telemetry/combat_analytics.py) | 219 | `CombatTelemetryCollector`（`record_round_snapshot`, `complete_match`, `compute_analytics`, `export_json`, `export_html_report`），已接入 `arbiter.py`、`runner.py`、`settlement_node.py`。 | `record_star_upgrade`（`L77-85`）目前仅单测调用，待生产升星路径上报；**缺 `report_exporter.py` 导致 GUI 导出报错（见第 4 章修复点）**。 |

#### 4. 赛季资产与编解码子系统 (`core/season/`)

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/season/__init__.py`](file:///a:/working/core/season/__init__.py) | 40 | 聚合导出赛季管理器、Schema、匹配器、推荐器。 | — |
| [`core/season/schema.py`](file:///a:/working/core/season/schema.py) | 225 | Pydantic V2 强类型数据模型（`CharacterConfig`..`SeasonManifest`）。 | `BondInteractionMode.MODAL_SELECTION/TARGET_ALLY_UNIT`（`L28-32`）、`EmpowermentConfig.bond_row_preference`（`L38-41`）、`SeasonRulesConfig.high_cost_support_roles`/`partners`/`bond_special_interactions`（`L170-212`）为强类型扩展契约预留。 |
| [`core/season/dynamic_schema.py`](file:///a:/working/core/season/dynamic_schema.py) | 90 | 两层解耦表：`StaticSynergyDefinition`、`StaticChampionData`、`ActiveSynergyState` 驱动 `DynamicSynergyEngine`。 | `StatModifier` / `stat_bonuses`（`L24-36`）为羁绊数值乘区预留；`LiveDynamicStateTables`（`L79-90`）为后续模型化宏观状态预留。 |
| [`core/season/manager.py`](file:///a:/working/core/season/manager.py) | 975 | `SeasonAssetManager` 原子分段加载（`season_2`：61 角色、29 羁绊、126 装备、55 配方、375 策略/环境卡）、`normalize_equipment_variant_name`、`resolve_character_name`/`resolve_equipment_name`（4096 缓存）、装备分类/配方/羁绊交互/静态底表导出。 | `_load_bonds` 尚未把 `bond_special_interactions.interaction_mode` 回填进 `BondConfig`；`_load_characters` 尚未读取 `EmpowermentConfig.bond_row_preference`。 |
| [`core/season/fuzzy_matcher.py`](file:///a:/working/core/season/fuzzy_matcher.py) | 319 | `FuzzyCardMatcher` 四阶段模糊对齐、`ProtagonistHaloMatcher`（已加载 82 条权重）、`extract_stage_code`、`load_stage_schedule`（带 `mtime` 缓存）。 | `load_stage_schedule`（`L289-319`）返回 `supply_stages` / `boss_stages` / `encounter_stages`，后两者尚未被 `scorer.py` 消费（有效预留）。 |
| [`core/season/environment_matcher.py`](file:///a:/working/core/season/environment_matcher.py) & [`strategy_matcher.py`](file:///a:/working/core/season/strategy_matcher.py) | 19+19 | `EnvironmentMatcher`、`StrategyMatcher` 特化包装。 | — |
| [`core/season/lineup_codec.py`](file:///a:/working/core/season/lineup_codec.py) | 670 | `UserAccountProfile.load()` 已在启动时接入 `CurrencyWarPolicyEngine` 与 `arbiter.py`（当前模板状态下零侵入返回 `1.0`）。 | `LineupCodec`（Base64+CRC32）、`TacticalBlueprint`、`StrategyImportHub`（`L90-658`）均已实现并通过测试，待接入 GUI/主循环（注：角色本体/关键星魂暂不作为通用打分要点）。 |
| [`core/season/recommender.py`](file:///a:/working/core/season/recommender.py) & [`season_4_7.py`](file:///a:/working/core/season/season_4_7.py) | 361+84 | `Recommender` 服务 `web/server.py` 与 `main.py --status`；`build_season_4_7_dataset()` 服务 `arbiter.py:415`。 | 二者均存在与新架构职责重叠/胶水冗余，见第 6 章待确认清单。 |

#### 5. 战术决策与棋盘台账子系统 (`core/decision/`)

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/decision/__init__.py`](file:///a:/working/core/decision/__init__.py) | 54 | 决策层公共符号导出。 | — |
| [`core/decision/economy_willingness.py`](file:///a:/working/core/decision/economy_willingness.py) | 129 | `get_spend_willingness`、`check_gold_intention` 阶梯消费意愿。 | — |
| [`core/decision/placement_engine.py`](file:///a:/working/core/decision/placement_engine.py) | 198 | `PlacementManager.classify_field_slots`（60px 聚类、脚下装备扫描、前后排切分）。 | — |
| [`core/decision/dynamic_synergy_engine.py`](file:///a:/working/core/decision/dynamic_synergy_engine.py) | 371 | `DynamicSynergyEngine.evaluate_board`（4 级根去重、星徽、阿哈欢愉 +1 通配符、39µs 级重算），已由 `arbiter.py:416,449` 联动台账。 | `BoardStateEventBus`（`L50-84`）、`register_hero_root`（`L140-143`）、`set_wildcard_bonus`（`L150-153`）、`set_empowered_synergy_roles`（`L155-170`）均属有效反应式/神迹扩展口。 |
| [`core/decision/special_overrides.py`](file:///a:/working/core/decision/special_overrides.py) | 577 | `SpecialOverrideRegistry`、`SpecialOverrideContext`、`ResolvedSpecialOverrides`、`register_{partner,environment,strategy}_hook`，已接入 `arbiter.py:301-349`。 | `data/special_overrides.yaml` 当前 `rules: []`，待用户按 U6 填入规则或注册 Python Hook。 |
| [`core/decision/board_ledger.py`](file:///a:/working/core/decision/board_ledger.py) | 1398 | **实际生产驱动台账**：`FieldSlotState`/`BenchSlotState`/`ItemSlotState`/`SlotContainer`、`sync_from_perception`、`record_deploy`/`record_field_swap`/`record_shop_sell`（含阿哈双区硬熔断 `L743-749`）/`record_shop_buy`、`TWIN_UNIT_GROUPS` 双生人口去重（`L242-269,1034`）、`empowered_synergy_roles`、快照序列化。 | `# TODO(视觉配装匹配预留)`（`L1003`）：待视觉装备匹配稳定后替代拖拽记忆；`record_star_upgrade` / `can_upgrade` 为星级事件上行预留接口。 |
| [`core/decision/currency_war_policy.py`](file:///a:/working/core/decision/currency_war_policy.py) | 2543 | **主决策大脑**：别名解析、主/副羁绊与个性化评分、算子与特殊覆写融合、`plan_shop_decision`、`plan_supply_decision`、`evaluate_combat_action_bidding`（Tier 0.5~7.0）、备战席淘汰与冷却防抖。 | `sync_empowered_synergy_roles`、`set_account_profile`、`set_tempo_mode`、`set_high_cost_support_roles`（`L743-791`）为策略扩展接口；`calculate_interest_tier`（`L586-593`）待确认是否启用。 |
| [`core/decision/equipment_engine.py`](file:///a:/working/core/decision/equipment_engine.py) | 1312 | `EquipmentManager` 知识库与分类函数、双帧校验 `verify_bag_item_stability`、弹回黑名单、英雄已穿戴记忆、`plan_equipment_actions`（Tier 5.2a）。 | `# TODO(视觉配装匹配预留)`（`L660-663`）；`apply_character_equipment_overrides`（`L398-427`）供蓝图/特殊覆写动态注入推荐装。 |
| [`core/decision/equipment_reforge_engine.py`](file:///a:/working/core/decision/equipment_reforge_engine.py) | 774 | `EquipmentReforgeEngine.plan_reforge_and_detachment` 与 `optimal_item_assignment_dp` 已接入 Tier 5.2b（拆装扳手空槽 $\ge 2$ 守卫与冶金炉重铸）。 | `SynthesisMatrixCompiler`（`L49-139`）与 `solve_three_pool_equipment_plan`（`L352-763`）待决定是否合入主配装链路。 |
| [`core/decision/production_board_ledger.py`](file:///a:/working/core/decision/production_board_ledger.py) / [`dag_pipeline.py`](file:///a:/working/core/decision/dag_pipeline.py) / [`reroll_policy_plugin.py`](file:///a:/working/core/decision/reroll_policy_plugin.py) | 796 / 263 / 268 | `production_board_ledger` 提供 `StarLevel`/`SpecialEntityTrait`/`DiscrepancyArbiter` 被 `board_ledger.py` 引用；`reroll_policy_plugin` 为 `--reroll`/`--pick-strategy` CLI 入口。 | `ProductionStarAwareLedger` 本体、`DAGPipeline` 及 `reroll_policy_plugin` 内重复的 3 选 1 评估函数均未入主对局循环，见第 6 章。 |

#### 6. 状态机仲裁与流程编排子系统 (`core/state_machine/`)

| 模块路径 | 行数 | (A) 已生效核心部分 | (B) 有效链路内未完成 / 预留扩展口 |
| :--- | :---: | :--- | :--- |
| [`core/state_machine/base.py`](file:///a:/working/core/state_machine/base.py) | 73 | 13 个 `StateID`（`LOBBY`..`SPECIAL_MULTI_SELECT`..`UNKNOWN`）、`ActionResult`、`BaseStateNode`。 | — |
| [`core/state_machine/context.py`](file:///a:/working/core/state_machine/context.py) | 225 | `PerceptionContext` 载体、`get_unique_cards` 2D 去重缓存。 | — |
| [`core/state_machine/scorer.py`](file:///a:/working/core/state_machine/scorer.py) | 917 | 15 类 `ALL_TARGET_CLASSES`、`MultiModalScorer.evaluate_state`（含修补1 `LOBBY`、修补2 忽略 `slot_partner`、修补5 `SUPPLY` 合并 `ARMAMENT_BOX`）。 | `stage_schedule.json` 仅接入 `supply_stages`（`L820-822`），`boss_stages` / `encounter_stages` 待按需扩展接入；待新增「幕后/幕间茶歇」YOLO 类别融入 `SETTLEMENT`（状态 0）。 |
| [`core/state_machine/arbiter.py`](file:///a:/working/core/state_machine/arbiter.py) | 512 | `StarStateMachine`（L1 一致性门禁、6 帧防卡死放行、同状态 2 帧放行、`SpecialOverrideRegistry` 同步）与 `build_currency_war_state_machine`（注册 12 个业务节点，绑定台账监听器）。 | — |
| [`core/state_machine/match_state.py`](file:///a:/working/core/state_machine/match_state.py) & [`session_store.py`](file:///a:/working/core/state_machine/session_store.py) | 557 + 1202 | `GLOBAL_MATCH_STATE`（`hp`/`stage`/`partner`/`env`/`strategies`/场上羁绊实时镜像）与 `MatchSessionStore`（原子快照 + JSONL 事件 + `MinimalMatchState` + `RuntimePolicyModifiers`）。 | 两者断点恢复/单向 SSOT 存在交叉覆盖风险，需按第 3/4 章方案收口。 |
| [`core/state_machine/runner.py`](file:///a:/working/core/state_machine/runner.py) | 734 | `CurrencyWarGameRunner`（常驻抓图、生命周期锁、16x MAD 视觉等待、修补4 `btn_auto_battle` 按 V 门禁、修补8 `UNKNOWN` 12s 不盲点只截图落盘 `captures/bad_cases/`）。 | — |
| [`core/state_machine/nodes/`](file:///a:/working/core/state_machine/nodes/__init__.py)（13 个文件） | — | `combat_node` (含 `LobbyStateNode`)、`shop_node`、`supply_node`、`armament_node`、`encounter_node`、`env_select_node`、`strategy_select_node`、`dialogue_node`、`protagonist_node` (含修补6 允许阿哈)、`settlement_node` (含修补7 整局清表)、`shared_helpers` (含修补3 环境1次/策略3全点刷新)。 | `special_multi_select_node.py` 中 **① `danheng_bond_select`**（`L658-755`，配置 `TODO_丹恒羁绊1..4` 自动过滤，填表即活）、**② `chimera_garden`**（`L769-904`，配置 `TODO_奇美拉1..2` 自动过滤，填表即活）、**③ `_save_unknown_modal_sample`**（`L178-208` 10s 限流采集未知弹窗样本）、**④ `_BG_BATTLE_EXCLUDE_KEYWORDS` 中的 `"幕间茶歇"`**（`L45`，待新 YOLO 融入状态 0）均属于**有效链路内预留/未完成代码，严禁误删**。 |
| [`core/state_machine/subtasks/`](file:///a:/working/core/state_machine/subtasks/__init__.py)（5 个文件） | — | `interaction.py`、`ocr_guards.py`、`similarity.py`、`base.py`。 | `BaseSubTask`（`base.py:14`）无子类，仅作历史抽象基类与契约导出保留。 |

#### 7. 表现层与运维工具链 (`gui/`、`web/`、`tools/`) 跨模块核查要点

- **`gui/`（14 个文件）**：PyQt6 控制台主链为 [`gui/ipc_console.py`](file:///a:/working/gui/ipc_console.py)、[`gui/backend_bridge.py`](file:///a:/working/gui/backend_bridge.py)、[`gui/ipc_panels.py`](file:///a:/working/gui/ipc_panels.py)、[`gui/ipc_hud.py`](file:///a:/working/gui/ipc_hud.py)、[`gui/tray_manager.py`](file:///a:/working/gui/tray_manager.py)（[`gui/app.py`](file:///a:/working/gui/app.py) 等 CustomTkinter 文件为历史兼容导出）。核查发现 4 处跨层断层：
  1. `gui/ipc_panels.py:65` 导入不存在的 `core.telemetry.report_exporter.ReportExporter`，导致 Tab5 与托盘战报导出按钮永久报错不可用；
  2. `gui/backend_bridge.py:518-560` 手写 `_compute_bonds_from_season` 未复用 `DynamicSynergyEngine`，且 `L537` 读 `b_def.tiers`（实际应为 `breakpoints`）、`L786-788` 读 `c_def.multi_bonds` 元素 `.name` 与 `c_def.single_bond.name`（实际为 `List[str]` 与 `independent_bond`）；
  3. `gui/backend_bridge.py:737,741` 将 `state_payload["stage"]` 赋为状态英文名且 `"round"` 硬编码为 `1`；`gui/backend_bridge.py:223-256` `SettingsAdapter` 遗漏 `"vision": VisionSettings`；
  4. `gui/ipc_console.py:645-693` 单步模式自建隔离 `_step_runtime`，与 `EngineRunner` 台账脱节。
- **`web/`（3 个文件）**：[`web/server.py`](file:///a:/working/web/server.py) 与 [`web/studio_io.py`](file:///a:/working/web/studio_io.py) 重复实现目录探测与原子 JSON 读写；且 `studio_io.py:79,86` 错写 `assets/seasons/<season>/season_rules.yaml`（漏 `/data/`）；Web 助手接口仍依赖旧 `Recommender` 与 `currency_war_data.json`。
- **`tools/`（24 个文件）**：`tuners/generate_environment_tuner.py`、`tuners/run_alias_tuner.py`、`builders/export_equipment_tree.py` 只写 `data/` 不同步 `assets/seasons/season_2/data/`，造成双目录内容分叉。

---

### 1.2 文档与代码现状差异对照表

| 文档位置 | 文档描述 | 代码与数据实测现状 |
| :--- | :--- | :--- |
| [`README.md`](file:///a:/working/README.md#L183), [`architecture_overview.md`](file:///a:/working/docs/architecture_overview.md#L30) | YOLO 10 分类；`StateID` 共 12 个；`nodes/` 11 个、`subtasks/` 4 个；存在 `core/tobeAchived.py` | 实码已升级为 **15 分类**（[`scorer.py`](file:///a:/working/core/state_machine/scorer.py#L14-L30)）；**13 个 `StateID`**（新增 `SPECIAL_MULTI_SELECT`，[`base.py`](file:///a:/working/core/state_machine/base.py#L10-L24)）；`nodes/` 13 个文件、`subtasks/` 5 个文件；`core/tobeAchived.py` 已删除 |
| [`README.md`](file:///a:/working/README.md#L37), [`architecture_overview.md`](file:///a:/working/docs/architecture_overview.md#L34) | 主运行态由 `DAGPipeline` + `ProductionStarAwareLedger` + `BoardStateEventBus` 驱动 | 主对局状态机实际由 `StarStateMachine` + `BoardLedger` 驱动；`ProductionStarAwareLedger` 仅在 [`arbiter.py`](file:///a:/working/core/state_machine/arbiter.py#L417) 挂空壳；`DAGPipeline` 仅存在单测中 |
| [`README.md`](file:///a:/working/README.md#L106-L110), [`architecture_overview.md`](file:///a:/working/docs/architecture_overview.md#L38) | 热键：`F7` 暂停、`F8` 抓拍、`F9` HUD 切换、`Shift+Esc` 熔断 | [`hotkey_manager.py`](file:///a:/working/core/infra/hotkey_manager.py#L44-L46) 与 [`ipc_console.py`](file:///a:/working/gui/ipc_console.py#L494-L504) 实际注册：`F8` 暂停、`F9` 抓拍、`Shift+Esc` 熔断（无 `F7` 与 HUD 热键） |
| [`README.md`](file:///a:/working/README.md#L193), [`architecture_overview.md`](file:///a:/working/docs/architecture_overview.md#L67) | `core/season/season_4_7.py` 包含 `ProtagonistHaloEvaluator` | [`season_4_7.py`](file:///a:/working/core/season/season_4_7.py) 仅 84 行，不含 `ProtagonistHaloEvaluator`；主角光环由 [`protagonist_node.py`](file:///a:/working/core/state_machine/nodes/protagonist_node.py) + [`ProtagonistHaloMatcher`](file:///a:/working/core/season/fuzzy_matcher.py#L251-L272) 实现 |
| [`README.md`](file:///a:/working/README.md#L197-L198) | `StrategyMatcher` 335/334 条、`EnvironmentMatcher` 82 条 | 实测 `investment_strategy_weights.json` **304** 条，`sr_wiki_investment_environments.json` **72** 条，`investment_environment_weights.json` **71** 条 |
| [`docs/settings_guide.md`](file:///a:/working/docs/settings_guide.md#L8) | 14 大配置分组；含 `OCRSettings.ocr_timeout`、`MouseSettings.urgency_mu`/`max_step` 等、`DeepMetricSettings.backbone='mobilenet_v3'` | [`core/settings.py`](file:///a:/working/core/settings.py#L88-L346) 实为 **15** 个 Dataclass；`ocr_timeout` 与 `MouseSettings` 轨迹物理参数已从 `settings.py` 移除（仅 `async_action_executor.py:157-164` 用 `getattr` 读空回退）；`DeepMetricSettings.backbone` 默认实为 `'dinov2'` / `384` |
| [`docs/state_diagrams/`](file:///a:/working/docs/state_diagrams) | 9 张 PNG（含独立 `armament_box.png`） | 缺 `DIALOGUE`、`PROTAGONIST_SELECT`、`SPECIAL_MULTI_SELECT` 图；且实码中 `ARMAMENT_BOX` 已合并至 `SUPPLY`（[`scorer.py`](file:///a:/working/core/state_machine/scorer.py#L800-L802)） |
| [`docs/USER_FILL_TEMPLATES.md`](file:///a:/working/docs/USER_FILL_TEMPLATES.md#L125), [`AUDIT_REPORT_AND_ROADMAP.md`](file:///a:/working/docs/AUDIT_REPORT_AND_ROADMAP.md#L19) | 指向 `assets/seasons/season_2/season_rules.yaml`；声称 189 件装备、`stage_schedule`/`protagonist_halo_weights` 为空桩 | 实际规则在 `data/season_rules.yaml` 与 `assets/seasons/season_2/data/season_rules.yaml`（且两份 `partners` 已分叉）；`data/equipment.json` 为 **126** 件；`protagonist_halo_weights.json` 已填 **82** 条、`partner_variants.json` 已填 **49** 条、`stage_schedule.json` 已填 3/3/3 阶段 |
| [`core/__init__.py`](file:///a:/working/core/__init__.py#L5-L10) | 描述“5 大领域子系统” | 实已新增第 6 子系统 `core/telemetry/` |

---

## 第 2 章 「足够简洁、无需改造」模块白名单（Keep As-Is）

以下模块职责单一、内聚度高、无热路径性能障碍且与主链路耦合清晰，**原则上保持原样、不做结构性拆分**（仅按需跟随全局规则做极小点修如导入/注释对齐）：

| 子系统 | 模块路径 | 行数 | Keep As-Is 理由 |
| :--- | :--- | :---: | :--- |
| **infra** | [`core/infra/__init__.py`](file:///a:/working/core/infra/__init__.py) | 58 | 纯聚合导出入口 |
| **infra** | [`core/infra/config.py`](file:///a:/working/core/infra/config.py) | 144 | 路径探测与环境变量优先级清晰稳定 |
| **infra** | [`core/infra/elevation.py`](file:///a:/working/core/infra/elevation.py) | 129 | UAC/DPI/线程桌面句柄管理简洁闭环（仅补全无副作用初始化约束） |
| **infra** | [`core/infra/hotkey_manager.py`](file:///a:/working/core/infra/hotkey_manager.py) | 137 | 独立 Win32 热键守护线程，职责纯净（仅需明确 `F7/F8/F9` 映射口径） |
| **perception** | [`core/perception/__init__.py`](file:///a:/working/core/perception/__init__.py) | 45 | 纯包导出 |
| **perception** | [`core/perception/metric_engine.py`](file:///a:/working/core/perception/metric_engine.py) | 14 | `A:\YOLO` DeepMetric 薄门面 |
| **perception** | [`core/perception/ocr_engine.py`](file:///a:/working/core/perception/ocr_engine.py) | 34 | `A:\YOLO` RapidOCR 薄门面 + `get_shared_ocr_engine` 线程安全单例 |
| **perception** | [`core/perception/html_reporter.py`](file:///a:/working/core/perception/html_reporter.py) | 128 | 诊断 HTML 与终端摘要生成，独立无耦合 |
| **season** | [`core/season/__init__.py`](file:///a:/working/core/season/__init__.py) | 40 | 纯包导出 |
| **season** | [`core/season/environment_matcher.py`](file:///a:/working/core/season/environment_matcher.py) | 19 | 极简 `FuzzyCardMatcher` 特化子类 |
| **season** | [`core/season/strategy_matcher.py`](file:///a:/working/core/season/strategy_matcher.py) | 19 | 极简 `FuzzyCardMatcher` 特化子类 |
| **season** | [`core/season/schema.py`](file:///a:/working/core/season/schema.py) | 225 | 纯 Pydantic 静态契约定义（仅对齐 `season_id` 默认常量） |
| **season** | [`core/season/dynamic_schema.py`](file:///a:/working/core/season/dynamic_schema.py) | 90 | 纯 Pydantic 动态羁绊与状态表契约定义 |
| **decision** | [`core/decision/__init__.py`](file:///a:/working/core/decision/__init__.py) | 54 | 决策子包聚合导出 |
| **decision** | [`core/decision/economy_willingness.py`](file:///a:/working/core/decision/economy_willingness.py) | 129 | 阶梯消费意愿纯函数，逻辑精炼且多处复用 |
| **decision** | [`core/decision/placement_engine.py`](file:///a:/working/core/decision/placement_engine.py) | 198 | 几何槽位聚类与脚下装备归属判定，内聚度高 |
| **decision** | [`core/decision/dynamic_synergy_engine.py`](file:///a:/working/core/decision/dynamic_synergy_engine.py) | 371 | 4 级去重、星徽、通配符与微秒级缓存设计优良，保留全部扩展口 |
| **decision** | [`core/decision/special_overrides.py`](file:///a:/working/core/decision/special_overrides.py) | 577 | 声明式规则 + Hook 扩展机制完整内聚（配合第 4 章热路径缓存优化调用侧即可） |
| **state_machine** | [`core/state_machine/base.py`](file:///a:/working/core/state_machine/base.py) | 73 | 枚举与基类极简稳定 |
| **state_machine** | [`core/state_machine/context.py`](file:///a:/working/core/state_machine/context.py) | 225 | 单帧上下文载体 + 2D 去重缓存 |
| **state_machine** | [`core/state_machine/subtasks/`](file:///a:/working/core/state_machine/subtasks/__init__.py)（5 个文件） | 470 | `base`/`interaction`/`ocr_guards`/`similarity`/`__init__`，原子职责明确（仅让 `shared_helpers` 下沉复用 `ocr_guards`） |
| **state_machine** | [`core/state_machine/nodes/env_select_node.py`](file:///a:/working/core/state_machine/nodes/env_select_node.py) | 49 | 轻量节点包装，委托三选一调度 |
| **state_machine** | [`core/state_machine/nodes/strategy_select_node.py`](file:///a:/working/core/state_machine/nodes/strategy_select_node.py) | 49 | 轻量节点包装，委托三选一调度 |
| **state_machine** | [`core/state_machine/nodes/encounter_node.py`](file:///a:/working/core/state_machine/nodes/encounter_node.py) | 83 | 遭遇事件选卡，逻辑简洁直白 |
| **state_machine** | [`core/state_machine/nodes/settlement_node.py`](file:///a:/working/core/state_machine/nodes/settlement_node.py) | 97 | 结算点击与清理触发，结构简洁（仅需修复调用 `board_ledger.reset_for_new_match` 缺口与重命名语义冲突） |
| **state_machine** | [`core/state_machine/nodes/supply_node.py`](file:///a:/working/core/state_machine/nodes/supply_node.py) | 163 | 补给与军备箱合流入口，清晰明确 |
| **state_machine** | [`core/state_machine/nodes/armament_node.py`](file:///a:/working/core/state_machine/nodes/armament_node.py) | 191 | 装备自选评分（仅可复用 `supply_planner` 公共评分公式，无需拆分文件） |

---

## 第 3 章 核心臃肿/高耦合模块拆分与模块化改造方案

> **通用 Facade 向后兼容导出契约（铁律）**：
> 1. 所有拆分出的内部子模块放置在对应子包的私有/内部子包或同级内部模块（如 `core/decision/_policy/`、`core/perception/_recognizer/`），**原文件路径必须作为 Facade 门面保留**；
> 2. 所有 [`core/__init__.py`](file:///a:/working/core/__init__.py)、[`core/decision/__init__.py`](file:///a:/working/core/decision/__init__.py)、[`core/state_machine/__init__.py`](file:///a:/working/core/state_machine/__init__.py) 及 [`tests/contract/test_public_api.py`](file:///a:/working/tests/contract/test_public_api.py) 声明的**类名、函数名、方法签名、构造参数与 `__all__` 符号 100% 原样保留并重导出**；
> 3. **严禁重新引入** `test_removed_legacy_aliases_absent`（[`test_public_api.py:159-176`](file:///a:/working/tests/contract/test_public_api.py#L159-L176)）中明文禁止的 11 个历史冗余别名（`get_yolo_dir`, `YOLO_DIR`, `ModelActionInterface`, `check_kill_switch`, `StarAwareBoardLedger`, `CANDIDATE_MAIN_BONDS`, `EquipmentEngine`, `FUNCTIONAL_ITEMS`, `RerollPolicyPlugin`, `StateMachineContext`, `MainStateMachine`）。

### 3.1 `currency_war_policy.py`（2,543 行 → Facade + 5 个内聚子模块）

- **改造目标**：保留 [`core/decision/currency_war_policy.py`](file:///a:/working/core/decision/currency_war_policy.py) 中的 `CurrencyWarPolicyEngine` 类及全部现有方法签名作为薄 Facade（推荐通过组合私有协作者或 Mixin 委托，并在 `__init__` 初始化共享状态），内部按五大职责拆分至 `core/decision/_policy/`。
- **内部重复清理点（零语义变更）**：合并 `plan_shop_decision` 中 `reroll_cost == 0`（`L1387-1403`）与常规分支（`L1405-1425`）的重复计算；统一 `sell_pos`（`L1047-1052` vs `L1987-1992`）、`eval_stage`（`L1181-1185` vs `L1915-1919`）、`protected_roles`（`L1806-1809` vs `L1931-1934`）及 `_is_role_forbidden_override`/`_is_role_preferred_override`（`L632-652`）辅助函数；统一 `plan_supply_decision` 默认阈值 `150.0` 与 `SupplyStateNode` 的 `110.0`（以常量/参数显式对齐）；清理 `_click_Key_counts` 命名大小写混杂。

| 原位置 (`currency_war_policy.py`) | 符号清单 | 目标子模块 (`core/decision/_policy/`) | Facade 导出与兼容性 |
| :--- | :--- | :--- | :--- |
| `L46-91, 149-337, 423-462, 920-944, 1428-1433` | `_normalize_name_key`, `_load_same_hero_equiv_groups`, `_read_json`, `_is_special_protected_unit`, `_auto_load_account_profile`, `_load_default_high_cost_support_roles`, `_load_data_weights`, `reload_weights`, `resolve_role_name`, `_resolve_role_name_uncached`, `_is_non_character_label`, `_get_same_character_keys`, `is_same_character`, `_extract_unit_raw_name`, `is_known_character`, `is_placeholder_unit`, `get_character_bonds`, `get_role_position_type`, `is_front_row_role`, `get_character_cost` | `registry.py` (`PolicyRegistry`) | `CurrencyWarPolicyEngine` 原样暴露全部公私方法与属性（含 `client_override_*`、`main_bond` 等），`core.decision` 仅导出 `CurrencyWarPolicyEngine` |
| `L464-918, 946-1002` | `get_bond_base_weight`, `roll_main_bond`, `sync_active_synergies`, `derive_main_bond`, `roll_secondary_bond`, `calculate_interest_tier`, `get_interest_tier`, `get_effective_*`, `_is_role_*_override`, `calculate_role_score`, `apply_runtime_modifiers`, `apply_special_overrides`, `sync_empowered_synergy_roles`, `_score_role_effective`, `set_account_profile`, `set_tempo_mode`, `tempo_tag`, `set_high_cost_support_roles`, `is_designated_high_cost_support`, `evaluate_personalized_role_score`, `is_qualified_support`, `get_protected_support_names`, `get_spend_willingness`, `check_gold_intention` | `synergy_scorer.py` (`SynergyScorer`) | 同名方法保留在 `CurrencyWarPolicyEngine`，委托给 `self._scorer`；`calculate_interest_tier` / `get_interest_tier` 保持测试契约不删 |
| `L1004-1426` | `plan_shop_decision` + 内部提取的 `_resolve_sell_anchor`、`_evaluate_shop_refresh_or_exp` | `shop_planner.py` (`ShopPlanner`) | `CurrencyWarPolicyEngine.plan_shop_decision` 签名与返回字典键完全不变 |
| `L1435-1730` | `_score_supply_item`, `plan_supply_decision` | `supply_planner.py` (`SupplyPlanner`) | `CurrencyWarPolicyEngine.plan_supply_decision` 委托调用，同时供 `armament_node.py` 共享 `_score_supply_item` 核心公式 |
| `L340-421, 1732-2538` | `_cell_grid`, `_reset_click_tracking`, `_click_allowed`, `_is_click_on_cooldown`, `_drag_allowed`, `is_bench_full`, `get_eviction_candidate`, `evaluate_combat_action_bidding` | `combat_bidding.py` (`CombatBidder`) | `CurrencyWarPolicyEngine` 保留全部冷却状态字典与方法委托 |

---

### 3.2 `recognizer.py`（1,633 行 → Facade + 4 个感知引擎子模块）

- **改造目标**：保留 [`core/perception/recognizer.py`](file:///a:/working/core/perception/recognizer.py) 中的 `LiveGameRecognizer`（构造签名含 `enable_metric`, `enable_ocr`）、`CLASS_NAMES`、`CLASS_CN_NAMES`、`COLOR_PALETTE`、`ChineseLabelDrawer`、`parse_population_text`、`parse_ocr_decision`、`encode_frame_to_bytes_io`、`main`，内部拆分为 4 个专注子模块至 `core/perception/_recognizer/`。
- **关键修复项**：① 修复 `prefer_onnx=False` 在 `L407-410, 518-520` 被 `or True` 强制覆写的 Bug；② 将 `process_and_identify`（`L1466-1509`）中 `deep_metric_ms`、`ocr_infer_ms`、`yolo_infer_ms` 真实分段计时输出（不再硬编码 `0.0`）；③ 为 `_roi_ocr_memo`、`_slot_metric_memo`、`_last_frame_gray_thumb`、`_last_recognition_result` 加 `RLock` 且返回深拷贝或只读视图；④ 修正哈希采样仅用单绿色通道 `[..., 1]` 导致的红/蓝边框漏敏感风险（改为 RGB 全通道降采样哈希）。

| 原位置 (`recognizer.py`) | 符号清单 | 目标子模块 (`core/perception/_recognizer/`) | Facade 导出与兼容性 |
| :--- | :--- | :--- | :--- |
| `L45-118, 257-425, 502-531, 644-756, 1405-1450, 1592-1597` | `CLASS_NAMES`, `CLASS_CN_NAMES`, `OCR_ENABLED_CLASSES`, `_resolve_device_str`, `_resolve_backbone_name`, `btn_battle_conf`, `_has_cuda`, `_init_model`, `switch_device`, `_init_capture`, `_inference_ctx`, `_iter_yolo_boxes`, `count_detections`, `_downsample_gray_thumb`, `is_static_frame`, `capture_frame`, `release` | `yolo_runtime.py` (`YoloRuntime`) | `LiveGameRecognizer` 持有 `self._yolo_runtime`，所有外部读取的 `CLASS_NAMES`、`COLOR_PALETTE`、`ChineseLabelDrawer`、`LiveGameRecognizer` 方法签名 100% 保留 |
| `L119-239, 488-500, 533-642, 1047-1244, 1246-1323` | `_clean_numeric_tokens`, `_is_single_line_flat_box`, `parse_population_text`, `parse_ocr_decision`, `_init_ocr_engine`, `_call_ocr_single`, `_compute_ocr_cache_key`, `_ocr_roi_cached`, 各类 `OCR` 分支与 `recognize_rois_ocr` (B 类保留) | `slot_ocr_pipeline.py` (`SlotOcrPipeline`) | `parse_population_text`, `parse_ocr_decision` 从 `recognizer.py` 原名重导出；`recognize_rois_ocr` 保留作批量接口 |
| `L426-486, 826-1046, 1325-1361` | `_init_metric_engine`, `_sync_metric_config`, 槽位与装备向量批量检索及 `_slot_metric_memo`、预留视觉星级估计 `estimate_star_from_roi` (B 类保留) | `slot_metric_matcher.py` (`SlotMetricMatcher`) | `LiveGameRecognizer.estimate_star_from_roi` 保留在 Facade 上；透传 `DeepMetricSettings` 剪枝参数 |
| `L242-254, 1363-1403, 1452-1590` | `encode_frame_to_bytes_io`, `draw_detections` (仅旧 GUI 调用，保留兼容), `_render_full_annotations`, `process_and_identify` | `frame_reporter.py` (`FrameReporter`) | `encode_frame_to_bytes_io`、`LiveGameRecognizer.process_and_identify` 签名及返回字典结构保持不变（仅修正分段计时真实数值） |

---

### 3.3 `board_ledger.py`（1,398 行）+ `production_board_ledger.py`（796 行）关系重构

- **现状痛点**：生产主链路 `arbiter.py`、所有 `nodes/` 及 `currency_war_policy.py` 全部实际操作 [`board_ledger.py`](file:///a:/working/core/decision/board_ledger.py)，而 `board_ledger.py:18-22` 却反向从尚未接通主链的 [`production_board_ledger.py`](file:///a:/working/core/decision/production_board_ledger.py) 导入 `DiscrepancyArbiter, SpecialEntityTrait, StarLevel`；同时 `settlement_node.py:83` 调用 `board_ledger.reset_for_new_match()`，但 `BoardLedger` 仅有 `clear()` 而无此方法。
- **改造方案（消除反向依赖 + 分离模型/同步/快照 + 双轨清晰边界）**：

| 原文件与位置 | 符号清单 | 目标子模块 (`core/decision/_ledger/`) | Facade 导出与兼容性 |
| :--- | :--- | :--- | :--- |
| `production_board_ledger.py:25-51` + `board_ledger.py:28-269` | `StarLevel`, `SpecialEntityTrait`, `_new_instance_id`, `_is_aha_role`, `FieldSlotState`, `BenchSlotState`, `ItemSlotState`, `SlotContainer`, `_extract_name_and_center`, `_match_slot_by_pos`, `TWIN_UNIT_GROUPS`, `count_effective_population` | `models.py` | `board_ledger.py` 与 `production_board_ledger.py` 均从 `models.py` 导入并重导出，`core.decision` 原导出不变；`StarAwareBoardLedger` **保持不存在**（遵守移除契约） |
| `production_board_ledger.py:142-208` + `board_ledger.py:414-430` | `DiscrepancyArbiter`, `_refresh_aha_state` 辅助 | `arbiter_helper.py` | 解除 `board_ledger` 对 `production_board_ledger` 的反向依赖 |
| `board_ledger.py:890-1175` | `sync_from_perception`（商店遮挡保护、UUID 跨帧继承、`DiscrepancyArbiter` 仲裁、弹回黑名单、背包 `slot_item` 同步、`# TODO(视觉配装匹配预留)` 保留） | `sync.py` (`LedgerPerceptionSyncer`) | `BoardLedger.sync_from_perception` 原名委托，RLock 保护不变量不变 |
| `board_ledger.py:1177-1389` | `to_snapshot_dict`, `restore_from_snapshot` | `snapshot.py` | `BoardLedger` 原名委托，字典格式完全兼容 `MatchSessionStore` |
| `board_ledger.py:272-888` | `BoardLedger` 主类（状态变更记账、`record_deploy`/`record_swap`/`record_shop_sell`/`record_shop_buy`、`clear()`、**新增 `reset_for_new_match()`** 统一供 `SettlementStateNode` 与 `Runner` 调用） | 留在 `board_ledger.py` | `BoardLedger` 公开契约 100% 不变，新增 `reset_for_new_match()` 补齐跨局清表缺口 |
| `production_board_ledger.py:54-139, 211-796` | `ChampionInstance`, `CellState`, `ProductionStarAwareLedger`（3 进制级联合成、溢出装备弹回） | 暂留 `production_board_ledger.py` | 作为可独立测试的 V3.1 级联引擎模块保留，直到第 6 章用户拍板“合入 `BoardLedger` 还是迁移替换” |

---

### 3.4 `equipment_engine.py`（1,312 行）+ `equipment_reforge_engine.py`（774 行）

- **现状痛点**：两文件各维护一套配方读取逻辑并硬编码 `"season_2"`；`equipment_engine.py:820-827` 与 `832-842` 存在重复清理代码；`_pending_pair` 标注为 2 元组实际存 3 元组；同一帧内反复调用 `get_hero_equipped_items`；Tier 5.2b 丢弃 `SYNTHESIZE_COMBO`。
- **改造方案**：

| 原位置 | 符号清单 | 目标子模块 (`core/decision/_equipment/`) | Facade 导出与兼容性 |
| :--- | :--- | :--- | :--- |
| `equipment_engine.py:24-153, 219-427, 478-655, 714-740, 1252-1301` + `equipment_reforge_engine.py:49-165` | `_normalize_name`, `is_functional_item`, `is_clickable_special_item`, `is_wearable_equipment`, `is_basic_equipment`, `is_non_basic_equipment`, `SynthesisMatrixCompiler`, 静态配方/权重/偏好加载与保存（**统一通过 `SeasonAssetManager` 解析路径，移除硬编码 `season_2`**）、`resolve_equipment_name`, `resolve_character_name`, `synthesize_items`, `apply_character_equipment_overrides` (B 类保留) | `catalog.py` (`EquipmentCatalog`) | `equipment_engine.py` 原样导出 `is_functional_item`, `is_clickable_special_item`（注意不恢复 `FUNCTIONAL_ITEMS` / `EquipmentEngine` 已删别名）与 `EquipmentManager` 全部查询方法；`equipment_reforge_engine.py` 原样导出 `SynthesisMatrixCompiler` |
| `equipment_engine.py:429-476, 657-712, 742-751` | `_extract_bag_item_name`, `verify_bag_item_stability`, `get_hero_equipped_items` (`# TODO(视觉配装匹配预留)` 保留), `is_slot_full_non_basic`, `_pending_pair`（修正类型标注为 3 元组 `Optional[Tuple[str, Tuple[int, int], str]]`）、`_suspect_full` 黑名单 | `tracker.py` (`EquipmentTracker`) | `EquipmentManager` 保留原实例属性代理/访问契约（如 `_hero_equipped_items_by_role`, `_suspect_full` 等被单测检查的属性） |
| `equipment_engine.py:753-1250` + `equipment_reforge_engine.py:32-46, 178-774` | `EquipmentManager.plan_equipment_actions`（消除 `L820-827` 重复清理，单帧缓存 `get_hero_equipped_items`）、`ReforgeActionType`, `ReforgeDecision`, `EquipmentReforgeEngine`（`plan_reforge_and_detachment`, `optimal_item_assignment_dp`, `solve_three_pool_equipment_plan`） | `planner.py` (`EquipmentPlanner` / `ReforgePlanner`) | `EquipmentManager.plan_equipment_actions` 与 `EquipmentReforgeEngine` 方法签名和导出契约 100% 不变 |

---

### 3.5 `special_multi_select_node.py`（1,049 行 → 插件化子状态注册表）

- **改造目标**：保留 [`core/state_machine/nodes/special_multi_select_node.py`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py) 中的 `SpecialMultiSelectStateNode` 与 `find_modal_confirm_button` 对外导出不变；将 7 个相互独立的多选子分支拆为插件化 `SpecialModalHandler` 协议与优先级注册表（`core/state_machine/nodes/_special_modals/`）。
- **关键工程修复**：将 `step()` 中每次必执行的 3 次无缓存磁盘 `read_text`（`L920, 921, 961`）替换为带 `mtime` 缓存的只读配置加载器（详见第 4 章）；保留并独立封装 `danheng_bond_select`（`TODO_丹恒羁绊1..4`）与 `chimera_garden`（`TODO_奇美拉1..2`）及 `_save_unknown_modal_sample` 样本采集器（B 类全部保留）。

| 原位置 (`special_multi_select_node.py`) | 符号清单 | 目标插件 / 子模块 (`nodes/_special_modals/`) | 注册优先级 & 说明 |
| :--- | :--- | :--- | :--- |
| `L64-150, 178-237, 293-354` | `_fuzzy_match_score`, `_det_center`, `find_modal_confirm_button`（统一委托并合并 `subtasks/ocr_guards.py`）, `_save_unknown_modal_sample`, `_click_safe_exit`, 缓存配置加载器 (`mtime`), `_resolve_role_name`, `_extract_role_from_ocr`, `_extract_equipment_from_ocr` | `base.py` (`SpecialModalHandler` Protocol, `SpecialModalContext`, `ModalConfigCache`) | `find_modal_confirm_button` 与 `SpecialMultiSelectStateNode` 从原文件重导出 |
| `L925-942` | 覆写强退 (`force_safe_exit`) 与忽略面板 (`ignored_panels`: 翡翠黑市) | `handlers_basic.py` (`ForceExitHandler` prio=10, `IgnoredPanelHandler` prio=20, `DefaultSafeExitHandler` prio=999) | 兜底默认安全退出保持 `_save_unknown_modal_sample` 10s 限流落盘 |
| `L356-382, 432-532` | `_extract_dynamic_price_from_ocr`, `_read_trailblaze_power`, `_step_train_shop` | `handler_train_shop.py` (`TrainShopHandler` prio=30) | 列车商店 4~5 卡 + 开拓力定价消费 |
| `L658-755` | `_match_danheng_bond_cards`, `_step_danheng_bond_select` | `handler_danheng.py` (`DanhengBondHandler` prio=40) | **B 类保留**：保留 `TODO_` 过滤；待用户确认修复 `target_main_bond` -> `main_bond` 与 `丹恒·饮月/腾荒` 目标角色 |
| `L758-904` | `_find_confirm_selection_btn`, `_match_chimera_garden_cards`, `_step_chimera_garden` | `handler_chimera.py` (`ChimeraGardenHandler` prio=50) | **B 类保留**：保留 `TODO_` 过滤与按节点阶段权重评分 |
| `L239-291, 534-588, 967-980` | `_collect_dreamweave_roles_and_weights`, `_step_dreamweave` | `handler_dreamweave.py` (`DreamweaveHandler` prio=60) | 梦境交织（含佩戴星徽角色） |
| `L590-656, 981-995` | `_step_galaxy_ranger` | `handler_ranger.py` (`GalaxyRangerHandler` prio=70) | 巡海游侠前排角色临时加羁绊 |
| `L384-430, 996-1025` | `_score_equipment_option` 与装备选择/特权卡分支 | `handler_equipment.py` (`EquipmentChoiceHandler` prio=80) | 联动 `EquipmentManager` 与 `equipment_overrides` |

---

### 3.6 `match_state.py`（557 行）+ `session_store.py`（1,202 行）

- **现状痛点**：两者冗余保存 `match_id`, `partner`, `investment_environment`, `investment_strategies`, `active_synergies`, `stage`, `hp`；`restore_to_runtime()`（`session_store.py:855-911`）恢复快照后**不回写 `GLOBAL_MATCH_STATE`**，导致下一帧 `arbiter` 用内存里的空 `GLOBAL_MATCH_STATE` 反向清空刚恢复的会话字段（`session_store.py:705-713`）；`DialogueStateNode`（`dialogue_node.py:190-233`）与主链路读源方向倒置。
- **改造方案**：
  1. **确立 Single Source of Truth (SSOT) 边界**：
     - [`core/state_machine/match_state.py`](file:///a:/working/core/state_machine/match_state.py)（`GLOBAL_MATCH_STATE`）定位为**“实时热路径感知镜像（Single Writer in Perception/Nodes）”**：仅负责每帧亚微秒级的 `hp/stage/partner/env/strategies/halos/field_characters/active_synergies` 内存态维护；新增 `restore_from_session_snapshot(data: Dict[str, Any])` 方法供断点续传反向对齐。
     - [`core/state_machine/session_store.py`](file:///a:/working/core/state_machine/session_store.py) 定位为**“持久化存储 + 运行时算子编译引擎”**，内部拆分为：
       - `core/state_machine/_session/alias_expander.py`（`L33-126`：`_load_env_strat_alias_maps`, `_get_env_strat_alias_maps`, `expand_environment_identifiers`, `expand_strategy_identifiers`）
       - `core/state_machine/_session/modifier_engine.py`（`L143-297, 913-1187`：`MinimalMatchState`, `RuntimePolicyModifiers`, `_load_runtime_modifiers_config`, `compute_runtime_modifiers`）
       - `core/state_machine/_session/store.py`（`L300-911, 1189-1195`：`MatchSessionStore` 原子落盘、事件日志与 `restore_to_runtime` —— **恢复时同步调用 `GLOBAL_MATCH_STATE.restore_from_session_snapshot(merged)` 闭环**）
  2. **Facade 契约**：`session_store.py` 原样重导出 `MatchSessionStore`, `MinimalMatchState`, `RuntimePolicyModifiers`, `expand_environment_identifiers`, `expand_strategy_identifiers`（`core.state_machine.__init__` 兼容零改动）。

---

### 3.7 `scorer.py`（917 行）

- **现状痛点**：`MultiModalScorer.evaluate_state`（`L472-906`）为 435 行超级 `if/elif` 分支；`DEFAULT_STATE_SIGNATURES`（`L133-239`）与 `evaluate`（`L422-469`）未同步 15 分类且主流程不走它，但契约测试校验其存在。
- **改造方案**：保留 [`core/state_machine/scorer.py`](file:///a:/working/core/state_machine/scorer.py) 为 Facade，内部拆为 `core/state_machine/_scorer/`：
  - `types.py`（`L14-129, 242-340`：`ALL_TARGET_CLASSES`, `FeatureWeightConfig`, `StateSignature`, `ScorerResult`, `_count_detection_classes`, `_extract_card_text`, `_compute_weighted_score`, `_get_cached_all_texts`）
  - `state_rules.py`（将 `evaluate_state` 中 13 个状态的判定拆为独立纯函数 `Dict[StateID, StateRuleFn]` 查表分发：`_eval_settlement`, `_eval_lobby`, `_eval_env_select`, `_eval_strategy_select`, `_eval_shop_decision`, `_eval_special_multi_select`, `_eval_supply_merged`, `_eval_combat`, `_eval_encounter`, `_eval_dialogue`, `_eval_protagonist_select`；并将 `stage_schedule.json` 的阶段加权抽象为公共 helper `_match_stage_schedule(ctx, extra, schedule_key)`）
  - `legacy_compat.py`（`L133-239, 422-469`：`DEFAULT_STATE_SIGNATURES` 与 `MultiModalScorer.evaluate` 兼容层，待后续确认是否对齐 15 类或废弃）。
- **Facade 契约**：`scorer.py` 原样导出 `ALL_TARGET_CLASSES`, `FeatureWeightConfig`, `StateSignature`, `ScorerResult`, `MultiModalScorer`, `DEFAULT_STATE_SIGNATURES`, `_extract_card_text`。

---

### 3.8 `shared_helpers.py`（745 行）

- **现状痛点**：既承担底层 OCR/几何工具（并与 `subtasks/ocr_guards.py` 重复维护两套 `_ocr_engine_instance` 单例与提字逻辑），又承载 `_execute_three_card_select`（环境/策略选卡决策引擎）、`ThreeCardRefreshTracker` 全局状态与 `handle_low_similarity_modal_cards`（弹窗拦截器），且 `_shared_env_matcher`/`_shared_strat_matcher` 与 `SeasonAssetManager` 缓存不同步。
- **改造方案**：保留 [`core/state_machine/nodes/shared_helpers.py`](file:///a:/working/core/state_machine/nodes/shared_helpers.py) 为向后兼容 Facade（重导出 `nodes/__init__.py` 及单测直接导入的全部 17 个符号），内部拆分为：
  - **下沉至 [`core/state_machine/subtasks/ocr_guards.py`](file:///a:/working/core/state_machine/subtasks/ocr_guards.py)**：统一 `_get_ocr_engine`（直接委托 [`core/perception/ocr_engine.py:get_shared_ocr_engine`](file:///a:/working/core/perception/ocr_engine.py#L25-L31)，消除两套私有机体缓存）、`_OCR_CONTENT_MEMO`（加 `Lock` 保护）、`_extract_slot_ocr_if_needed`、`_get_card_ocr_text`（与 `extract_detection_ocr_text` 统一）、`_crop_digest`；
  - **下沉至 [`core/state_machine/subtasks/interaction.py`](file:///a:/working/core/state_machine/subtasks/interaction.py)**：`_card_left_axis`, `_is_same_button`, `_drag_safe`；
  - **迁出至 `nodes/three_card_selector.py`**：`ThreeCardRefreshTracker`, `_three_card_refresh_state`, `_get_refresh_state`, `_reset_three_card_refresh_state`, `_calc_strat_synergy`, `_get_refresh_button_col`, `_execute_three_card_select`；其中 `_get_dual_matchers()` 统一委托 `get_season_manager().environment_matcher / strategy_matcher`（彻底消除与 Web 热重载的缓存分叉）；
  - **迁出至 `nodes/modal_guard.py`**：`handle_low_similarity_modal_cards`（复用 `subtasks.ocr_guards.find_confirm_button_by_ocr`，消除 `shop_node.py:60-74` 死副本 `_is_unmatched_ultra_low_card`）。

---

### 3.9 `runner.py`（734 行）

- **现状痛点**：`_run_loop`（`L452-731`）长达 280 行，混合帧采集、15 类 UI 判断、生命周期重置、伙伴事件同步、自动战斗按 V 防抖、`UNKNOWN` 超时采集、状态机执行、16x MAD 视觉过渡等待、遥测记录与原子落盘；`_sync_match_lifecycle_and_partner`（`L508`）+ `arbiter.step`（`L356`）+ 步后（`L577`）单帧重复调用 3 次 `GLOBAL_MATCH_STATE.update_from_perception(ctx)`。
- **改造方案**：保留 [`core/state_machine/runner.py`](file:///a:/working/core/state_machine/runner.py) 中 `CurrencyWarGameRunner` 类全部方法签名与生命周期锁语义，内部拆分为 3 个协作者（`core/state_machine/_runner/`）：
  - `lifecycle.py` (`MatchLifecycleCoordinator`)：`_resolve_current_hp`, `_reset_runtime_for_new_match`, `_sync_match_lifecycle_and_partner`（将 `GLOBAL_MATCH_STATE.update_from_perception(ctx)` 集中于帧入口步前执行 1 次，步中不再重复扫全帧 `dets`）；
  - `guards.py` (`RunnerGuardMonitor`)：`_combat_in_progress_guard`（`btn_auto_battle` 按 V 防抖）、`_check_unknown_timeout_snapshot`（12s `UNKNOWN` 不盲点采集）、`_wait_for_visual_transition`（16x MAD 稳定等待）；
  - `telemetry_hook.py` (`RunnerTelemetryHook`)：封装事件后 `session_store.sync_from_runtime`、回合快照与 `complete_match` 上报。

---

### 3.10 `season/manager.py`（975 行）

- **现状痛点**：单文件同时承载目录探测、双目录回退、YAML/JSON 原子分段加载、4 种文件独立解析、有界别名解析缓存、`StaticSynergyDataset` 构建与多种规则查询。
- **改造方案**：保留 [`core/season/manager.py`](file:///a:/working/core/season/manager.py) 中 `SeasonAssetManager`、`get_season_manager`、`normalize_equipment_variant_name` 全部对外签名，内部拆为 `core/season/_manager/`：
  - `locator.py`（`L105-148`：`_detect_active_season_dir`, `_resolve_data_file`, `_read_json`，后续可直接切换 SSOT 策略）；
  - `loaders.py`（`L52-78, 166-624`：`normalize_equipment_variant_name`, `_load_staged`, `_load_aliases`, `_load_characters`, `_load_bonds`, `_load_equipment`, `_load_strategies`, `_build_ocr_lexicon`）；
  - `resolver.py`（`L626-716`：`_resolve_canonical_name`, `_cached_resolve`, `_clear_resolve_caches`, `resolve_character_name`, `resolve_equipment_name`）；
  - `dataset_builder.py`（`L907-967`：`build_static_synergy_dataset`，统一替代 `season_4_7.py` 的双处阿哈兜底不一致）。

---

## 第 4 章 高稳定性与高性能工程加固设计

本章针对审计暴露的热路径 I/O、线程安全、异常隔离与跨局复位漏洞给出强制工程规范（**独立于重构拆分，建议在 Phase 1 优先落地**）。

### 4.1 消除热路径每帧读盘与无效全量重算

| 痛点位置 | 现状问题 | 加固设计方案 |
| :--- | :--- | :--- |
| [`special_multi_select_node.py:210-218, 920-921, 961`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py#L210-L218) | 每次 `step()` 无缓存读取并反序列化 3 个 JSON 文件（`special_multi_select_weights.json`, `dreamweave_weights.json`, `chimera_garden_weights.json`） | 引入带 `(path, mtime_ns)` 校验的进程/节点级 `JsonMtimeCache`（对齐 [`fuzzy_matcher.py:296-315`](file:///a:/working/core/season/fuzzy_matcher.py#L296-L315) 与 [`match_state.py:218-233`](file:///a:/working/core/state_machine/match_state.py#L218-L233) 模式），文件未修改时 **0 磁盘 I/O / 0 `json.loads`** |
| [`arbiter.py:306-312, 346`](file:///a:/working/core/state_machine/arbiter.py#L306-L312) | 只要存在任意 YAML 规则或 Hook，`has_dynamic_entries` 恒为 `True`，导致签名缓存完全失效，**每帧重算 `SpecialOverrideRegistry.resolve`** | 为 `SpecialOverrideRegistry` 增加单调递增 `rules_version`（仅在 `reload_rules()` 或 `register_*_hook()` 时递增）；当仅有 YAML 规则而无 Python Hook 时，缓存键纳入 `(override_sig, registry.rules_version)`；仅当注册了动态 Python Hook（且当前 `partner`/`environment`/`strategy` 命中 Hook 键或全局 Hook）时才逐帧求值 |
| [`runner.py:508,577`](file:///a:/working/core/state_machine/runner.py#L508) + [`arbiter.py:356`](file:///a:/working/core/state_machine/arbiter.py#L356) | 单帧循环内 `GLOBAL_MATCH_STATE.update_from_perception(ctx)` 被调用 3 次 | 收敛为 `Runner` 步前调用 1 次（仅在独立调用 `StarStateMachine.step` 且未标记 `ctx.extra_info["_ms_updated_frame_id"]` 时兜底触发） |
| [`geometry.py:75-130`](file:///a:/working/core/infra/geometry.py#L75-L130) | 每次坐标变换执行 5+2 次 Win32 FFI (`IsWindow`/`GetWindowRect`/`GetClientRect`/`ClientToScreen`/`GetDpiForWindow`) | 复用 `high_performance_capture.py:121` 的 `GeometryCache`（默认 `0.15s` TTL，与 `GLOBAL_SETTINGS.capture.geometry_cache_ttl_s` 绑定），支持按 `hwnd` 缓存并在窗口失效时即时失效重算 |
| [`recognizer.py:763,1466`](file:///a:/working/core/perception/recognizer.py#L763) + [`runner.py:488`](file:///a:/working/core/state_machine/runner.py#L488) | 静态帧跳过优化 `skip_if_static` 未开启；`DeepMetricSettings.multiscale_ambiguous_only` 与 `prune_inactive_gallery` 未透传 | 根据 `GLOBAL_SETTINGS.deep_metric` 透传剪枝开关至 `DeepMetricEngine`；在 `Runner` 非动作冷却待机帧按配置开启 `skip_if_static`（仅保留 L1 心跳兜底刷新），降低 GPU/CPU 占空比 |
| [`capture.py:589`](file:///a:/working/core/infra/capture.py#L589) | `get_latest_frame` 读钉住后仍执行 `.copy()`（1080p ~6MB 拷贝），而 `get_or_start_frame` (`L618,629`) 绕过读钉住直接读共享 `_latest_frame` | 废除或私有化未钉住的 `get_or_start_frame`，统一走三缓冲读钉住 + `try...finally: release_consumer_pin()` 上下文管理器；提供 `acquire_pinned_frame_view()` 只读零拷贝上下文供内部 `Recognizer` 使用 |
| 模块导入期副作用（[`async_action_executor.py:81`](file:///a:/working/core/infra/async_action_executor.py#L81), [`capture.py:27`](file:///a:/working/core/infra/capture.py#L27)） | 仅 `import core` 就触发 `winmm.timeBeginPeriod(1)` + `sys.setswitchinterval(0.0005)` 及 `logging.basicConfig` | 移除顶层 `logging.basicConfig`；将 `_ensure_winmm_timer_period()` 推迟到 `MicrosecondTimer.sleep_us()` 或 `ActionExecutor.__init__()` / `Runner.start()` 首次执行物理动作时惰性激活，避免污染 `--status`、Web 服务与单测进程 |

---

### 4.2 线程安全边界与锁序契约

工程中存在多条跨线程访问通道：**Capture 线程** → **Runner 线程** → **GUI 主线程 (`BackendBridge` / `Qt` 信号)** / **Hotkey 守护线程 (`SystemHotkeyManager`)** / **Web Flask 工作线程 (`web/server.py`)**。

1. **禁止无锁可变共享缓存**：
   - [`recognizer.py:345-348`](file:///a:/working/core/perception/recognizer.py#L345-L348)：`_roi_ocr_memo`、`_slot_metric_memo`、`_last_frame_gray_thumb`、`_last_recognition_result` 统一加 `self._cache_lock = threading.RLock()`；`_last_recognition_result` 对外返回浅/深拷贝快照。
   - [`visualizer.py:46-48`](file:///a:/working/core/perception/visualizer.py#L46-L48)：`_TEXT_PATCH_CACHE` 改用 `OrderedDict` LRU + `threading.Lock`，避免到达 2048 条时无锁 `.clear()` 触发并发 `RuntimeError`。
   - [`combat_analytics.py:48-49`](file:///a:/working/core/telemetry/combat_analytics.py#L48-L49)：`CombatTelemetryCollector` 增加 `self._lock = threading.RLock()` 保护 `round_snapshots` / `star_events` 读写及导出快照；`export_html_report` 补齐 `html.escape()`。
   - [`shared_helpers.py:33-38`](file:///a:/working/core/state_machine/nodes/shared_helpers.py#L33-L38)：`_OCR_CONTENT_MEMO` 加 `threading.Lock` 保护，OCR 单例统一委托线程安全的 `get_shared_ocr_engine()`。
2. **明确全局单向锁序（Deadlock Prevention）**：
   - 严格规定锁获取偏序：**`Runner._lifecycle_lock` → `MatchSessionStore._lock` → `MatchRuntimeState._lock` (`GLOBAL_MATCH_STATE`) → `BoardLedger._lock`**。
   - 严禁在 `MatchRuntimeState._lock` 或 `BoardLedger._lock` 内部回调 `MatchSessionStore`（例如 `arbiter._on_ledger_sync` 仅向 `GLOBAL_MATCH_STATE` 与 `PolicyEngine` 推送，不反向持 `SessionStore._lock`）。
3. **GUI 桥接跨线程与单步隔离修复**：
   - 修复 [`gui/ipc_panels.py:65`](file:///a:/working/gui/ipc_panels.py#L65) 导入失败：新增 [`core/telemetry/report_exporter.py`](file:///a:/working/core/telemetry/report_exporter.py)（或令 GUI 直接适配 `CombatTelemetryCollector.export_html_report/export_json` 并补全 `core/telemetry/__init__.py`）。
   - 修复 [`gui/backend_bridge.py:518-560,737-741,786-789`](file:///a:/working/gui/backend_bridge.py#L518-L560)：状态面板羁绊计算统一读取 `runner.state_machine.synergy_engine`（若无则用兼容修复后的 `breakpoints` / `independent_bond` 契约）；`stage` 输出真实 `GLOBAL_MATCH_STATE.stage`，`round` 读取 `ledger.round_num`；`SettingsAdapter` 补齐 `"vision": VisionSettings`。

---

### 4.3 异常隔离、输入安全与热键熔断

1. **`ActionExecutor` 物理操作一致性与焦点安全（[`core/infra/action.py`](file:///a:/working/core/infra/action.py)）**：
   - `press_key()`（`L523-551`）发送键盘 `V`/`Esc` 前，必须执行窗口前台校验（`focus_window(hwnd)` 或确认游戏窗口为前台句柄），防止游戏失焦时将按键发送到桌面/控制台；
   - `click()` / `press_key()` 统一使用 `self._sleep()`（`MicrosecondTimer`）替代粗糙 `time.sleep`，并消除 `click_box()`（`L514`）与 `click()`（`L401`）的两次重复 `focus_window`；
   - `drag()` 结束后默认行为需明确是否继承 `click()` 的 `park_cursor=False` 策略（避免拖放结算瞬间被 Unity 判为取消，见第 6 章确认项）。
2. **单帧感知/节点异常隔离**：
   - `Runner._run_loop` 单次迭代内的感知、仲裁、状态节点异常捕获后仅限降级重试并释放三缓冲消费者钉住（`release_consumer_pin`）与 `ClipCursor` 保护；`EmergencyAbortException`（`Shift+Esc`）**必须无条件穿透所有异常捕获**并立即释放鼠标裁剪与停止运行循环。
3. **脚本路径防遮蔽**：
   - 修复 [`gui_app.py:24-26`](file:///a:/working/gui_app.py#L24-L26) `sys.path.insert(0, ...)` 循环导致 `A:\YOLO` 排在 `A:\working` 之前的反转 Bug，严格对齐 `config.py:89-95`（`A:\working` 在 `sys.path[0]`，`A:\YOLO` 在末尾）。

---

### 4.4 跨局彻底重置不变量（Cross-Match Reset Invariant）

针对审计发现的 `settlement_node.py:77-84`、`runner.py:237-297` 与 `session_store.py:705-713` 跨局重置断层，定义统一跨局重置契约：

- **不变量**：每局结束进入结算退出或大厅开启新局时，**必须且只需触发一次全链路原子重置**，保证以下 8 个运行态组件同步清零且 `match_id` 单调刷新：
  1. `GLOBAL_MATCH_STATE.reset_for_new_match(reason)`（`hp=None`, `stage=""`, `partner=None`, `investment_environment=""`, `investment_strategies=()`, `protagonist_halos=()`, `field_characters=()`, `active_synergies=()`, `is_match_ended=False`, 生成新 `match_id`）；
  2. `BoardLedger.reset_for_new_match()`（补齐该方法名，内部清空 `field_slots`, `bench_slots`, `unassigned_items`, `blocked_deploy_roles`, `empowered_synergy_roles`, `round_num=1`, 回合幂等锁，并触发 `_notify_board_changed()`）；
  3. `CurrencyWarPolicyEngine` 清空 `main_bond`, `secondary_bonds`, `empowered_synergy_roles`, `active_synergies`, 点击/拖拽冷却缓存；
  4. `DynamicSynergyEngine.set_empowered_synergy_roles({})` 与清空通配符/自定义临时根映射；
  5. `EquipmentManager` 清空 `_hero_equipped_items`, `_hero_equipped_items_by_role`, `_suspect_full`, `_fail_strikes`, `_pending_pair`；
  6. `StarStateMachine.reset_history()` 与 `refresh_tracker.reset()`；
  7. `MatchSessionStore.start_new_match()`（将上局归档，新启 `in_progress` 空表并对齐新 `match_id`）；
  8. 各有状态节点复位（如 `SupplyStateNode.reset_for_new_match()`）。
- **修复 `SettlementStateNode` 语义竞态（[`settlement_node.py:77-84`](file:///a:/working/core/state_machine/nodes/settlement_node.py#L77-L84)）**：
  - 将整局清表收口到统一协调方法（或令 `SettlementStateNode` 仅调用 `GLOBAL_MATCH_STATE.mark_match_ended()` + `board_ledger.reset_for_new_match()`，而当 `Runner` 或 `LobbyStateNode` 检测到 `is_match_ended=True` 进入新一局时统一执行 `reset_for_new_match()` 并刷新 `match_id` 驱动 `_reset_runtime_for_new_match()`），避免“刚标结束立刻自清 `is_match_ended=False`”导致外部观察者丢信号；同时补齐 `BoardLedger.reset_for_new_match()` 使单步模式 (`gui/ipc_console.py`) 也能真正清表。

---

## 第 5 章 可扩展性标准接口契约

### 5.1 新赛季接入标准契约（零硬编码替换）

1. **目录与 Single Source of Truth (SSOT)**：
   - 新赛季资产统一托管于 `assets/seasons/<season_id>/`（含 `manifest.json` 与 `data/` 下全部表），通过 `assets/seasons/active_season.yaml` 中的 `active_season: <season_id>` 一键切换；
   - **消除代码内硬编码 `"season_2"`**：清理 [`equipment_engine.py:231,1255,1270,1282`](file:///a:/working/core/decision/equipment_engine.py#L231)、[`equipment_reforge_engine.py:156`](file:///a:/working/core/decision/equipment_reforge_engine.py#L156)、[`fuzzy_matcher.py:42-44`](file:///a:/working/core/season/fuzzy_matcher.py#L42-L44) 的硬编码回退路径，统一通过 `get_season_manager().season_dir` 与 `_resolve_data_file()` 解析；
   - 新赛季配置文件清单：`manifest.json`, `season_rules.yaml`（`candidate_main_bonds`, `high_cost_support_roles`, `partners`, `twin_unit_groups`, `bond_special_interactions`, `hero_root_mapping`）, `characters.json`, `bonds.json`, `equipment.json`, `equipment_weights.json`, `equipment_synthesis_tree.json`, `character_alias.json`, `investment_environment_weights.json`, `investment_strategy_weights.json`, `partner_variants.json`, `stage_schedule.json`, `protagonist_halo_weights.json`, `special_multi_select_weights.json`, `dreamweave_weights.json`, `chimera_garden_weights.json`。
2. **动态静态表统一入口**：
   - 废除新代码中直接引用 `season_4_7.py`（仅保留兼容别名），全链路统一消费 `get_season_manager().get_static_synergy_dataset()`，且 `schema.py` / `session_store.py` 默认 `season_id` 动态读取 `get_season_manager().manifest.season_id`。
3. **验证门槛**：运行 `python main.py --validate-season` 必须达到 `Errors: 0`（角色/羁绊/装备/配方闭合/图库命名均通过）。

---

### 5.2 新 YOLO 类别扩展契约（以「幕后/幕间茶歇」融入状态 0 `SETTLEMENT` 为例）

当 YOLO 模型从当前 15 分类（`0..14`）升级为 16+ 分类（例如新增类别 `15: panel_tea_break` 或 `btn_tea_break` 表示「幕后茶歇/幕间茶歇」）时，遵循以下 4 步标准化接入契约：

1. **感知层注册**：
   - [`core/perception/recognizer.py`](file:///a:/working/core/perception/recognizer.py)：在 `CLASS_NAMES`、`CLASS_CN_NAMES` 追加新类别键名（如 `15: "panel_tea_break"`）；按需将其加入 `OCR_ENABLED_CLASSES`（若仅靠视觉定位即可触发则无需 OCR）；
   - [`core/perception/visualizer.py`](file:///a:/working/core/perception/visualizer.py)：在 `COLOR_PALETTE` 补充对应配色；
   - [`core/state_machine/scorer.py`](file:///a:/working/core/state_machine/scorer.py)：在 `ALL_TARGET_CLASSES` 同步追加类别名。
2. **状态机评判层融入状态 0 (`StateID.SETTLEMENT`)**：
   - 在 `scorer.py` 的 `SETTLEMENT` 规则函数（`_eval_settlement`）中：
     - 将茶歇类别从 `has_high_conf_other` 阻断集合中豁免（与 `num_hp`/`num_stage`/`slot_partner`/`btn_auto_battle` 同理，不阻断结算态判定）；
     - 新增茶歇专项放行路径：当检出高置信度茶歇目标（`conf >= 0.45`）且伴随结算/继续/离开按钮（或茶歇专属跳过按钮）时，对 `StateID.SETTLEMENT` 输出高分（如 `0.97`），同时在 `StateID.SPECIAL_MULTI_SELECT` / `StateID.LOBBY` / `StateID.COMBAT` 保持排他或低分不互抢；
   - 注意同步核查 [`special_multi_select_node.py:45`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py#L45) 中 `_BG_BATTLE_EXCLUDE_KEYWORDS` 的 `"幕间茶歇"` 过滤词，避免在非茶歇界面被误点。
3. **结算节点执行分支扩展 (`SettlementStateNode`)**：
   - 在 [`settlement_node.py`](file:///a:/working/core/state_machine/nodes/settlement_node.py) 中，优先匹配茶歇跳过/确认目标（或从 `confirm` 按钮排除「出战/战斗」后点击推进），确保茶歇界面不误触发整局清表关键词（`"通关"/"战败"`），仅平滑推进回合至下一幕。
4. **生命周期门禁对齐 (`Runner`)**：
   - 核查 [`runner.py:491-495`](file:///a:/working/core/state_machine/runner.py#L491-L495) 的 `has_interactive_ui` 列表是否需要包含新交互类别，确保画面仅剩该类别时不会误走纯等待路径。

---

### 5.3 新特殊多选子状态扩展契约 (`StateID.SPECIAL_MULTI_SELECT`)

基于第 3.5 节的插件化改造，新增任意特殊多选子状态（例如未来新角色事件或新玩法商店）只需 **3 步、零改动主调度代码**：

1. **配置声明**：在 `data/special_multi_select_weights.json`（或独立权重 JSON）新增专属配置节，预留阶段支持 `TODO_` 前缀自动跳过过滤，避免半成品数据误触发。
2. **实现 `SpecialModalHandler` 插件**：
   ```python
   class CustomEventModalHandler(Protocol):
       name: str          # 唯一子状态标识
       priority: int      # 匹配优先级（数值越小越先判定，建议 25~85）
       def match(self, ctx: SpecialModalContext) -> Optional[Any]: ...
       def execute(self, ctx: SpecialModalContext, matched: Any, executor: ActionExecutor) -> ActionResult: ...
   ```
   - `ctx` 统一提供：已预提取 OCR 的 `cards_with_ocr`、`all_card_text`、`full_ocr_text`、`modal_confirm_btn`（已通过 `find_modal_confirm_button` 过滤背景出战/主角选择/茶歇/行动中按钮）、`special_prefs`（来自 `SpecialOverrideRegistry`）、`policy_engine`、`board_ledger`、`equipment_mgr` 及 `mtime` 缓存配置字典；
   - 严禁在 `match` / `execute` 中直接无缓存 `open()`/`read_text()` JSON 文件。
3. **注册与样本闭环**：向 `SpecialMultiSelectStateNode` 注册表挂载该 Handler；未命中任何 Handler 时继续自动走 `DefaultSafeExitHandler`（点左下角安全空位退出并调用 `_save_unknown_modal_sample` 10s 限流落盘 `captures/bad_cases/`）。

---

### 5.4 新奇遇伙伴与新投资环境/策略扩展契约

系统已完整打通三层零侵入/低侵入扩展接口（详见 [`docs/USER_FILL_TEMPLATES.md`](file:///a:/working/docs/USER_FILL_TEMPLATES.md) U3/U6 与 [`core/decision/special_overrides.py`](file:///a:/working/core/decision/special_overrides.py)）：

1. **轻量数值修正层 (`data/runtime_modifiers_stub.yaml`)**：
   - 新增环境/策略的静态算子（`interest_cap_delta`、`min_spend_gold_floor`、`buy_exp_weight_mult`、`role_bonus` 等）通过 `MatchSessionStore.compute_runtime_modifiers()` 自动折叠进 `RuntimePolicyModifiers`，无需改代码。
2. **奇遇伙伴自动探测与对话权重 (`data/partner_variants.json` + `season_rules.yaml`)**：
   - 填入 `partner_variants.json` 的 `effect_keywords` 与 `season_rules.yaml` 的 `partners` 后，`DialogueStateNode` 与 `Runner`（通过 `slot_partner` OCR）自动完成识别与 `GLOBAL_MATCH_STATE.partner` 入库。
3. **声明式条件规则层 (`data/special_overrides.yaml`)**：
   - 当特殊伙伴/环境需要动态修改利息底线、特定关卡留钱、禁买/必留角色、关闭低分卖出、定制供给/织梦/巡海偏好时，按 `when`（`partner_names`/`partner_variants`/`environments`/`strategies`/`stages`/`min_hp`/`max_hp`/`min_gold`/`board_roles_any`/`active_synergies_any`）+ `overrides` 编写 YAML 规则，由 `SpecialOverrideRegistry` 按 `priority` 升序自动叠加生效。
4. **Python 动态策略钩子层 (`@register_partner_hook` / `@register_environment_hook` / `@register_strategy_hook`)**：
   - 复杂动态规则（如依赖场上星级、羁绊人数或联合条件）直接通过装饰器向 `SpecialOverrideRegistry` 注册 `Callable[[SpecialOverrideContext], ResolvedSpecialOverrides | OverridePatch]` 回调函数即可实时接管决策参数。

---

## 第 6 章 代码逻辑疑惑与疑似冗余待确认清单

> 本章汇总四位只读审计员在全仓交叉核查中发现的 **全部双实现争议、逻辑疑惑与潜在 Bug**。每项均附可点击源码链接及 **A / B 选项**，请用户最终拍板决策。

### 6.1 双实现与疑似孤立组件争议（6 项）

#### 争议 1：`BoardLedger` vs `ProductionStarAwareLedger`（双台账去留）
- **现状依据**：
  - 全部生产状态机节点（[`combat_node.py:99`](file:///a:/working/core/state_machine/nodes/combat_node.py#L99)、[`shop_node.py:146`](file:///a:/working/core/state_machine/nodes/shop_node.py#L146)）与 [`currency_war_policy.py`](file:///a:/working/core/decision/currency_war_policy.py) 全程操作 [`BoardLedger`](file:///a:/working/core/decision/board_ledger.py#L272-L1389)；
  - [`ProductionStarAwareLedger`](file:///a:/working/core/decision/production_board_ledger.py#L211-L796) 仅在 [`arbiter.py:417`](file:///a:/working/core/state_machine/arbiter.py#L417) 被创建空实例并在 [`session_store.py:790-796`](file:///a:/working/core/state_machine/session_store.py#L790-L796) 落盘空快照，但其数据结构（`field_cells`/`bench_cells`）与 `BoardLedger`（`field_slots`/`bench_slots`/`TWIN_UNIT_GROUPS`/`empowered_synergy_roles`）不兼容，却被 [`board_ledger.py:18-22`](file:///a:/working/core/decision/board_ledger.py#L18-L22) 反向导入 `StarLevel, SpecialEntityTrait, DiscrepancyArbiter`。
- **请拍板选项**：
  - **选项 A（推荐）**：以 `BoardLedger` 为主台账，按第 3.3 节将 `StarLevel`/`SpecialEntityTrait`/`DiscrepancyArbiter` 抽离独立消除反向依赖，并把 `ProductionStarAwareLedger` 的“3 进制递归合成与溢出装备回弹”逐步合入 `BoardLedger`，`ProductionStarAwareLedger` 仅留作过渡兼容或归档；
  - **选项 B**：补齐 `ProductionStarAwareLedger` 全部缺失生产字段/双生人口去重接口，将主状态机全面切换至 `ProductionStarAwareLedger` 并下线 `BoardLedger`。

#### 争议 2：`HighPerformanceCaptureService` & `AsyncActionExecutor`（双套底层服务去留）
- **现状依据**：
  - 生产实际运行的是 [`StarRailCapture`](file:///a:/working/core/infra/capture.py#L179-L695)（借用 `LockFreeTripleBuffer` 与 `GeometryCache`）和 [`ActionExecutor`](file:///a:/working/core/infra/action.py#L160-L686)（借用 `AdaptiveWindMouse` 与 `MicrosecondTimer`）；
  - [`HighPerformanceCaptureService`](file:///a:/working/core/infra/high_performance_capture.py#L171-L260) 与 [`AsyncActionExecutor`](file:///a:/working/core/infra/async_action_executor.py#L260-L503) 未接入任何生产代码（仅在 `tests/` 中测试），且后者仍用旧版 `mouse_event` 缺少 `ClipCursor` 与 `check_kill_switch`、前者 `stop()` 未 `join` 线程。
- **请拍板选项**：
  - **选项 A（推荐）**：明确将两文件中**被生产复用的算法/缓冲区原语**（`LockFreeTripleBuffer`, `GeometryCache`, `MicrosecondTimer`, `AdaptiveWindMouse`）作为基础组件保留；将未接线的 `HighPerformanceCaptureService` 与 `AsyncActionExecutor` 标记为独立实验/测试参考或迁移归档（不在主文档中宣称其为主链路执行器）；
  - **选项 B**：保留两者并补齐 `ClipCursor`/安全熔断/窗口查找后，计划后续替换 `StarRailCapture` 与 `ActionExecutor`。

#### 争议 3：`Recommender` (`core/season/recommender.py`) 与 `data/currency_war_data.json` 去留
- **现状依据**：
  - 主对局决策与羁绊已全面转向 `SeasonAssetManager` + `CurrencyWarPolicyEngine` + `DynamicSynergyEngine`；
  - 仅 [`web/server.py:41,763,787,911,934-937`](file:///a:/working/web/server.py#L41) 与 [`main.py:61-68`](file:///a:/working/main.py#L61-L68) 仍依赖 [`Recommender`](file:///a:/working/core/season/recommender.py#L22-L361) 和聚合文件 `currency_war_data.json`，且存在 Web 保存装备权重不同步更新 `currency_war_data.json`、热重载不刷新 `_load_bond_tiers()` 的缓存脱节 Bug。
- **请拍板选项**：
  - **选项 A（推荐）**：逐步让 `web/server.py` 与 `main.py --status` 改用 `SeasonAssetManager` + `DynamicSynergyEngine`，`Recommender` 收敛为基于 `SeasonAssetManager` 的只读兼容薄包装，最终下线聚合副本 `currency_war_data.json`；
  - **选项 B**：继续维护 `currency_war_data.json` 与 `Recommender`，并修补 `load_data()` 重载 `bond_tiers` 与 `save_equipment_weights` 同步写 `currency_war_data.json`。

#### 争议 4：`season_4_7.py` 与 `SeasonRulesConfig.season_id` 命名及阿哈费用不一致
- **现状依据**：
  - [`season_4_7.py:61-84`](file:///a:/working/core/season/season_4_7.py#L61-L84) 仅剩 1 个薄转发函数供 [`arbiter.py:415`](file:///a:/working/core/state_machine/arbiter.py#L415) 调用，其中 `setdefault("星神★阿哈", cost=4)`（`L71`）与 `_minimal_fallback_dataset`（`cost=5`, `L56`）及 `characters.json`（`cost=5`）自身冲突；`schema.py:159` 与 `session_store.py:398` 默认 `season_id="season_4_7"`，而 `manifest.json` 为 `"season_2"`。
- **请拍板选项**：
  - **选项 A（推荐）**：`arbiter.py:415` 直接调用 `get_season_manager().get_static_synergy_dataset()`，统一 `season_id` 为动态读取激活赛季，`season_4_7.py` 仅保留薄兼容别名且统一阿哈兜底 `cost=5`；
  - **选项 B**：保留 `season_4_7.py` 命名，仅修正 `cost=4 -> 5`。

#### 争议 5：`DAGPipeline` (`dag_pipeline.py`) 与 `solve_three_pool_equipment_plan` (`equipment_reforge_engine.py`)
- **现状依据**：
  - [`DAGPipeline`](file:///a:/working/core/decision/dag_pipeline.py#L1-L263) 在全仓生产代码中零引用（仅测试使用），且 `validate_dag` 忽略 `on_error_node` 成环、`execute` 每步新建单线程线程池超时无法中止阻塞线程；
  - [`solve_three_pool_equipment_plan`](file:///a:/working/core/decision/equipment_reforge_engine.py#L352-L763) 仅单测调用，生产 Tier 5.2b 仅用 `plan_reforge_and_detachment` 且丢弃了返回的 `SYNTHESIZE_COMBO`（[`currency_war_policy.py:2396`](file:///a:/working/core/decision/currency_war_policy.py#L2396)）。
- **请拍板选项**：
  - **选项 A（推荐）**：明确两者当前定位为“预研算法库（供后续能力升级/测试验证）”，修复 `DAGPipeline` 的 `on_error_node` 环检缺陷但不强行接入主状态机；先保持现有 `EquipmentManager` 贪心 + `EquipmentReforgeEngine` 扳手/冶金炉双段稳定运行；
  - **选项 B**：后续规划用 `DAGPipeline` 替换 `StarStateMachine` 调度，或用 `solve_three_pool_equipment_plan` 统一替换 `EquipmentManager` 贪心合成。

#### 争议 6：`reroll_policy_plugin.py` 内重复的 3 选 1 评估逻辑
- **现状依据**：
  - [`reroll_policy_plugin.py:48-201`](file:///a:/working/core/decision/reroll_policy_plugin.py#L48-L201) 定义的 `evaluate_environment_options` / `evaluate_strategy_options` / `score_strategy_card` 在生产状态机中**从未被调用**（`env_select_node` / `strategy_select_node` 全部走 `shared_helpers._execute_three_card_select`），且两者刷新规则完全相反（本文件按 T0/T1 门槛条件刷新；`shared_helpers` 按近期修补规则无条件刷环境 1 次/策略 3 个按钮全点）。
- **请拍板选项**：
  - **选项 A（推荐）**：保留 `StrategyRerollController` 与 `StrategyDecisionController` 的状态机调用入口契约（`main.py --reroll / --pick-strategy` 及 `test_public_api.py` 依赖），将内部废弃且语义冲突的 `evaluate_*_options` 标记 `@deprecated` 或委托至 `three_card_selector`；
  - **选项 B**：保留两套独立策略逻辑供离线模拟对比使用。

---

### 6.2 数据源、逻辑细节与潜在 Bug 待确认清单（14 项）

| 编号 | 问题点与精确位置 | 详细描述 | 待拍板 A / B 选项 |
| :---: | :--- | :--- | :--- |
| **Q1** | **双目录 SSOT 分叉**<br>[`manager.py:126-139`](file:///a:/working/core/season/manager.py#L126-L139)<br>[`web/studio_io.py:79,86`](file:///a:/working/web/studio_io.py#L79) | 当前全部工具/引擎优先读 `data/`，导致 `data/season_rules.yaml` 缺 `partners:`（而 `assets/seasons/season_2/data/season_rules.yaml` 有 `绒绒号船长`/`巧手工匠`/`大副`），且 `investment_environment_weights.json` 结构已分叉；`studio_io.py` 漏了 `/data/` 子目录。 | **A (推荐)**：确立 `assets/seasons/<active>/data/` 为唯一主真源（或明确 `data/` 为用户覆写层并由构建脚本单向同步），立即对齐两份 `season_rules.yaml` 并确认 `partners` 标准表以 `season_2/data` 为准还是模板示例为准；<br>**B**：以 `data/` 为唯一真源，删除或只读镜像 `assets/seasons/season_2/data/`。 |
| **Q2** | **`GLOBAL_MATCH_STATE` vs `MatchSessionStore` 恢复覆盖**<br>[`session_store.py:705-713,855-911`](file:///a:/working/core/state_machine/session_store.py#L855-L911) | `restore_to_runtime()` 恢复断点后未回写 `GLOBAL_MATCH_STATE`，下一帧 `arbiter` 因 `match_id` 不一致直接清空刚恢复的环境/策略字段；且 `DialogueStateNode` (`L190-233`) 优先读 `session_store` 反向于主链路。 | **A (推荐)**：确立 `GLOBAL_MATCH_STATE` 为运行时内存 SSOT，`restore_to_runtime()` 同步回写 `GLOBAL_MATCH_STATE` 并统一 `DialogueStateNode` 读源；<br>**B**：以 `MatchSessionStore` 为唯一主态并缩减 `GLOBAL_MATCH_STATE` 为纯镜像。 |
| **Q3** | **丹恒 4 选 1 羁绊主羁绊属性名笔误**<br>[`special_multi_select_node.py:709`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py#L709) | 代码读取 `getattr(self.policy_engine, "target_main_bond", "")`，但 `CurrencyWarPolicyEngine` 属性名为 `self.main_bond` (`L103`)，导致丹恒 4 选 1 永远无法命中当前主羁绊 `+100.0` 加权。 | **A (推荐)**：直接改为读取 `self.policy_engine.main_bond`；<br>**B**：保持现状不加权当前主羁绊。 |
| **Q4** | **丹恒双生临时羁绊目标角色硬编码**<br>[`special_multi_select_node.py:749`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py#L749) | `_step_danheng_bond_select` 结尾写死 `record_temporary_bond("丹恒·饮月", winner_bond)`；若场上仅上阵「丹恒·腾荒」而无「丹恒·饮月」，存在角色名错挂风险。 | **A (推荐)**：先检查场上/备战席实际在场的丹恒变体（`丹恒·饮月` / `丹恒·腾荒`），有谁记录谁（都不在时默认回退两者或饮月）；<br>**B**：保持固定记录 `"丹恒·饮月"`。 |
| **Q5** | **`empowered_synergy_roles` 生效范围**<br>[`currency_war_policy.py:677,841,510,1972`](file:///a:/working/core/decision/currency_war_policy.py#L677) | 巡海游侠/丹恒临时羁绊目前仅注入 `calculate_role_score`（`L677`），未注入 `evaluate_personalized_role_score` 的 `bond_bonus`、`derive_main_bond`、`is_qualified_support`、`plan_shop_decision` 与 `evaluate_combat_action_bidding._has_main_bond`。 | **A (推荐)**：抽取公共 `_get_effective_role_bonds(role_name)`，将临时羁绊统一计入评分、主羁绊推导与保底判定；<br>**B**：仅保留在 `calculate_role_score` 基础分中，不干预主羁绊推导。 |
| **Q6** | **「幕间茶歇」vs「幕后茶歇」命名与状态归属**<br>[`special_multi_select_node.py:45`](file:///a:/working/core/state_machine/nodes/special_multi_select_node.py#L45) | 源码过滤词写为 `"幕间茶歇"`，任务需求描述为“待新一代 YOLO 识别的幕后茶歇融入状态 0 (`SETTLEMENT`)”。 | **A (推荐)**：核实游戏实机截图原文后统一关键词（可同时兼容两词），按第 5.2 节在新 YOLO 类别落地后接入 `SETTLEMENT`；<br>**B**：暂不修改过滤词，待新 YOLO 权重训练完毕一并改造。 |
| **Q7** | **`TWIN_UNIT_GROUPS` 外置与实时人口计算**<br>[`board_ledger.py:242-269,622`](file:///a:/working/core/decision/board_ledger.py#L242-L269)<br>[`currency_war_policy.py:1033`](file:///a:/working/core/decision/currency_war_policy.py#L1033) | 双生同体共占 1 人口目前硬编码在 `board_ledger.py`；且 `record_deploy` (`L622`) 仍直接 `current_pop += 1`，`plan_shop_decision` (`L1033`) 回退 `len(occupied_field_units)` 未调 `count_effective_population`。 | **A (推荐)**：将 `twin_unit_groups` 迁入 `season_rules.yaml` 配置，并在 `record_deploy` 与 `plan_shop_decision` 统一使用 `count_effective_population`；<br>**B**：保持下帧 `sync_from_perception` 自动纠偏即可。 |
| **Q8** | **`SettlementStateNode` 立即重置 vs 延迟重置**<br>[`settlement_node.py:77-84`](file:///a:/working/core/state_machine/nodes/settlement_node.py#L77-L84) | `settlement_node` 连调 `mark_match_ended` 与 `reset_for_new_match` 立即改回 `is_match_ended=False`，且调用不存在的 `board_ledger.reset_for_new_match()`。 | **A (推荐)**：为 `BoardLedger` 补齐 `reset_for_new_match()`；并按第 4.4 节收口 `is_match_ended` 语义，避免瞬时自清竞态；<br>**B**：仅补齐 `BoardLedger.reset_for_new_match()` 方法保持调用流。 |
| **Q9** | **全局热键定义冲突 (`F7/F8/F9`)**<br>[`hotkey_manager.py:44-46,82-86`](file:///a:/working/core/infra/hotkey_manager.py#L44-L46)<br>[`README.md:106-110`](file:///a:/working/README.md#L106-L110) | 代码注册 `F8`=暂停、`F9`=抓拍、`Shift+Esc`=熔断；文档写 `F7`=暂停、`F8`=抓拍、`F9`=HUD 切换。 | **A**：以现有代码实现为准更新文档（`F8/F9/Shift+Esc`）；<br>**B**：按文档补齐 `F7` 暂停、`F8` 抓拍、`F9` HUD 切换热键。 |
| **Q10** | **战报导出链路断裂 (`ReportExporter`)**<br>[`gui/ipc_panels.py:65,1124,1144`](file:///a:/working/gui/ipc_panels.py#L65)<br>[`combat_analytics.py:133,145`](file:///a:/working/core/telemetry/combat_analytics.py#L133) | `core/telemetry/report_exporter.py` 缺失导致 GUI 战报导出按钮全部不可用，但 `CombatTelemetryCollector` 自身已完整实现 HTML/JSON 导出。 | **A (推荐)**：直接让 `gui/ipc_panels.py` 与 `ipc_console.py` 对接 `CombatTelemetryCollector`（或补充薄 `report_exporter.py` 转发并补全 `core/telemetry/__init__.py`）；<br>**B**：按独立规格重写 `ReportExporter`。 |
| **Q11** | **预留感知能力接线规划**<br>[`recognizer.py:763,1246,1325`](file:///a:/working/core/perception/recognizer.py#L763)<br>`A:\YOLO\deep_metric\gallery\partners\` | `estimate_star_from_roi`、`recognize_rois_ocr`、`skip_if_static=True` 与 `partners/` 11 张图库当前均在主循环中未启用。 | **A (推荐)**：先开启安全的 `skip_if_static` 节流与 `estimate_star_from_roi` 接入 `DiscrepancyArbiter` 灰度验证；`recognize_rois_ocr` 保留作独立接口，`partners/` 视 OCR 准确率按需启用；<br>**B**：仅保持 B 类预留不接入主循环。 |
| **Q12** | **`stage_schedule.json` 未消费阶段 & 补给阈值冲突**<br>[`stage_schedule.json:14-22`](file:///a:/working/data/stage_schedule.json#L14-L22)<br>[`currency_war_policy.py:1510`](file:///a:/working/core/decision/currency_war_policy.py#L1510) | `boss_stages` 与 `encounter_stages` 尚无状态机消费点；`plan_supply_decision` 函数默认 `role_refresh_threshold=150.0` 与 `SupplyStateNode` 的 `110.0` 不一致。 | **A (推荐)**：将 `plan_supply_decision` 默认阈值统一对齐为 `110.0`；在 `scorer.py` 中对 `PROTAGONIST_SELECT`/`ENCOUNTER` 注入与 `SUPPLY` 同构的阶段软加权；<br>**B**：暂仅对齐 `110.0` 默认值，`boss_stages`/`encounter_stages` 保持配置预留。 |
| **Q13** | **`settings.py` 未接线字段 & `ActionExecutor.drag` 停靠行为**<br>[`core/settings.py:269-316`](file:///a:/working/core/settings.py#L269-L316)<br>[`action.py:682-683`](file:///a:/working/core/infra/action.py#L682-L683) | `VisionSettings` 未入 GUI `SettingsAdapter`；`DeepMetricSettings` 剪枝开关与 `MouseSettings` 已删物理字段未接线；`drag()` 结束后仍强制 `park_cursor_safely()`，与 `click()` 默认不停靠不同。 | **A (推荐)**：将 `VisionSettings` 补入 `SettingsAdapter`，明确 `drag()` 是否取消末端停靠，并清理或重新暴露未接线配置字段以对齐 `docs/settings_guide.md`；<br>**B**：保留 `drag()` 末端安全停靠以防悬停提示遮挡槽位。 |
| **Q14** | **`arbiter.py:306-312` 覆写缓存穿透 & 利息保底机制**<br>[`arbiter.py:306-312`](file:///a:/working/core/state_machine/arbiter.py#L306-L312)<br>[`currency_war_policy.py:586-593`](file:///a:/working/core/decision/currency_war_policy.py#L586-L593) | ① 存在 YAML 规则即每帧重算 `SpecialOverrideRegistry`；② `calculate_interest_tier` 未接入 `plan_shop_decision`（目前走 `economy_willingness`）；③ `data/character_alias.json` 混存角色与装备别名靠隐式拆分；④ `max_strat_ref = max(3, ...)` (`shared_helpers.py:471`) 静默覆盖 `<3` 的配置；⑤ `shared_helpers._get_dual_matchers()` 缓存孤岛。 | **A (推荐)**：① 对纯 YAML 规则按 `(override_sig, rules_version)` 缓存；② 利息保护维持现有 `economy_willingness` 体系；③ 别名保持向后兼容、未来新赛季分文件；④ 解除 `max(3, ...)` 强制覆盖并统一委托 `SeasonAssetManager` Matcher；<br>**B**：保持现状等待进一步实机调优反馈。 |

---

## 第 7 章 分阶段零风险实施与实机图像推理等价回归验证路线

### 7.1 四阶段渐进式落地路线（每阶段独立可回滚）

| 阶段 | 核心任务与范围 | 风险控制与隔离手段 | 准出回归门槛 |
| :--- | :--- | :--- | :--- |
| **Phase 1：零风险工程加固与跨层 Bug 修复**（不拆分大文件） | 1. 修复 `gui_app.py:24` `sys.path` 倒序、`core/telemetry` 导出对接 GUI 战报、`gui/backend_bridge.py` Schema 属性名/`stage`/`round`/`VisionSettings` 缺陷；<br>2. 为 `special_multi_select_node` 3 个 JSON 加 `mtime` 缓存，优化 `arbiter` `rules_version` 缓存与 `Runner` 单帧 1 次 `update_from_perception`；<br>3. 为 `LiveGameRecognizer` 缓存/`_TEXT_PATCH_CACHE`/`CombatTelemetryCollector` 加锁，移除模块导入期 `basicConfig` 与提前 `timeBeginPeriod`；<br>4. 修复 `BoardLedger.reset_for_new_match()`、`restore_to_runtime()` 回写 `GLOBAL_MATCH_STATE`、`press_key()` 焦点校验；<br>5. 按用户拍板修复第 6 章确认项（如 `target_main_bond`、`data/` SSOT 对齐）。 | 每项修复独立提交，不改动类/模块拓扑结构；可通过 `git revert` 秒级回退单个修复点 | 1. 现有全部单元测试/集成/GUI/契约套件 **100% PASS**；<br>2. `--validate-season` `Errors: 0`；<br>3. 连续 10,000 帧压力压测 0 死锁、0 撕裂 |
| **Phase 2：高耦合底座与共享辅助收口** | 1. 拆分 `board_ledger.py` + `production_board_ledger.py`（消除反向依赖，落地 `_ledger/` 4 子模块）；<br>2. 拆分 `shared_helpers.py`（下沉原子函数至 `subtasks/` 消除双 OCR 单例，迁移三选一与弹窗拦截，Matcher 统一委托 `SeasonAssetManager`）；<br>3. 拆分 `match_state.py` + `session_store.py` 明确锁序与 SSOT；<br>4. 拆分 `season/manager.py` 与 `equipment_engine.py` + `equipment_reforge_engine.py`（清除硬编码 `season_2`）。 | 严格执行第 3 章 Facade 重导出契约；不删除任何测试依赖的历史属性 | 1. `tests/contract/test_public_api.py` 100% PASS；<br>2. `replay_dataset_benchmark.py` 离线回放与改造前输出 Diff 为 0 |
| **Phase 3：超大核心模块拆分与插件化** | 1. 拆分 `currency_war_policy.py` 为 `_policy/` 5 子模块（保持 `CurrencyWarPolicyEngine` Facade）；<br>2. 拆分 `recognizer.py` 为 `_recognizer/` 4 子模块（修正 `prefer_onnx=False` 与分段计时真实值）；<br>3. `special_multi_select_node.py` 插件化注册表落地（保留全部 B 类子状态与未知样本采集）；<br>4. 拆分 `scorer.py`（状态规则查表化）与 `runner.py` 协作者拆分。 | 采用**影子对比验证（Shadow Diff）**：拆分前后同时对固定样本运行旧/新逻辑，断言评分、选牌、动作元组 `(action_type, from_pos, to_pos)` 严格一致 | 1. 全量 140+ 自动化测试 100% PASS；<br>2. **图像推理与决策等价基线测试 100% 匹配（见 7.2 节）** |
| **Phase 4：文档对齐与新特性接入** | 1. 同步更新 `README.md`、`docs/architecture_overview.md`、`docs/settings_guide.md`、`docs/state_diagrams/`（补全 13 状态与 15 分类口径）；<br>2. 用户填表激活 `danheng_bond_select` / `chimera_garden` / U1 模板库；<br>3. 新一代 YOLO 模型到位后，按第 5.2 节接入「幕后/幕间茶歇」至 `SETTLEMENT`。 | 遵循第 5 章扩展契约，仅新增配置/插件与状态规则条目 | 实机全自动完成完整 1-1 至 3-7 对局闭环 + 热键 `Shift+Esc` 熔断毫秒级响应 |

---

### 7.2 实机图像推理等价回归验证路线（Golden Snapshot Equivalence）

由于 `currency_war_policy.py`、`recognizer.py`、`scorer.py`、`board_ledger.py` 与 `special_multi_select_node.py` 属于纯视觉决策核心，**仅靠 Mock 单元测试不足以证明零回归**。改造前后必须执行以下 **4 级实机截图等价回归**：

1. **基准黄金数据集采集（重构前冻结）**：
   - 从 `A:\working\captures\snapshots\` 与 `captures/bad_cases/` 抽取覆盖 **全 13 个 `StateID`**（含 `LOBBY`、`ENV_SELECT`、`STRATEGY_SELECT`、`SUPPLY`/`ARMAMENT_BOX`、`ENCOUNTER`、`DIALOGUE`、`PROTAGONIST_SELECT`、`SPECIAL_MULTI_SELECT`[列车/梦境/巡海/装备/黑市]、`SHOP_DECISION`、`COMBAT`、`SETTLEMENT`、`UNKNOWN`）的实机真实截图（建议 $\ge 100$ 帧）；
   - 在重构前基线代码上运行离线推理脚本（扩展自 [`tools/debug/replay_dataset_benchmark.py`](file:///a:/working/tools/debug/replay_dataset_benchmark.py) 与 [`tools/debug/diagnose_state_machine.py`](file:///a:/working/tools/debug/diagnose_state_machine.py)），固化每帧的 **Golden Snapshot JSON**：
     - 感知输出：YOLO 检测框数量/类别、`DeepMetric` Top-1 角色/装备名与相似度、OCR 文本；
     - 状态机输出：`MultiModalScorer.evaluate_state` 各状态得分与 `StarStateMachine.decide` 最终状态；
     - 决策输出：`plan_shop_decision` / `plan_supply_decision` / `evaluate_combat_action_bidding` / `plan_equipment_actions` 返回的 `action_type`、`tier`、`role_name`、`from_pos`、`to_pos`。
2. **双版本逐帧等价比对（Phase 2 & Phase 3 准出红线）**：
   - 在无头环境下对同一批实机截图运行改造后代码（开启真实 `best.pt` / `PP-OCRv4` / `DeepMetric` 推理）：
     - 感知等价：`detections` 框坐标误差 $= 0$，角色/装备识别名一致率 $= 100\%$（`tests/slow/test_models_smoke.py` 同源）；
     - 渲染像素等价：延续 [`tests/perf/test_visualizer_pixels.py`](file:///a:/working/tests/perf/test_visualizer_pixels.py) 验证 `ChineseLabelDrawer` / `render_full_annotations` 渲染结果一致；
     - 状态与决策等价：13 个状态判别结果一致率 $= 100\%$；`dry_run=True` 下每帧生成的决策 `action_type` 与目标坐标严格一致（主动修复的已确认 Bug 如 `target_main_bond` 等需在 Diff 白名单中显式注明）。
3. **跨局全生命周期状态回放演练**：
   - 构造包含「LOBBY 开局 → 1-1 环境/策略 → 伙伴对话 → 升星/丹恒双生/阿哈保护/拆装扳手 → 3-7 战斗 → SETTLEMENT 整局结算 → 下一局 LOBBY」的连续帧序列回放，验证第 4.4 节 8 项跨局重置不变量与断点续传 `restore_to_runtime()` 无残留污染。
4. **自动化回归基线命令**：
   ```powershell
   # 1. 公开接口与 Facade 符号契约校验
   & "A:\YOLO\.venv\Scripts\python.exe" -m pytest tests/contract/test_public_api.py -v

   # 2. 全量单元 / 集成 / 性能 / GUI 无头套件回归
   $env:QT_QPA_PLATFORM="offscreen"
   & "A:\YOLO\.venv\Scripts\python.exe" -m pytest tests/unit/ tests/integration/ tests/perf/ tests/gui/ tests/test_adversarial_m4_challenger.py tests/test_optimization_proposals_full.py tests/test_forensic_dynamic_trace.py -v

   # 3. 对抗压力测试与赛季资产闭合校验
   & "A:\YOLO\.venv\Scripts\python.exe" tests/stress_adversarial_harness.py
   & "A:\YOLO\.venv\Scripts\python.exe" main.py --validate-season

   # 4. 真实模型推理冒烟与离线数据集回放评测
   & "A:\YOLO\.venv\Scripts\python.exe" -m pytest tests/slow/test_models_smoke.py -v
   & "A:\YOLO\.venv\Scripts\python.exe" tools/debug/replay_dataset_benchmark.py
   ```

---

## 第 8 章 `/grill-me` v2 终版架构蓝图与三层彻底分离裁决

> **裁决状态**：用户 `/grill-me` 终版拍板生效（保留第 1–7 章完整历史盘点与 B 类清单作为基线，第 6 章待确认项按本终版蓝图定案）。

### 8.1 三层彻底分离边界（Layer ① / Layer ② / Layer ③）

工程按「**纯数据真源与仓储 → 零硬编码基础操作与通用机制 → 薄具体规则与节点插件**」三层彻底解耦，各层只允许单向向下依赖：

| 层级 | 职责边界 | 覆盖模块 / 目录 | 硬性红线约束 |
| :--- | :--- | :--- | :--- |
| **Layer ①：纯数据与配置仓储** | 唯一真源 (SSOT) 托管与线程安全 `st_mtime_ns` 只读缓存；消除双目录分叉与聚合旧文件 | `data/`（`season_rules.yaml`, `ui_keywords.yaml` 等）、`assets/seasons/`、`core/season/`（`repository.py`, `manager.py`, `_manager/`, `fuzzy_matcher.py`, `recommender.py`, `schema.py`）、`web/`、`main.py` | 1. `data/` 为唯一真源，`assets/seasons/season_2/data/`、`data/currency_war_data.json`、`core/season/season_4_7.py` 归档至 `assets/seasons/backups/legacy_archive/`；<br>2. 一切 `data/` 读取统一通过 `DataRepository` (`RLock` + `os.stat().st_mtime_ns`)，返回防御性副本；<br>3. `recommender.py` 收口为基于 `SeasonAssetManager` / `DynamicSynergyEngine` 的薄只读适配层。 |
| **Layer ②：基础操作与通用机制** | 提供通用棋盘台账、特质驱动注册表、感知推理、窗口/输入安全、遥测导出、通用三选一/刷新/预算循环流程模板与 GUI/桥接 | `core/decision/mechanics/`、`core/perception/_recognizer/`、`core/infra/`、`core/telemetry/`（含 `report_exporter.py`）、`core/state_machine/flows.py`、`core/state_machine/subtasks/`、`core/settings.py`（含 `HotkeySettings`）、`gui/backend_bridge.py`、`gui_app.py` | **零业务硬编码红线**：Layer ②（含 `core/decision/mechanics/` 与 `core/state_machine/flows.py`）**严禁出现任何中文角色名、装备名、羁绊名、玩法名或特定 UI 文案字面量**；所有角色特性由 `TraitRegistry` 从 `DataRepository.get_season_rules()` 数据驱动，所有关键字/打分/按钮定位由参数或策略协议注入。 |
| **Layer ③：薄具体规则与节点插件** | 承载赛季具体数值规则、选牌/商店/补给/战斗竞价策略与 13 个状态节点插件；保留所有既有 Facade 向后兼容 | `core/decision/rules/`、`core/decision/` 门面（`BoardLedger`, `CurrencyWarPolicyEngine`, `EquipmentManager`, `EquipmentReforgeEngine`, `DynamicSynergyEngine`, `SpecialOverrideRegistry`）、`core/state_machine/nodes/`（含 `_special_modals/` 插件注册表）、`scorer.py`、`arbiter.py`、`runner.py`、`match_state.py`、`session_store.py` | 1. 业务规则只读写 Layer ①（`DataRepository` / `season_rules.yaml` / `ui_keywords.yaml`）与 Layer ②（`TraitRegistry` / `flows.py` / `subtasks/`）；<br>2. 严禁修改既有业务逻辑与核心打分公式；<br>3. `BoardLedger`、`CurrencyWarPolicyEngine`、`EquipmentManager`、`LiveGameRecognizer` 等公开门面保持向后兼容。 |

### 8.2 所有旧壳退役与归档名单（v2 定案）

1. **`assets/seasons/season_2/data/`** → 归档至 `assets/seasons/backups/legacy_archive/season_2_data/`（消除与 `data/` 的双目录分叉；`assets/seasons/season_2/manifest.json` 标注 `"data_ssot": "data/"`）。
2. **`data/currency_war_data.json`（含 `.bak`）** → 归档至 `assets/seasons/backups/legacy_archive/`（全面切换为 `data/` 拆分真源，移除 `web/server.py`、`main.py`、`gui/app.py`、`recommender.py` 对其引用）。
3. **`core/season/season_4_7.py`** → 归档至 `assets/seasons/backups/legacy_archive/season_4_7.py`（清理 `__init__.py` 及全仓引用，统一调用 `get_season_manager().get_static_synergy_dataset()`）。
4. **`core/decision/production_board_ledger.py`** → 抽取真实被使用的 `StarLevel`、`SpecialEntityTrait`、`DiscrepancyArbiter` 至 `core/decision/mechanics/` 后，销毁 `ProductionStarAwareLedger` 旧壳并归档原文件至 `assets/seasons/backups/legacy_archive/`。
5. **`core/decision/dag_pipeline.py`** → 归档至 `assets/seasons/backups/legacy_archive/`，清理 `core/decision/__init__.py` 相关冗余导出。
6. **`HighPerformanceCaptureService`**（`core/infra/high_performance_capture.py`）与 **`AsyncActionExecutor`**（`core/infra/async_action_executor.py`）→ 退役重复外壳类；**保留**被生产主链路直接复用的底层原语：`LockFreeTripleBuffer`、`GeometryCache`、`MicrosecondTimer`、`AdaptiveWindMouse`。
7. **`core/decision/reroll_policy_plugin.py` 重复评估函数** → 退役与主流程冲突的 `evaluate_environment_options`、`evaluate_strategy_options`、`score_strategy_card`，保留 `StrategyRerollController` 与 `StrategyDecisionController` 门面及 CLI 入口并委托规范策略接口。

### 8.3 3 处核心细节修复裁决（v2 定案）

1. **细节修复 ①：丹恒 4 选 1 羁绊主羁绊属性名与落账角色修复（对应第 6.2 节 Q3/Q4）**
   - `special_multi_select_node.py` 中读取策略主羁绊的属性名由错误的 `target_main_bond` 修复为 `self.policy_engine.main_bond`，恢复当前主羁绊 `+100.0` 加权。
   - 临时羁绊记录不再写死 `"丹恒·饮月"`，改为先探测场上/备战席实际在场的丹恒变体（`丹恒·饮月` / `丹恒·腾荒`），按实际在场单位记录（均未检出时再安全回退）。
2. **细节修复 ②：`empowered_synergy_roles` 四路径统一生效（对应第 6.2 节 Q5）**
   - 抽取共享纯函数 `_get_effective_role_bonds(...)`，将局内临时赋能羁绊（巡海游侠、丹恒 4 选 1 等）一致计入：`calculate_role_score`、`evaluate_personalized_role_score` (`bond_bonus`)、`derive_main_bond`、`is_qualified_support` 全部 4 处路径。
3. **细节修复 ③：`twin_unit_groups` 外置配置与实时人口/跨局重置闭环（对应第 6.2 节 Q2/Q7/Q8）**
   - `twin_unit_groups`（如 `[["丹恒·饮月", "丹恒·腾荒"]]`）、`role_traits`、`ranger_excluded_roles`、`dreamweave_default_roles` 统一迁入 `data/season_rules.yaml` 由 `TraitRegistry` / `DataRepository` 驱动；`BoardLedger.count_effective_population`、`record_deploy`、`plan_shop_decision` 统一使用基于配置的去重人口计算。
   - 补齐 `BoardLedger.reset_for_new_match()`，并在 `MatchSessionStore.restore_to_runtime()` 恢复快照后同步回写 `GLOBAL_MATCH_STATE`，形成跨局重置与断点续传闭环。
   - 同步修复跨层 Bug：`web/studio_io.py` 补齐 `/data/` 路径对齐 `data/` SSOT；`gui/backend_bridge.py` 补齐 `VisionSettings`、修正 `breakpoints`/`multi_bonds`/`independent_bond` Schema 错配及 `stage`/`round` 真实读取；`core/telemetry/report_exporter.py` 补齐导出断链；`gui_app.py` 修正 `sys.path` 优先顺序；`core/perception/recognizer.py` 修复 `prefer_onnx=False` 覆写与真实分段耗时。

### 8.4 B 类未完成 / 预留功能强制保留清单（严禁误删）

1. **`special_multi_select_node.py` 预留分支与样本闭环**：
   - `danheng_bond_select`（`data/special_multi_select_weights.json` + `data/ui_keywords.yaml` 保留 `TODO_丹恒羁绊1..4` 与 `startswith("TODO_")` 自动过滤机制，填表即活）；
   - `chimera_garden`（`data/chimera_garden_weights.json` + `data/ui_keywords.yaml` 保留 `TODO_奇美拉1..2` 与 `TODO_` 自动过滤及阶段加权）；
   - `_save_unknown_modal_sample`（未知多选弹窗 10s 限流样本落盘 `captures/bad_cases/`）；
   - `_BG_BATTLE_EXCLUDE_KEYWORDS` 中的 `"幕间茶歇"` / `"幕后茶歇"`（`ui_keywords.yaml` 保留，待新 YOLO 类别落地后按第 5.2 节融入状态 0 `SETTLEMENT`）。
2. **`data/stage_schedule.json`**：保留 `supply_stages`、`boss_stages`、`encounter_stages` 三段结构与校验逻辑。
3. **感知与配装 B 类预留**：
   - `LiveGameRecognizer`：`estimate_star_from_roi`、`recognize_rois_ocr`、`is_static_frame` / `skip_if_static`、`A:\YOLO\deep_metric\gallery\partners\` 图库；
   - `BoardLedger` / `EquipmentManager`：`# TODO(视觉配装匹配预留)` 相关结构体与占位方法、`record_star_upgrade`、`can_upgrade`、`apply_character_equipment_overrides`。
4. **动态羁绊与 Schema 预留**：
   - `DynamicSynergyEngine`：`BoardStateEventBus`、`register_hero_root`、`set_wildcard_bonus`、`set_empowered_synergy_roles`、`StatModifier`；
   - `core/season/schema.py`：`BondInteractionMode.MODAL_SELECTION / TARGET_ALLY_UNIT`、`EmpowermentConfig.bond_row_preference`、`high_cost_support_roles`；
   - `core/season/lineup_codec.py`：`LineupCodec`、`TacticalBlueprint`、`StrategyImportHub`、`UserAccountProfile`（遵从角色本体/星魂暂不作为通用打分要点）。

### 8.5 Layer ① 稳定公开契约 (`DataRepository` & SSOT 配置结构)

- **`core/season/repository.py`**：
  - `DataRepository(data_dir: Optional[Union[str, Path]] = None)`
    - `data_dir -> Path`
    - `resolve_path(rel_path: Union[str, Path]) -> Path`
    - `exists(rel_path: Union[str, Path]) -> bool`
    - `get_mtime_ns(rel_path: Union[str, Path]) -> Optional[int]`
    - `get_json(rel_path: str, default: Any = None) -> Any`
    - `get_yaml(rel_path: str, default: Any = None) -> Any`
    - `get_season_rules() -> Dict[str, Any]`
    - `get_ui_keywords(section: Optional[str] = None) -> Dict[str, Any]`
    - `get_weights(name: str) -> Dict[str, Any]`
    - `invalidate(rel_path: Optional[str] = None) -> None`
  - `get_data_repository(data_dir: Optional[Union[str, Path]] = None) -> DataRepository`
- **`data/season_rules.yaml` 顶层键**：
  `season_id`, `season_name`, `candidate_main_bonds`, `hero_root_mapping`, `same_hero_equiv_groups`, `twin_unit_groups`, `ranger_excluded_roles`, `dreamweave_default_roles`, `role_traits`, `high_cost_support_roles`, `partners`, `dialogue_event`, `protagonist_event`, `bond_special_interactions`, `stage_schedule_ref`。
- **`data/ui_keywords.yaml` 顶层键**：
  `schema_version`, `lobby`, `combat`, `settlement`, `dialogue`, `protagonist`, `special_multi_select`, `three_card_and_modal`, `non_character_labels`。
