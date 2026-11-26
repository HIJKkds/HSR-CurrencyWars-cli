# 崩坏：星穹铁道 货币战争自动化 · 全局参数与分层设置手册

> **对应模块**：[`core/settings.py`](file:///a:/working/core/settings.py)  
> **基准版本**：`core` 2.4.1  
> **更新时间**：2026-11

本文档为《崩坏：星穹铁道》货币战争自动化系统的**中央参数配置手册**。
所有原先硬编码在决策、状态机、图像几何、动作执行等各业务模块中的阈值、系数、时序、锚点及关键词均已归集收敛至 [`core/settings.py`](file:///a:/working/core/settings.py)，采用强类型不可变数据类（`dataclass(frozen=True)`）进行组织，并通过全局默认单例 `GLOBAL_SETTINGS` 统一托管（共 14 大配置分组）。

---

## 一、 参数架构与使用规范

### 1. 快速读取方式
```python
from core.settings import GLOBAL_SETTINGS

# 1. 读取经济花销意向阶梯
tiers = GLOBAL_SETTINGS.economy.spend_willingness_tiers

# 2. 读取备战席容量上限
bench_cap = GLOBAL_SETTINGS.bench.capacity_limit

# 3. 读取安全停靠光标锚点 (0.02, 0.50)
park_pos = GLOBAL_SETTINGS.ui.park_cursor_safe_pos
```

### 2. 导出与访问规范
- `core/__init__.py` 导出了 `GLOBAL_SETTINGS`、基础 9 大配置类以及 `extract_slot_role_name` / `extract_slot_center` / `extract_slot_id` 三个槽位提取工具函数；全部 14 大配置类均可在 `core.settings` 直接导入。
- 各业务模块（`currency_war_policy.py`、`ocr_guards.py`、`interaction.py` 等）统一直接读取 `GLOBAL_SETTINGS.*` 对应字段；历史别名常量（如 `CANDIDATE_MAIN_BONDS`、`MAX_SUPPORT_UNITS`、`CONFIRM_KEYWORDS`）与重复属性别名（`park_cursor_anchor`、`key_hold_time_s`）已全面移除。

---

## 二、 14 大参数分组全览表

### 1. 经济系统参数 (`economy: EconomySettings`)
管理局内金币保留线、动态花销意愿阶梯与紧急买人加成。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `min_spend_gold_threshold` | `10` | `int` | 金币消费保留底线，低于该值时不执行刷新与非紧急购买 |
| `spend_willingness_tiers` | `((30, 0.20), (50, 0.52), (70, 0.85))` | `Tuple[Tuple[int, float], ...]` | 金币梯级花销意愿：<30 为 0.20，<50 为 0.52，<70 为 0.85 |
| `spend_willingness_default` | `1.0` | `float` | 金币 ≥ 70 时的最高花销意愿基础值 |
| `main_bond_urgency_count` | `3` | `int` | 场上核心羁绊单位数量紧迫警戒线（低于该值触发急迫买人加成） |
| `main_bond_urgency_bonus` | `1.0` | `float` | 核心羁绊缺人时的花销意愿附加值 |
| `gold_intention_random_range` | `(1.0, 2.0)` | `Tuple[float, float]` | 金币意向随机微扰区间 `uniform(1.0, 2.0)` |
| `gold_intention_threshold` | `1.0` | `float` | 判定是否继续刷新/升人口的综合阈值（乘积 ≥ 1.0 时操作） |
| `min_gold_to_sell_field` | `2` | `int` | 允许卖出场上低分单位的金币底线保护 |
| `shop_sell_refund` | `1` | `int` | 售卖角色的基准返还金币（记账用） |
| `auto_liquidate` | `True` | `bool` | 高保真搜牌/经济不足时是否允许自动清退低优先级备战单位变现 |

---

### 2. 商店系统参数 (`shop: ShopSettings`)
控制商店展开判定、卡槽去重与多选弹窗识别。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `max_pop_buy_exp_limit` | `10` | `int` | 允许自动购买经验升级人口的人口上限 |
| `shop_open_min_cards` | `2` | `int` | 判断当前商店面板是否展开的最小卡牌检出数 |
| `card_dedup_iou_x` | `0.50` | `float` | 商店卡槽 X 轴重叠去重 IoU 阈值 |
| `card_dedup_iou_y` | `0.40` | `float` | 商店卡槽 Y 轴重叠去重 IoU 阈值 |
| `low_similarity_threshold` | `85.0` | `float` | 弹窗选项卡低相似度判定阈值（低于该值自动选取最左侧选项） |
| `buy_score_threshold` | `105.0` | `float` | 角色购买门槛评分（score 大于该值即可购买） |

---

### 3. 备战席与角色估值参数 (`bench: BenchSettings`)
管理备战席容量、淘汰排序、辅助保护与羁绊倍率。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `capacity_limit` | `9` | `int` | 备战席绝对槽位上限 |
| `default_capacity` | `8` | `int` | 备战席常规默认容量 |
| `max_capacity` | `9` | `int` | 备战席扩展最大容量 |
| `eviction_unknown_role_score`| `10.0` | `float` | 满席淘汰未知/未识别占位角色的基准估值分（优先清退） |
| `low_score_sell_threshold` | `0.0` | `float` | 场上主动出售极低分单位的分数门槛 |
| `max_support_units` | `2` | `int` | 免死保护的高权重外援强力辅助角色最大配额数 |
| `support_score_threshold` | `100.0` | `float` | 无主羁绊角色被认定为合格强力辅助的得分阈值 |
| `support_secondary_score_threshold`| `100.0` | `float` | 命中派生副羁绊的外援辅助合格得分阈值 |
| `default_base_score` | `100.0` | `float` | 角色未自定义分数时的默认基础分（全梯度统一保底） |
| `field_bond_weight` | `1.0` | `float` | 主羁绊推算时场上角色的统计权重 |
| `bench_bond_weight` | `0.5` | `float` | 主羁绊推算时备战席角色的统计权重 |
| `main_bond_multiplier` | `5.0` | `float` | 角色评分中核心主羁绊的倍率系数 |
| `secondary_bond_multiplier` | `1.5` | `float` | 角色评分中派生副羁绊的倍率系数 |
| `client_override_bond_weight`| `50.0` | `float` | 用户在客户端手动锁主羁绊时的超高覆盖权重 |
| `client_override_char_bonus` | `1000.0` | `float` | 用户在客户端手动指定核心心愿角色时的超额加分 |
| `candidate_main_bonds` | 23 项 S2 羁绊元组 | `Tuple[str, ...]` | 参与主羁绊推算的 S2 在役候选羁绊池（优先由 `season_rules.yaml` 加载） |
| `high_cost_support_roles` | `()`（空元组） | `Tuple[str, ...]` | **用户显式指定/自定义的特定高费辅助角色名单**（空时不对 4~5 费角色自动叠加高费辅助加分或账号档案高费辅助倍率；可通过 `season_rules.yaml`、UI/API 或策略实例 `set_high_cost_support_roles()` 显式指定） |
| `cost_to_base_score` | `{1: 100, 2: 100, ...}` | `Dict[int, float]` | 1~5 费用到基础分映射表（默认统一为 100.0） |

---

### 4. 装备与道具管理参数 (`equipment: EquipmentSettings`)
定义装备分类集合、特殊消耗箱白名单与穿戴上限。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `max_non_basic_per_hero` | `3` | `int` | 单个英雄允许穿戴的非基础进阶成装上限（满 3 件不穿戴） |
| `right_zone_x_ratio` | `0.75` | `float` | 屏幕右侧独立装备栏 X 轴起始比例界限 |
| `cell_grouping_divisor` | `40` | `int` | 槽位网格聚类除数（像素） |
| `click_box_half_size` | `15` | `int` | 特殊物品原地点击保护框半长（像素），统一为 15px |
| `click_cooldown_s` | `1.0` | `float` | 道具点击操作冷却间隔（秒） |
| `whitelist_max_clicks` | `10` | `int` | 白名单特殊物品单场最大允许连续点击上限 |
| `unknown_item_max_clicks` | `1` | `int` | 未知物品单场最大允许尝试点击上限 |
| `synthesis_bonus_score` | `1.0` | `float` | 角色身上合成进阶装备的优先级加成 |
| `default_fallback_score` | `60.0` | `float` | 装备评分兜底分值 |
| `default_item_score` | `1.0` | `float` | 未知装备基准评分 |
| `ignored_tool_items` | 18 项工具名/缩写集合 | `FrozenSet[str]` | **工具黑名单**：`yjl`, `czbs`, `jmczbs`, `tqfyk` 及拆装扳手、特权赋予卡等全称/别名，严禁拖拽 |
| `clickable_special_items` | 18 项箱子/盲袋名集合 | `FrozenSet[str]` | **特殊物品白名单**：`jywzx`, `xhmd` 及简易武装箱、星徽盲袋等全称/别名，优先原地点击打开 |
| `basic_equipment_names` | 20 项散件名/拼音集合 | `FrozenSet[str]` | 10 件基础散件的中文全称及拼音代码（以太钻头、光能电池、红钻、蓝钻等） |

---

### 5. 棋盘聚类与站位参数 (`placement: PlacementSettings`)
控制槽位去重合并与前后排空间几何切分。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `cluster_tolerance` | `60.0` | `float` | 棋盘槽位空间欧氏距离去重聚类容差（像素） |
| `bench_top_y_ratio` | `0.85` | `float` | 底部备战席顶部 Y 轴比例界限 |
| `equip_association_y_min` | `-20.0` | `float` | 装备关联角色 Y 轴相对吸附最小偏移 |
| `equip_association_y_max` | `130.0` | `float` | 装备关联角色 Y 轴相对吸附最大偏移 |
| `equip_half_width_min` | `50.0` | `float` | 装备关联角色的最小半宽容差 |
| `equip_half_width_margin` | `20.0` | `float` | 装备关联角色的扩展边距容差 |
| `row_separation_min_span_px` | `85.0` | `float` | 前后排切分 Y 轴跨度最小像素 |
| `row_separation_min_span_ratio`| `0.09` | `float` | 前后排切分 Y 轴跨度屏幕比例 |
| `row_threshold_y_fallback` | `0.52` | `float` | 前后排 Y 轴分界兜底比例（当聚类跨度不足时使用） |

---

### 6. OCR 文本识别与安全门禁参数 (`ocr: OCRSettings`)
管理确认按钮定位、出战行动中拦截与结算流转。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `confirm_class_names` | `("btn_battle", "btn_confirm")` | `Tuple[str, ...]` | 确认类按钮的 YOLO 目标类别候选 |
| `action_in_progress_keywords`| `("敌方行动中", "我方行动中", "行动中")` | `Tuple[str, ...]` | **行动门禁关键词**：检测到直接拦截出战点击 |
| `confirm_required_keywords` | `("确认选择", "确认", "确定", "认选择")` | `Tuple[str, ...]` | **确认按钮必含词**：严格保留“确认/选择”语义（见下文解耦说明） |
| `confirm_forbidden_keywords`| `("出战", "战斗", "敌方行动中", "我方行动中", "行动中")` | `Tuple[str, ...]` | **确认按钮禁用词**：防止误将出战/战斗识别为弹窗确认 |
| `settlement_keywords` | `("空白处", "胜利", "战败", "结算", "下一页", "下页", "继续", "离开")` | `Tuple[str, ...]` | **结算流转词**：专门用于推进战斗/关卡结算 |
| `confirm_general_keywords` | `("确认", "确定", "选择", "战斗", "下一页", "下页")` | `Tuple[str, ...]` | 通用广义推进关键词 |
| `encounter_high_risk_keywords`| `("极难", "强敌", "死斗", "精英")` | `Tuple[str, ...]` | 遭遇战高难度选择关键词 |
| `encounter_low_risk_keywords` | `("普通", "巡逻", "巡查", "轻松")` | `Tuple[str, ...]` | 遭遇战低难度选择关键词 |
| `det_skip` | `True` | `bool` | 数字区域是否优先启用 RapidOCR Det-skip 旁路直通 |
| `clean_confusions` | `True` | `bool` | 是否启用 OCR 数字混淆字符清洗 (`O->0`, `B->8` 等) |
| `ocr_timeout` | `25` | `int` | 单帧 OCR 请求超时保护上限 |

> [!IMPORTANT]
> **关于 `confirm_required_keywords` 与 `settlement_keywords` 严格解耦的原因**：  
> 在先前的版本中，若将“下一页/下页/继续/离开”混入 `confirm_required_keywords`，当处于三选一弹窗或商店界面时，如果画面左上角或右上角残存有历史结算提示词，OCR 定位器会误把非弹窗区域判定为“确认按钮”，从而导致弹窗未正常确认或提前触发错误分支。因此，`confirm_required_keywords` 仅严格收敛为【确认选择 / 确认 / 确定 / 认选择】；而翻页与离开等推进词完全交由 `settlement_keywords` 与 `SettlementStateNode` 单独消费。

---

### 7. UI 相对锚点与安全坐标参数 (`ui: UISettings`)
统管全部分辨率适配的比例锚点与光标停靠区。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `bench_zone_sell_left` | `(0.0475, 0.85)` | `Tuple[float, float]` | 备战席角色向左下角拖拽出售的标准目标锚点比例 |
| `bench_zone_sell_right` | `(0.9525, 0.85)` | `Tuple[float, float]` | 备战席角色向右下角拖拽出售的对称备用锚点比例 |
| `sell_zone_fallback_x_ratio` | `0.0475` | `float` | 出售区兜底 X 轴比例（对外接口契约字段） |
| `sell_zone_fallback_y_ratio` | `0.85` | `float` | 出售区兜底 Y 轴比例（对外接口契约字段） |
| `target_aspect_ratio` | `16.0 / 9.0` | `float` | 目标设计视口宽高比 (1.7778) |
| `park_cursor_safe_pos` | `(0.02, 0.50)` | `Tuple[float, float]` | **左侧安全停靠锚点**：动作执行完毕后光标停靠区 |

> [!NOTE]
> `park_cursor_safe_pos` 将光标停留在屏幕最左侧中部 `(0.02, 0.50)` 安全留白区，彻底避免光标停留在右侧引起装备栏、右下角出战按钮或卡牌的悬浮提示与高亮穿透。

---

### 8. 时序与执行延迟参数 (`timing: TimingSettings`)
管理模拟拟人输入延迟、贝塞尔步数与调度时钟。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `modal_card_to_confirm_delay_s`| `0.20` | `float` | 弹窗中卡片选中后到点击确认按钮之间的等待延时（秒） |
| `click_min_delay_ms` | `100` | `int` | 拟人点击按下至抬起的最小保持时间（毫秒） |
| `click_max_delay_ms` | `180` | `int` | 拟人点击按下至抬起的最大保持时间（毫秒） |
| `click_delay_sigma` | `15.0` | `float` | 点击保持时间高斯正态分布标准差（毫秒） |
| `fast_restore_delay_s` | `0.015` | `float` | 瞬时还原模式下光标归位的延时（秒） |
| `drag_duration_s` | `0.35` | `float` | 三阶贝塞尔拖拽的基准耗时（秒） |
| `drag_steps` | `15` | `int` | 贝塞尔轨迹插值采样步数 |
| `drag_clip_margin` | `40` | `int` | 拖拽时屏幕物理边界防越界留白边距（像素） |
| `key_press_hold_s` | `0.05` | `float` | **键盘按键模拟按住时长**（秒） |
| `visual_transition_timeout_s` | `0.55` | `float` | 动作执行后等待画面产生视觉流转的最大单帧超时（秒） |
| `visual_transition_poll_interval_s` | `0.08` | `float` | 视觉流转确认时的多帧轮询间隔（秒） |
| `runner_loop_tick_target_s` | `0.5` | `float` | 全自动对局后台主调度循环的单帧目标节拍（秒） |

---

### 9. 策略与三选一协同加权参数 (`strategy: StrategySettings`)
控制强化投资策略与局内环境三选一的偏好评分与刷新策略。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `target_strategy_bonus` | `200.0` | `float` | 匹配到用户在客户端指定的预设心愿策略/环境时的超高加分 |
| `env_t0_bonus` | `50.0` | `float` | 投资环境中 T0 最高评级选项的额外附加分 |
| `env_high_tier_score` | `95.0` | `float` | 判断是否刷出高权重环境卡的分数门槛 |
| `strat_high_tier_score` | `85.0` | `float` | 判断是否刷出高权重策略卡的分数门槛 |
| `max_strategy_refreshes` | `3` | `int` | 强化策略三选一最大允许骰子刷新次数 |
| `max_env_refreshes` | `1` | `int` | 投资环境三选一最大允许刷新次数 |
| `dual_pool_min_conf` | `0.70` | `float` | 投资环境与策略双池 OCR 分流判定的置信度门槛 |
| `role_synergy_score` | `25.0` | `float` | 策略卡联动当前场上已部署主力角色时的协同加分 |
| `main_bond_synergy_score` | `30.0` | `float` | 策略卡联动核心主羁绊时的协同加分 |
| `sec_bond_synergy_score` | `15.0` | `float` | 策略卡联动派生副羁绊时的协同加分 |
| `env_default_base_score_reroll`| `60.0` | `float` | 速刷模式下环境卡默认基础分 |
| `env_default_base_score_node` | `50.0` | `float` | 节点流转模式下环境卡默认基础分 |
| `strat_default_base_score` | `50.0` | `float` | 策略卡默认基础分 |
| `roll_mode` | `'存护慢搜 (卡 50G Slow Roll)'` | `str` | D 牌经济节拍模式 |
| `finisher_mult` | `3.5` | `float` | 听牌高持有量时的追三绝杀乘数 |
| `dying_hp` | `20` | `int` | 触发濒死保命花光金币的血量阈值 |
| `break_penalty` | `250.0` | `float` | 非濒死阶段破息买卡的高额评分惩罚 |

---

### 10. 画面捕获与几何缓存参数 (`capture: CaptureSettings`)
控制 WGC 三缓冲采集与客户区几何缓存策略。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `triple_buffer_enabled` | `True` | `bool` | 是否启用 `LockFreeTripleBuffer` 零拷贝三缓冲 |
| `pin_consumer` | `True` | `bool` | 消费者读取期间是否锁定槽位防撕裂 |
| `max_fps` | `60` | `int` | 后台抓图循环最大帧率上限 |
| `geometry_cache_ttl_s` | `0.15` | `float` | Win32 窗口客户区矩形缓存 TTL（秒） |
| `target_width` | `1920` | `int` | 参考设计视口宽度（像素） |
| `target_height` | `1080` | `int` | 参考设计视口高度（像素） |
| `aspect_ratio` | `16.0 / 9.0` | `float` | 参考视口宽高比 |
| `use_win32_printwindow` | `True` | `bool` | 是否允许 Win32 `PrintWindow` 兜底抓图 |

---

### 11. 拟人鼠标与微秒定时参数 (`mouse: MouseSettings`)
控制 `AdaptiveWindMouse` 物理轨迹与 `MicrosecondTimer` 时序行为。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `wind_mouse_enabled` | `True` | `bool` | 是否启用自适应紧迫度 WindMouse 物理轨迹 |
| `max_step` | `41.23` | `float` | 单步最大允许像素位移上限 |
| `gravity` | `9.0` | `float` | 引力收敛强度系数 |
| `wind` | `3.0` | `float` | 随机风扰波动强度系数 |
| `damping_dist` | `15.0` | `float` | 末端弹簧阻尼触发距离（像素） |
| `target_tolerance` | `1.5` | `float` | 终点吸附收敛容差（像素） |
| `urgency_mu` | `0.5` | `float` | 默认动作紧迫度参数 $\mu \in [0, 1]$ |
| `winmm_hybrid_timer` | `True` | `bool` | 是否启用 winmm 1ms + 自旋混合定时器 |

---

### 12. YOLO 类别惩罚与置信度参数 (`detection_loss: DetectionLossSettings`)
管理训练非对称类别权重与推理阶段关键 UI 门限。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `weight_btn_battle` | `3.0` | `float` | `btn_battle` 出战按钮训练惩罚乘数 |
| `weight_slot_shop` | `1.5` | `float` | `slot_shop` 商店卡槽训练惩罚乘数 |
| `weight_slot_item` | `2.0` | `float` | `slot_item` 装备槽位训练惩罚乘数 |
| `focal_gamma` | `1.5` | `float` | Focal Loss 调制指数 $\gamma$ |
| `small_target_boost` | `1.3` | `float` | 小目标回归增强系数 |
| `btn_battle_conf` | `0.25` | `float` | 出战按钮推理阶段检出置信度阈值 |

---

### 13. 深度度量与特征检索参数 (`deep_metric: DeepMetricSettings`)
控制 `LiveGameRecognizer` 向下游 `DeepMetricEngine` 透传的骨干网络与 HNSW/色彩门禁配置。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `backbone` | `'mobilenet_v3'` | `str` | `LiveGameRecognizer` 默认特征骨干网络 (`mobilenet_v3` / `dinov2`) |
| `embedding_dim` | `576` | `int` | 特征向量维度 (`mobilenet_v3` 为 576，`dinov2` 为 384) |
| `hnsw_m` | `32` | `int` | `FaissHNSWIndexer` 图近邻边数 `M` |
| `hnsw_ef_search` | `64` | `int` | HNSW 检索阶段 `efSearch` 宽度 |
| `hnsw_ef_construction`| `64` | `int` | HNSW 构建阶段 `efConstruction` 宽度 |
| `cluster_sim_threshold`| `0.8` | `float` | `AdaptiveClusterColdStart` 新类增量聚类阈值 |
| `min_cluster_samples` | `3` | `int` | 增量聚类形成伪标签的最小样本数 |
| `fuse_color_score` | `True` | `bool` | 是否开启 HSV 二维直方图空间色彩融合校验 |
| `color_score_weight` | `0.25` | `float` | 色彩直方图分数在总置信度中的权重 |
| `gemm_accel` | `True` | `bool` | 是否开启 Level 3 BLAS 批量矩阵 GEMM 检索 |

---

### 14. 赛季特化与重铸开关参数 (`season: SeasonSettings`)
配置开局伙伴偏好与拆装扳手/冶金炉重铸使能开关。

| 参数名 | 默认值 | 类型 | 含义与业务说明 |
| :--- | :--- | :---: | :--- |
| `partner` | `'绒绒号船长 (经济特化)'` | `str` | S4.7 奇遇首选伙伴策略（对齐 `SEASON_4_7_PARTNERS`） |
| `czbs` | `True` | `bool` | 是否启用拆装扳手 (`czbs`) 自动剥离神装 |
| `yjl` | `True` | `bool` | 是否启用冶金炉 (`yjl`) 冗余散件重铸 |

---

## 三、 通用槽位与检测目标解析纯函数

为消除业务代码中解析槽位角色名、中心坐标与序号的多处冗余判断，`core.settings` 提供了三个统一的工业级安全解析函数：

```python
from core.settings import extract_slot_role_name, extract_slot_center, extract_slot_id

# 1. 安全提取角色名
# 兼容 FieldSlotState, BenchSlotState, ItemSlotState, YOLO 检测字典及纯字符串
# 安全保障：自动剔除 "empty"，解析失败返回空字符串 ""，绝不返回对象 repr
name = extract_slot_role_name(slot_or_detection)

# 2. 精确计算中心坐标 (x, y)
# 优先读取 center 字段；若中心为 (0,0) 或缺失，则根据 box 包围盒计算中心点；退化盒安全返回 (0,0)
center_x, center_y = extract_slot_center(slot_or_detection)

# 3. 提取整数槽位序号 ID
# 自动兼容 slot_id, slot_index 并安全强转 int
slot_id = extract_slot_id(slot_or_detection)
```

---

## 四、 分层多层参数覆盖机制

系统参数采用纯数据类管理，支持无侵入的多层动态覆盖：
```mermaid
flowchart TD
    Base["基准配置: GLOBAL_SETTINGS"] --> Layer1["第 1 层: 用户 UI 预设 (激进利息 / 稳健升级 / 保命强搜)"]
    Layer1 --> Layer2["第 2 层: 心愿主羁绊偏好 (开拓银轨 / 追击 / 幻月游戏等特化) 与自定义高费辅助名单"]
    Layer2 --> Layer3["第 3 层: 局内选定投资环境与策略的动态修正"]
    Layer3 --> Layer4["第 4 层: 实时血量自适应加权 (濒死血量强制清空金币找人)"]
    Layer4 --> Effective["最终生效运行时配置 (Runtime Active Settings)"]
```

在任何业务决策点，均可基于当前局势无损衍生出带上下文的配置实例，而无需改动底层通用逻辑。
