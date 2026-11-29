# 货币战争 S2「入画奇航 V4.7」状态机与视觉感知混沌/压力测试报告

> **[路径迁移声明]** 本文为历史快照，原 `working/` 目录现已正式更名为 `autochess/`，下文涉及 `working/` 的路径请等价理解为 `autochess/`。

- **测试日期**：2026-11-28
- **测试范围**：星型反应式状态机 (`StarStateMachine`)、表驱动评分规则 (`_scorer/state_rules.py`)、特殊多选弹窗插件 (`nodes/modals/*`)、弹窗低相似度守卫 (`modal_guard.py`)、交互几何校验 (`subtasks/interaction.py`)、真实深度度量引擎与槽位匹配 (`DeepMetricEngine` + `SlotMetricMatcher`)
- **测试脚本**：`working/tests/unit/test_stress_extreme_statemachine_and_perception.py`
- **执行命令**：`A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest tests/unit/test_stress_extreme_statemachine_and_perception.py -vv`（工作目录：`A:\StarRailAutoChess\working`）
- **实测总览**：**14 个多帧连续模拟压力测试 → 11 PASSED / 3 FAILED（全部为如实暴露的真实代码缺陷 `[FOUND_BUG]`，累计定位 5 项 P0/P1/P2 缺陷）**

---

## 一、联网真实实机流程与机制规律梳理

本次通过公开百科资料检索（未绕过任何验证码或登录墙）核对了「货币战争」及 S2「入画奇航 V4.7」真实对局机制：
- [BWiki 崩坏：星穹铁道 - 货币战争总览](https://wiki.biligame.com/sr/%E8%B4%A7%E5%B8%81%E6%88%98%E4%BA%89)
- [BWiki 崩坏：星穹铁道 - 货币战争•入画奇航 (V4.7)](https://wiki.biligame.com/sr/%E8%B4%A7%E5%B8%81%E6%88%98%E4%BA%89%E2%80%A2%E5%85%A5%E7%94%BB%E5%A5%87%E8%88%AA)
- [BWiki 崩坏：星穹铁道 - 羁绊一览（入画奇航）](https://wiki.biligame.com/sr/%E7%BE%81%E7%BB%8A%E4%B8%80%E8%A7%88)

结合 S2 入画奇航实机玩法规律，打破常规线性顺序的极端界面/感知高危场景归纳为：
1. **常驻羁绊 HUD 与即时中断弹窗叠加**：激活 2/4/6「开拓银轨」后，棋盘左上角常驻开拓力 HUD 徽章（`slot_special_shop`）；商店买卡/部署角色凑齐羁绊瞬间会立即弹出「列车商店」，此时半透明遮罩下仍会漏检背景商店的 `btn_refresh` / `btn_buy_exp` / `slot_bench` / `num_gold`。反之，常规金币商店展开时左上角 HUD 徽章同样存在，必须严格区分「真列车商店弹窗」与「携带常驻 HUD 的常规金币商店」。
2. **单次部署触发多羁绊连环抢占弹窗**：S2 赛季包含「丹恒双生（召唤/连击/守护/反击 4 选 1）」「奇兽花园/奇美拉花园」「巡海游侠」「梦境交织（共舞 2 人）」等触发式多选弹窗，单次上阵第 2 个关键角色可能在数秒内连续弹出 2~4 层不同弹窗，且在动画未播完时偶发「当前情况下不可调整 / 前置流程未完成，请稍后再试」Toast 提示。
3. **跨位面与奇遇界面边界混淆**：3 个位面间交替出现「位面首领预览（高瘦 `bossck` 334x783 卡框）」「幕间茶歇（左侧大立绘 `slot_partner` + 0→1→2 按钮推进确认）」「投资环境/投资策略（2~4 卡）」「遭遇节点（2 卡难度选择）」「主角光环（2 卡 + 棋盘）」「大厅多模式按钮（标准博弈/超频博弈）」，任何边界误判都会造成误重置整局或误点出战。
4. **视觉与几何极端噪声**：3D 角色待机动作导致 `slot_front`/`slot_item` 框数 ±1 抖动；星徽图标（开拓银轨星徽、梦境交织星徽、奇兽花园星徽、幻月游戏星徽等）外观接近，暗光/模糊/±4px 框偏极易串号；未知新弹窗截图若被度量引擎误匹配为角色会导致常规商店误买扣金币。

---

## 二、14 个多帧连续模拟压力测试结果汇总表

| # | 测试用例 | 覆盖场景 | 结果 | 关键观测 / 暴露缺陷 |
|---|---|---|---|---|
| 1 | `test_01_train_shop_instant_popup_over_transparent_shop_bg` | 买卡凑齐 2 开拓银轨立即弹出列车商店（半透明背景漏检） | **PASS** | 首帧滑入 L1 拦截成功，第 2 帧快速放行至 `SPECIAL_MULTI_SELECT`，正确买走最高权重 `星期日` |
| 2 | `test_02_train_shop_remaining_1_to_3_cards_low_power_exit_and_unsynced_ledger` | 列车商店剩余 1~3 卡、开拓力不足退出、台账未同步首帧弹窗 | **PASS** | 空台账首帧弹窗、剩 1 卡可买、开拓力=5 买不起安全退出全部通过 |
| 3 | `test_03_deploy_second_unit_triggers_four_chained_modals_then_returns_prep` | 部署瞬间连环弹出：丹恒4选1 → 奇美拉 → 巡海游侠 → 梦境交织 → 退回整备 | **PASS** | 4 层连环抢占全部精准路由并落库，结束后 2 帧收敛回 `COMBAT` |
| 4 | `test_04_permanent_hud_special_shop_badge_in_combat_and_regular_shop` | 常驻左上角 `slot_special_shop` 在 `COMBAT` 与常规 `SHOP_DECISION` 间切换 | **BUG (FAIL)** | **4A(COMBAT) 通过，4B 命中 P0 真缺陷 [BUG-01]**：2 开拓银轨激活后打开常规金币商店被误劫持为 `SPECIAL_MULTI_SELECT` |
| 5 | `test_05_25_frame_screen_transition_slide_in_fast_pass_and_3d_jitter` | 25 帧切屏过渡（首帧保护 + 2 帧快放 + 3D 晃动 ±1 + 6 帧防卡死） | **PASS** | 全部 25 帧状态流转与抖动容错符合预期 |
| 6 | `test_06_dreamweave_unavailable_toast_anti_loop_graceful_exit` | 梦境交织「当前情况下不可调整 / 前置流程未完成」防死循环退出 | **BUG (FAIL)** | **命中 P1 真缺陷 [BUG-02] & [BUG-03]**：全卡不可调时 `DreamweaveHandler.match()` 返回 `None`，落入 `UnknownModalHandler` 死循环盲点最左卡；全屏 Toast 未被拦截 |
| 7 | `test_07_dreamweave_already_selected_anti_deselect_and_emblem_role` | 梦境交织「已选择」防反选 + 佩戴星徽未入库角色（昔涟） | **PASS** | 已选满 2 人仅点击 1 次确认键，零反选 |
| 8 | `test_08_tea_break_large_partner_no_match_reset_and_two_step_confirm` | 幕间茶歇大立绘 0→1→2 按钮推进与两步确认，防误触整局重置 | **PASS** | `match_id` / `stage="2-3"` / `hp=82` 完整保留，无误重置 |
| 9 | `test_09_confusable_state_boundaries` | `BOSS_PREVIEW` 与常规卡并存、`PROTAGONIST` vs 2 卡 `ENCOUNTER`、多 `btn_battle` 大厅 | **PASS** | 4 组易混淆边界全部正交区分，无串台 |
| 10 | `test_10_extreme_ocr_noise_split_chars_garbled_and_empty` | OCR 拆字 `"确 认 选 择"`、`"开拓力:?"`、乱码、空串 | **PASS** | 拆字确认键正确命中，开拓力乱码安全返回 `None` 并优雅退出 |
| 11 | `test_11_metric_unavailable_and_unknown_low_similarity_modal_fallback` | `metric_unavailable=True` 保护 + 未知低相似度弹窗安全兜底 | **PASS** | 度量不可用时禁止盲点；未知低相似度弹窗正常走最左卡兜底 |
| 12 | `test_12_malformed_geometry_negative_oob_zero_area_boxes` | 负坐标、越界框、零面积框、倒置框在点击与感知裁剪层的防御 | **BUG (FAIL)** | **命中 P1/P2 真缺陷 [BUG-04] & [BUG-05]**：`click_target` 放行负坐标与越界框；`SlotMetricMatcher` 负坐标发生 NumPy 负索引回绕切到右下角 |
| 13 | `test_13_real_deep_metric_emblem_anti_confusion_under_extreme_visual_noise` | 真实 `DeepMetricEngine` + `SlotMetricMatcher` ±4px + 模糊 + 暗光星徽防串号 | **PASS** | 4 枚高相似星徽（开拓银轨/梦境交织/奇兽花园/幻月游戏）在极端视觉噪声下 100% 准确零串号 |
| 14 | `test_14_real_deep_metric_unknown_non_character_modal_anti_misbuy` | 真实 `DeepMetricEngine` + `SlotMetricMatcher` 非角色未知弹窗截图防误买 | **PASS** | 非角色弹窗图无高置信误识，`DecisionMakeNode` 未发生 `shop_buy` 误买扣金币 |

---

## 三、发现的真实缺陷清单（P0 / P1 / P2）与根因/修复建议

### [BUG-01]（P0 - 严重死循环/功能阻断）2 开拓银轨激活后，常驻 `slot_special_shop` HUD 徽章劫持常规金币商店
- **触发用例**：`test_04_permanent_hud_special_shop_badge_in_combat_and_regular_shop`
- **缺陷位置**：`working/core/state_machine/_scorer/state_rules.py:579-627`（`_has_train_shop_strong_signal`）与 `working/core/state_machine/nodes/modals/train_shop.py:303-305`（`TrainShopHandler.match`）
- **根因分析**：
  1. 在 `state_rules.py:581-598` 中，只要帧内同时出现 `slot_special_shop >= 1`、`1 <= shop_count <= 5` 且 `is_train_shop_bond_active(...) == True`，`_has_train_shop_strong_signal()` **直接无条件返回 `True`**。
  2. 真实对局中，凑齐 2 开拓银轨后左上角开拓力 HUD 徽章（`slot_special_shop`）常驻可见。当玩家打开**常规金币商店**（含 5 张高相似度常规角色 `slot_shop` + `btn_refresh` + `btn_buy_exp` + `num_gold`）时，`_has_train_shop_strong_signal` 立即误判为列车商店强信号，导致 `_eval_shop_decision` 直接返回 `0.0`，`_eval_special_multi_select` 返回 `0.985` 强行劫持常规商店。
  3. 进入 `SpecialMultiSelectStateNode` 后，`TrainShopHandler.match()`（`train_shop.py:303-305`）同样仅凭 `has_special_shop and bond_active` 就直接放行，接着在常规角色卡里找不到任何列车商品（或开拓力不足），调用 `click_safe_exit()` 点左下角退出——玩家永远无法在 2 开拓银轨阵容下正常使用常规金币商店买卡/D牌！
- **修复建议**：
  - 在 `_has_train_shop_strong_signal()` 与 `TrainShopHandler.match()` 中增加「常规金币商店反排除」：当 `btn_refresh >= 1` 且 `btn_buy_exp >= 1` 时，必须验证**至少满足以下之一**才判定为列车商店弹窗（而非带常驻 HUD 的常规金币商店）：
    1. 弹窗标题/全屏 OCR 明确命中列车强词（`列车商店` / `星穹列车` / `帕姆`）；或
    2. 至少 1 张 `slot_shop` 的 OCR 命中列车专属商品词条（如 `前台强度`/`后台强度`/`速度增幅`/`幸运一击率`/`姬子 启行` 等），且并非全员高相似度常规商店角色卡（如 `mean(similarity) < 0.75` 或存在低相似度商品卡）。

---

### [BUG-02]（P1 - 弹窗死循环）梦境交织所有卡片均被「当前情况下不可调整」遮挡时，跌落 `UnknownModalHandler` 死循环盲点最左卡
- **触发用例**：`test_06_dreamweave_unavailable_toast_anti_loop_graceful_exit`（Case A）
- **缺陷位置**：`working/core/state_machine/nodes/modals/dreamweave.py:152-169`
- **根因分析**：
  1. `DreamweaveHandler.match()` 对每张卡检测 `is_unavail = (not is_sel) and any(uk in clean_txt for uk in unavailable_kws)`，若为 `True` 则跳过 `dw_matched.append(...)`。
  2. 当全部卡片都不可调时，`dw_matched` 为空列表 `[]`，第 168 行 `if ... or not dw_matched: return None` 直接让 `DreamweaveHandler` 放弃接管！
  3. 随后 `SpecialModalRegistry.dispatch()` 落入 `UnknownModalHandler`（priority=999），调用 `pick_leftmost_special_card()` 反复死循环点击最左侧不可选卡片与确认键，根本无法触发 `DreamweaveHandler.execute()` 第 233-235 行原本写好的 `click_safe_exit` 安全退出！
- **修复建议**：
  - 在 `DreamweaveHandler.match()` 中记录 `unavail_hits`；当 `header_hit` 命中梦境交织（或全部卡片均为已知梦境角色）且 `unavail_hits > 0`、`dw_matched` 为空时，**不要返回 `None`**，而是返回 `{"matched": [], "force_exit_unavailable": True, ...}`，由 `DreamweaveHandler.execute()` 直接执行 `click_safe_exit()` 并返回 `action_type="special_exit_empty"`（或 `"special_dreamweave_exit"`）。

---

### [BUG-03]（P1 - 弹窗死循环）梦境交织全屏/顶部 Toast「当前情况下不可调整 / 前置流程未完成」未被检测
- **触发用例**：`test_06_dreamweave_unavailable_toast_anti_loop_graceful_exit`（Case B）
- **缺陷位置**：`working/core/state_machine/nodes/modals/dreamweave.py:132-153`
- **根因分析**：
  - 实机中「当前情况下不可调整 / 前置流程未完成，请稍后再试」通常以屏幕中上方横幅 Toast 形式出现（位于 `ctx.all_ocr_text` 或 `_special_header_ocr`，即 `modal_ctx.full_ocr_text` 中），并不一定落在每张 `slot_shop` 卡片框内部。
  - 当前 `DreamweaveHandler.match()` 仅在卡片内部 `clean_txt` 中检查 `unavailable_kws`，未检查 `full_txt`，导致 Toast 出现时仍不断点击角色卡和确认键。
- **修复建议**：
  - 在 `DreamweaveHandler.match()` 确认命中梦境交织弹窗后，若 `any(uk in full_txt for uk in unavailable_kws)` 为真，直接返回不可调安全退出标记，由 `execute()` 调用 `click_safe_exit()` 优雅退出并等待前置流程结束。

---

### [BUG-04]（P1 - 非法物理输入）`click_target` 与 `_is_valid_box` 未拦截负坐标与超出分辨率的越界框
- **触发用例**：`test_12_malformed_geometry_negative_oob_zero_area_boxes`
- **缺陷位置**：`working/core/state_machine/subtasks/interaction.py:30-37` & `92-117`
- **根因分析**：
  - `_is_valid_box(box)` 仅检查 `float(box[2]) > float(box[0]) and float(box[3]) > float(box[1])`。
  - 对于负坐标框 `[-50, -30, -10, -5]`（例如动画滑出屏幕外或上游异常外推框），`(-10 > -50)` 和 `(-5 > -30)` 均为 `True`；对于越界框 `[2500, 1400, 2700, 1500]`（超出 1920x1080）同样为 `True`。`click_target` 未结合 `cap_w, cap_h` 校验边界，直接把非法坐标下发给 `ActionExecutor`（在多显示器环境下甚至可能误点到副屏其他窗口！）。
- **修复建议**：
  - 在 `_is_valid_box(box, cap_w=None, cap_h=None)` 中强制要求 `x1 >= 0, y1 >= 0, x2 > x1, y2 > y1`，且当 `cap_w`/`cap_h` 有效时要求 `x1 < cap_w, y1 < cap_h`（并对中心点/框做 `[0, cap_w]`、`[0, cap_h]` 交集校验，完全落于画布外或面积为 0 时直接返回 `False`）。同理加强 `_is_valid_center` 对负坐标与越界坐标的拦截。

---

### [BUG-05]（P2 - 感知切片污染/潜在崩溃）`SlotMetricMatcher.run_metric_stage` 未裁剪负坐标导致 NumPy 负索引回绕，且未转 `int`
- **触发用例**：`test_12_malformed_geometry_negative_oob_zero_area_boxes`
- **缺陷位置**：`working/core/perception/_recognizer/slot_metric_matcher.py:233-235`
- **根因分析**：
  ```python
  x1, y1, x2, y2 = det["box"]
  crop = frame[y1:y2, x1:x2]
  if crop.size > 0:
  ```
  1. 当 `det["box"]` 为负坐标 `[-60, -60, -10, -10]` 时，Python/NumPy 负切片 `frame[-60:-10, -60:-10]` 不会返回空数组，而是静默切取图像**右下角**区域（通常是「出战」按钮或金币栏）并送入 `DeepMetricEngine` 检索，污染检测槽位结果！
  2. 若上游检测框包含浮点数坐标，直接切片将抛出 `TypeError: slice indices must be integers or None`。
- **修复建议**：
  - 切片前先取 `fh, fw = frame.shape[:2]`，将坐标转换为整数并做严格区间截断：
    ```python
    ix1 = max(0, min(fw, int(round(float(x1)))))
    iy1 = max(0, min(fh, int(round(float(y1)))))
    ix2 = max(0, min(fw, int(round(float(x2)))))
    iy2 = max(0, min(fh, int(round(float(y2)))))
    if ix2 <= ix1 or iy2 <= iy1:
        continue
    crop = frame[iy1:iy2, ix1:ix2]
    ```

---

## 四、正向验证亮点（已通过压测的核心防线）

1. **真实 DeepMetricEngine 抗极端噪声表现优异**：在 ±4px 框偏移 + 高斯模糊 + 0.58x 暗光下，4 枚极易混淆的 S2 羁绊星徽 100% 精准识别零串号；纯几何/暗光非角色未知弹窗图未产生高置信角色误识，常规商店零误买。
2. **多帧动画防抖与 3D 晃动容错稳健**：25 帧连续模拟中，首帧滑入保护、第 2 帧即时弹窗快放、3D 角色晃动导致 `slot_front`/`slot_item` ±1 抖动减免、连续粒子跳变自动放行全部精确生效。
3. **连环弹窗与幕间茶歇无状态污染**：4 连弹窗（丹恒4选1 → 奇美拉 → 巡海游侠 → 梦境交织）连续抢占与退回整备链路顺畅；幕间茶歇全流程推进与两步确认严格保护 `GLOBAL_MATCH_STATE`，绝不误触整局重置。
