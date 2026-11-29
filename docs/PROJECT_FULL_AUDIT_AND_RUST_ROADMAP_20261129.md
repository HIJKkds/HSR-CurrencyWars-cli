# StarRailAutoChess 全仓深度审计、优化方案与 Rust 重写路线图

> **审计日期**：2026-11-29  
> **审计范围**：全仓（`working/` 决策中枢与 Agent 接口层、`YOLO/` 视觉感知底座、`docs/` 规范与历史报告、`desktop/` Tauri 桌面端、`dsh_plugin/` 原生插件、`data/` 与 `assets/` SSOT 资产）  
> **审计方式**：主控架构师通读 + 5 路并行只读深度审计（源码逐行核验、ONNX 张量契约实测、内存态数据管线复现、哈希级资产去重、全仓 grep 引用面统计），**全程未修改任何仓库文件**  
> **评判基准**：[`DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](<A:/StarRailAutoChess/docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md>)（核心设计思想、视觉防误判标准、玩法铁律、安全红线）  
> **路径说明**：本文所有路径均基于审计当时的 `working/` 目录命名；现已按第 6.3 节完成目录重命名，文中 `working/` 请按新目录名 `autochess/` 等价理解。

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [检索中意外查出的 Bug 与疑似 Bug 总表](#2-检索中意外查出的-bug-与疑似-bug-总表)
3. [上游 YOLO 视觉底座审计与优化方案](#3-上游-yolo-视觉底座审计与优化方案)
4. [中层推理模型审计与演进方案](#4-中层推理模型审计与演进方案)
5. [底层规则覆写与模拟操作原子审计](#5-底层规则覆写与模拟操作原子审计)
6. [working 代码整理与目录重命名方案](#6-working-代码整理与目录重命名方案)
7. [主体代码 Rust 重写路线图](#7-主体代码-rust-重写路线图)
8. [统一优先级 Checklist](#8-统一优先级-checklist)

---

## 1. 执行摘要

| 维度 | 结论 |
| :--- | :--- |
| **对齐规范落地度** | 设计规范 §2 视觉防误判、§3 玩法铁律、§4.2 安全红线在**内置自治引擎侧已基本落地**（旧审计 15 项高危确认已修）；主要缺口集中在 **Agent Bridge 桥接层**（缺 focus 原子、缺随便骰子与不可卖保护、缺 shop_open 状态位、存在 force 后门） |
| **视觉链路** | 存在 1 个**会摧毁线上模型的单点**：仓库 `data.yaml` 为 10 类而生产模型为 15 类，按 README 重训会静默重建检测头并原地覆盖 `best.onnx`；另有 1 个**运行时覆写仓库权重**的破坏性异常分支 |
| **中层推理模型** | `val_ndcg3=0.9537` **不能作为通关能力证据**：标签与特征同构，实测单特征即可达 `ndcg3=1.0000`；44,333 条训练样本 **0 条来自真实对局**，已采集的实盘数据零消费 |
| **工程卫生** | 可安全回收约 **11.3 GB** 磁盘（含 6 组哈希完全重复的历史权重）；存在 **1 套已死但仍在文档中宣称可用的 Flask 旧栈**、**218 行零调用热键僵尸代码**、**7 处窗口探测与 7 处原子落盘重复实现** |
| **可迁移性** | 运行时 6 个模型**已 100% ONNX 化**、屏幕捕获底层本就是 Rust crate、桌面壳已是 Tauri v2 —— 具备**「训练留 Python、运行时全 Rust」**的先天条件，可彻底消除 5.78 GB 虚拟环境与 60 秒冷启动 |

---

## 2. 检索中意外查出的 Bug 与疑似 Bug 总表

> **交叉核验说明**：历史审计 [`PROJECT_AUDIT_AND_CODE_REVIEW_20261128.md`](<A:/StarRailAutoChess/docs/PROJECT_AUDIT_AND_CODE_REVIEW_20261128.md>) 中的 15 项高危问题已在最新代码中确认修复（含 `reconcile_visual_slots` 误清规则锁、梦境交织抢跑巡海游侠、禁用角色优先级倒挂、本机绝对路径兜底、`target_level_override` 末位胜、陷阱攻略仅 0.15 权重等）。
> 另外，该历史审计中「`metric_engine.py` 与 `ocr_engine.py` 跨目录双份实现」的**判断本身有误**：`working/` 侧仅 14 行与 34 行门面，真正实现在 `YOLO/` 侧，属于正确的依赖倒置，**不可删除 `YOLO/` 实现体**。
> 同时确认历史审计「仅 `feature_extractor.py:3` 注释仍写 27 维」的说法亦已过期——当前维度为 **40 维**。

### 2.1 P0 / Critical（阻断闭环、损毁资产或使核心指标失真）

| 编号 | 模块与精确位置 | 触发条件与严重后果 | 根因分析 | 修复方案 |
| :--- | :--- | :--- | :--- | :--- |
| **BUG-ARCH-01** | 双轨后端端口冲突：`desktop/src-tauri/src/lib.rs:181-184`、`backend.rs:201-215`、`api_server.py:83`、`core/agent_bridge/protocol.py:12` | 同时或先后开启 Tauri 桌面端与 Agent 守护进程：若守护先占 `18765`，Tauri 探活 `/api/v1/system/health` 返回 404，看门狗**每 4 秒无限拉起 `api_server.py` 并因端口占用崩溃**（重启风暴）；若桌面端先占，Agent 守护无法绑定或 `/observe` 404。 | 双轨的 FastAPI 桌面后端与 `BridgeDaemonServer` 硬编码共用同一默认回环端口 `18765`，路由协议互不兼容。 | 短期将 Agent Bridge 默认端口拆为 `18766`（同步 `dsh_plugin/index.js:23`）；中长期合并为单一守护服务同时挂载 `/api/v1/*` 与 `/bridge/*`。 |
| **BUG-YOLO-01** | 训练/部署类别契约断裂：`YOLO/my_dataset/data.yaml:1-11`、`training/train_weighted.py:292-362`、`YOLO/README.md:266` | 按文档在本地微调重训，Ultralytics 因 `nc=10 != 15` 静默重建检测头，随后自动导出**原地覆盖生产 15 类 `best.onnx`**，导致 `num_hp`、`num_stage`、`slot_partner`、`btn_auto_battle`、`slot_special_shop` 五类彻底失明（消费端仍按 15 类映射，故不报错只永远检不到）。 | 15 类数据集仅存于 `cloud_package_yolo11s_15cls_v3/my_dataset.zip`，未回流主目录；训练脚本无 `nc/names` 一致性断言；导出直写生产路径。 | 解压 v3 为唯一 15 类真值集并更新 `data.yaml`；训练入口强制断言 `names == CLASS_NAMES`；导出改为临时文件校验后原子替换并保留上一版 `.bak.onnx`。 |
| **BUG-YOLO-02** | 异常分支覆写仓库权重：`YOLO/deep_metric/metric_engine.py:973-989` | 当 `metric_mobilenetv3.pt` 加载抛异常（版本/结构变更、文件截断）时，回退构建随机初始化网络，随后 `torch.save` **把未训练随机权重写回仓库模型文件**，后续降级识别全盘劣化且无告警。 | `need_save = True` 初值语义错误：把「没有可用权重」与「有权重但加载失败」混为一谈，且保存逻辑写在异常路径内。 | `except` 分支严禁落盘覆写生产权重；`need_save` 仅在确属全新初始化且显式允许时写临时路径。 |
| **BUG-ML-01** | 训练标签与锁特征同构泄漏：`core/ml/dataset_builder.py:328`、`:352`、`:383-402`、`core/ml/feature_extractor.py:490-491` | `val_ndcg3=0.9537` 严重失真：实测**仅凭单特征 `in_locked_guide_stage` 直接打分即得 `ndcg3=1.0000`**（正样本 80.18% 大于 0、负样本 0.00% 大于 0）；消融 30~34 号五列锁特征后骤降至 `0.8400`；单 `guide_max_jaccard` 亦有 `0.8864`。44,333 条样本 **0 条来自真实对局**。 | 正样本取自本套攻略阶段名单，负样本显式排除该名单，同时又把本套攻略名单作为 Oracle `lock_context` 塞入输入特征；回归目标 `rel` 更直接由特征向量自身函数推导（教师规则自证）。 | 剥离 `in_locked_guide_*` 等自证特征；接入实盘日志与结算数据构造外部真实收益标签；加入单特征 `ndcg3 < 0.55` 防泄漏硬门禁。 |
| **BUG-DESK-01** | 目录重命名致桌面端静默白屏：`desktop/src-tauri/src/backend.rs:319-346`（关键行 `:332`、`:339`）、`start_desktop.bat:20-24` | `working/` 一旦改名且未重编 Tauri，根目录 `currency-war-desktop.exe`（构建于 11-26，已落后 11-28 源码）无法定位 `api_server.py`：`resolve_working_root()` 全部候选落空返回 `None`，`spawn_python_backend()` 直接返回空，前端所有请求失败且**无弹窗报错**，日志还写入已不存在的 `working/logs/`。 | 后端发现逻辑用目录名字面量而非特征文件锚点做兜底；`api_server.py` 锚点虽存在，却被硬编码的 `working` 分支掩盖了通用性。 | 改为扫描一级子目录寻找锚点文件 `api_server.py`（兼顾 `CW_APP_DIR` 与 `CW_WORKING_DIR` 环境变量）；返回 `None` 时落明确错误日志；与目录重命名**同批**重编发布包。 |

### 2.2 P1 / High（违反对齐红线、关键动作失效或识别退化）

| 编号 | 模块与精确位置 | 触发条件与严重后果 | 根因分析 | 修复方案 |
| :--- | :--- | :--- | :--- | :--- |
| **BUG-YOLO-03** | `--half` 导出致推理逐帧崩溃：`core/perception/_recognizer/direct_onnx_yolo.py:96-116`、`YOLO/README.md:266` | 用 `--half` 导出 FP16 ONNX 后，`DirectOnnxYoloRunner` 恒喂 `float32` 且推理外层无异常捕获，每帧抛 `Unexpected input data type` 并冒泡到 `recognize()`。 | 推理器初始化未检查 `session.get_inputs()[0].type` 做动态 `float16/float32` 转型；导出侧能力未在加载侧协商。 | 读取输入张量类型自适应 cast；CPU 默认禁用 `--half` 导出；README 移除该参数。 |
| **BUG-METRIC-01** | 武装箱缺失闭集类致误判为英雄：`YOLO/deep_metric/arcface_taxonomy.py:49`、`core/perception/_recognizer/slot_metric_matcher.py:678-683` | 违反对齐规范 §2「非英雄物体隔离」：`jjwzx`、`jywzx` 被列入 `EXCLUDED_CODES` 未进 179 类 ArcFace；当箱子切片对某角色 `cos_top1 >= 0.50` 时不回退 DeepMetric，直接当英雄写入台账、参与羁绊计数与主角光环判据。 | 闭集分类器缺少 `specials`（可点击非英雄道具）独立类目，仅靠 OOD 余弦门限概率性兜底。 | 将武装箱、星徽盲袋、聘用书移出排除表并建立 `specials` 闭集切片；命中后直接打标 `is_clickable_box=True` 并禁止进入角色结构重排。 |
| **BUG-METRIC-02** | 标定尺度击穿时域锁与判空门限：`YOLO/deep_metric/arcface_onnx.py:136-140`、`core/perception/_recognizer/slot_temporal_tracker.py:26-28`、`slot_metric_matcher.py:864` | ① ArcFace 域内输出恒被硬映射到 `[0.88, 0.995]`，使追踪器 `switch_sim=0.88` 恒成立、绕过 2 帧确认，特效帧单帧跳变；② 回退 DeepMetric 时 `0.35~0.42` 的有效匹配被 `min_valid_sim=0.42` 误判为空槽（槽位明明有人却读出空）。 | 两条异构特征后端（标定概率 vs 原始余弦）混用同一套阈值常量。 | 按 `backend` 拆分门限；追踪器改用原始 `cos_gap >= 0.10` 且 `prob >= 0.90` 判据；ArcFace 只传 `cos_top1` 让上层统一按余弦门限。 |
| **BUG-ATOM-01** | `--force` 后门击穿行动中禁出战红线：`core/agent_bridge/cli.py:161`、`:279`、`core/agent_bridge/runtime.py:945` | 外部 Agent 调用 `cw act battle --force` 可直接绕过对齐规范 §4.2.1 的 `hud.in_action == True` 严禁点击出战；且 `runtime.py:944` 仅读上一帧缓存快照而非实时状态，`hud` 为空时守卫失效。 | CLI 与桥接层预留了调试强行覆盖开关且未限制仅 `dry_run` 可用；守卫依赖过期快照。 | 移除实机模式 `force` 绕过分支；出战前基于 `_last_ctx` 实时重算 `in_action` 并加可出战状态白名单。 |
| **BUG-ATOM-02** | Agent 桥接层无视随便骰子零装备铁律与不可卖保护：`core/agent_bridge/runtime.py:1029-1060`、`:1046-1060` | 外部 Agent 执行 `cw_act(equip)` 可把「随便骰子」拖给已有装备的角色（直接违反 §3.4.2）；执行 `cw_act(sell)` 可卖掉受保护特殊单位（`星神★阿哈` 类）。 | 桥接层 `equip` 与 `sell` 直接执行拖拽，未接入 `EquipmentManager.can_equip_item_on_role` 与 `TraitRegistry.is_protected_from_sell`。 | 在桥接层入口复用同一套规则守卫，违规拒绝执行并返回明确 `reason`（如 `slot_not_empty`、`protected_unit`）。 |
| **BUG-ATOM-03** | Agent 桥接层闭环四连缺口：`runtime.py:469-478`、`:648-655`、`:893-899` | ① 缺 `focus` 聚焦原子，窗口失焦后动作全被前台守护吞没（需外部手写 PowerShell 聚焦）；② `hud` 缺 `shop_open`，关店时 `buy` 回 `handle_not_found` 而非 `shop_closed`；③ 唯一按钮为「点击空白处继续」时 fallback 又把它赋给 `btn:battle`，导致 `btn:battle` 与 `btn:confirm` 指向同一元素；④ `batch` 顶层无 `results/completed/total`，失败无法定位。 | 实机试玩反馈的 P0 缺口只修了底层 `reason` 字符串，桥接协议层未闭合。 | 新增 `focus` 原子并回读；`hud` 补 `shop_open`（依据 `slot_shop`/`btn_buy_exp` 检出）；`battle_primary` 排除 `confirm_det`；`ActionResponse` 顶层补齐批量明细。 |
| **BUG-ML-02** | 线上多入口特征参数缺失（Train-Serve Skew）：`core/decision/rules/supply_rules.py:354-365`、`core/agent_bridge/runtime.py:743-754` | 补给节点漏传 `gold/current_pop/max_pop`，全走假默认值 20/4/6，`gold_norm` 与 `pop_fill_ratio` 恒为假值；Agent `observe(with_hints=True)` 漏传 `environment/strategies/items`，使 `guide_opening_compat` 恒为 0——即 DSH 看到的「参考评分」与真实推理不同源。 | 各调用方手工拼装 `score_candidates` 参数字典，缺乏统一上下文构造函数。另存在三套期别推断口径（`lineup_model_scorer.py:121-168`、`shop_rules.py:677-692`、`combat_bid_rules.py:393`）。 | 抽离唯一 `build_live_score_kwargs(ctx, engine)` 供商店、补给、淘汰、Agent Hints 共用，并加特征级 parity 测试。 |
| **BUG-ENV-01** | 强依赖缺失与双 ORT 冲突：`working/requirements.txt:1-33`、`YOLO/rapid_ocr/ocr_engine.py:184-211` | ① `core/agent_bridge/overlay.py` 强依赖 `PyQt6`，但依赖清单未声明，新环境 `cw_overlay.cmd` 必崩（而对齐规范 §1.3 将悬浮窗列为必交付项）；② `.venv` 同时安装 `onnxruntime==1.29.0` 与缺 CUDA 13 DLL 的 `onnxruntime-gpu==1.30.0`，实机静默退回 CPU，而 `cw_status` 仍报 `vision_device: cuda:0`，误导排障。 | 依赖清单未覆盖独立进程组件；GPU 版 ORT 与 PyTorch `cu124` 主版本不匹配。 | 补齐 `PyQt6`（带平台标记）；清理冲突 ORT 包并对齐 CUDA/DirectML 组合；`cw_status` 暴露真实生效的 `ort_providers` 列表。 |

### 2.3 P2 / Medium-Low（典型逻辑瑕疵与静默失效）

- **小目标加权全量失效**：`YOLO/training/train_weighted.py:143-153` 的 `box_area < img_area * 0.03`（1280×1280 下阈值 49,152 px²），而全数据集最大类 `slot_shop` 换算后中位面积仅 30,248 px²，**100% 目标框恒判为小目标**，退化为全局 box+dfl 放大 1.3 倍，与 docstring「仅对小目标加权」矛盾。
- **双后端同时异常引发 `StopIteration`**：`core/perception/_recognizer/slot_metric_matcher.py:853-859` 的 `next(q_res_iter)` 无默认值，当 ArcFace 抛异常且 DeepMetric 未就绪时整帧感知崩溃（非降级）。
- **OCR 64 位均值 pHash 碰撞风险**：`YOLO/rapid_ocr/ocr_engine.py:82-96` 将任意宽高比 ROI 压到 8×8 二值化且键不含坐标尺寸上下文（README 宣称的 Blake2b 在该文件实际不存在），多行宽扁提示框与相近小数字区易碰撞回读旧文本。
- **规则死字段与看门狗键名错位**：`equipment_engine.py:191` 的 `_rule_undroppable_items` 只写不读（仅拆装重铸器有自己的副本）；`synergy_and_role_rules.py:746-753` 用 `inspect` 探测 `emblem_counts` 但 `lineup_model_scorer.py:654-665` 既无该参数也无 `**kwargs`（空转）；`combat_bid_rules.py:1528-1542` 注册 `unit_row_adjust` 而实际返回 `unit_row_swap`，导致看门狗抑制失效。
- **跨局重置不完整**：`core/state_machine/_runner/lifecycle.py:38-92` 在「中途重进」路径漏调 `equipment_mgr.reset_for_new_match()`，上一局穿戴记忆与规则锁残留。
- **热键配置静默失效**：`api/schemas.py:189-196` 的 `UserPreferences.hotkeys` 写盘后全仓零读取，而真正生效的是 `core/infra/action.py:304` 的轮询熔断与 Tauri 全局快捷键；`core/infra/hotkey_manager.py` 218 行零业务调用。
- **拖拽无落点回读与空句柄裸点**：`state_machine/subtasks/interaction.py:241-261` 与 `agent_bridge/runtime.py:986-1060` 只要手势发完即记台账（`drag_no_drop` 未落地，台账会写脏）；`core/infra/action.py:437-448` 在 `h == None` 且给了 capture 坐标时短路，用原始捕获像素当屏幕坐标点击。
- **坐标归一化两套换算**：`modals/base.py:246-257` 与 `runtime.py:1091-1122` 直接乘 `cap_w/cap_h`，而 `shop_rules.py:20-32` 走 `UILayoutAnchors`（含 16:9 黑边补偿），实测 2562×1479 下同一 anchor 相差 14px。
- **买经验硬编码扣 4 金**：`shop_node.py:293`、`runtime.py:933` 无 SSOT 常量，金币台账会累积漂移。
- **`bond_biases` 语义分裂**：`synergy_and_role_rules.py:695-703` 只接受正值（负偏置静默丢弃），而角色分明细 `:1228-1237` 用 `max` 含负值，同一环境配置两处结论相反。
- **训练与部署超参漂移**：`training/train_weighted.py` 为 `focal_gamma=1.5 / 3.0,1.5,2.0 / imgsz 960 / yolo11n`，而生产模型来自云包 v3 的 `focal_gamma=0.5 / 2.0,1.2,1.5 / imgsz 1280 / yolo11s`；`focal_gamma` 在 4 份脚本中 1.5 与 0.5 分裂。
- **陈旧维度注释**：`core/ml/feature_extractor.py:3` 与 `:484` 写「36 维」，`core/ml/train_lineup_model.py:7` 写「30 维 / 11K 参数」，实际为 40 维 / 80641 参数。

---

## 3. 上游 YOLO 视觉底座审计与优化方案

### 3.1 训练参数诊断与更高精度优化方案

#### 3.1.1 数据集契约统一与长尾补齐（首要前提）

| 项 | 现状 | 建议 |
| :--- | :--- | :--- |
| 类别契约 | 仓库 `data.yaml` 10 类，生产 ONNX 15 类 | 以云包 v3（942 图 / 17,187 框 / 15 类）为唯一真值集解压为 `my_dataset_v15/`，`data.yaml` 补 `nc: 15` 且 names 与 `yolo_runtime.CLASS_NAMES` 逐字一致，训练入口加硬断言 |
| 缺标签帧 | 1,110 图中 20 张无 label，Ultralytics 按背景负样本发 WARNING | 补齐 20 个空 `.txt`，消除记录数与有效标注数不一致 |
| 划分方式 | 按文件名随机 943/167 | 按「采集场次 / 对局 ID」分组划分 + MD5 去重双保险；val >= 200 图且每类 >= 20 框 |
| 长尾类 | `drop_mineral` 57 框、`btn_auto_battle` 59、`num_pop` 197、`num_hp` 209、`btn_special_shop` 305 | 离线前景贴图合成（Copy-Paste 到真实棋盘背景）扩至每类 >= 400 框；补入商店收起、全屏技能光效遮挡、半透明模态遮罩三类纯负样本帧 |
| 背景负样本占比 | 约 31% | 保持 >= 25%，并新增上述三类困难负样本 |

#### 3.1.2 网络结构与分辨率策略

| 项 | 现状 | 建议与量化依据 |
| :--- | :--- | :--- |
| 底模 | `yolo11s.pt`（生产），本地脚本仍 `yolo11n` | 保持 `yolo11s`；显存允许时 A/B `yolo11m`（`n` 容量不足以支撑 15 类小目标） |
| 小目标检测头 | 仅 P3/P4/P5 | **增设 P2（stride=4）检测头**：实测 `slot_item` 中位等效边长 92.9px、`drop_mineral` 76.6px（原始 2562×1479），缩到 1280 后仅 38~46px，CPU 限幅 800 下更萎缩至 24~29px，P2 头是结构性解法 |
| 训练几何 | 1280×1280 方形 letterbox（`args.yaml` 中 `rect: false`），16:9 画面浪费约 43% 灰边算力 | 改 `rect=True` 按批内最大长宽比矩形 letterbox；静态导出固定 `1280×736` 或 `1024×576` |
| 推理几何 | `direct_onnx_yolo.py:78-84` 动态分支把 padding 全给右下（内容上移约 14px），与静态分支及 Ultralytics 居中 padding 不一致 | 统一为 `top = pad_h // 2`，两分支行为对齐 |
| CPU 推理分辨率 | `direct_onnx_yolo.py:49` 硬封顶 800 | 提至 960 或 1024（960 相对 800 的 CPU 成本约 +30%，仍 < 70ms）；或两阶段 ROI 精检（先粗定位棋盘/HUD，再对 ROI 以 640 二次推理，等效放大 2 倍） |
| 导出形态 | `dynamic=True` FP32 | 生产改静态单 shape + `IOBinding`（ORT 可做 memory pattern 与卷积特化，通常再快 15~25%）；FP16 仅在 GPU 且 runner 完成 dtype 协商后启用 |

#### 3.1.3 损失函数与数据增强超参重整

| 参数 | 现状 | 建议值 | 理由 |
| :--- | :--- | :--- | :--- |
| `small_target_boost` | 1.3 / 面积 < 画布 3%（实际 100% 命中） | 1.12 / 绝对面积 < 48×48 @1280 | 让「小目标增强」恢复语义，避免等价于全局 box 梯度放大 |
| 类别权重 | 业务倍率 3.0 / 1.5 / 2.0（云包为 2.0 / 1.2 / 1.5） | `w_c = normalize(freq_c^-0.5 × biz_c)`，其中 `btn_battle` biz=1.6、`slot_item` biz=1.25 | 业务关键度与长尾补偿叠加，同时消除文档与代码的倍率漂移 |
| `focal_gamma` | 1.5（本地）/ 0.5（云包，即生产） | 统一 **0.5** | 两份脚本训出的不是同一配方；`pred_prob.detach()` 的稳定化变体需在注释中显式声明 |
| `box / cls / dfl` | 8.5 / 0.8 / 1.8 | 7.5 / 0.6 / 1.5 | 现有组合叠加 1.3 倍 boost 后 box 梯度偏大约 1.6 倍，易压 cls |
| `fliplr` / `flipud` / `degrees` | 0.0 / 0.0 / 0.0 | **必须保持 0.0** | 左右翻转会镜像 `front:i`/`back:i` 槽位语义与站位角标、费用色带方向，直接违反 §3.2 站位铁律 |
| `mosaic` / `close_mosaic` | 0.4 / 20 | 0.2 / 25 | mosaic 破坏「槽位必须落在棋盘格内」的空间先验 |
| `scale` | 0.5 | 0.25 | ±50% 缩放会让 `slot_item` 缩到 23px，训出模糊先验 |
| `hsv_h` / `hsv_s` / `hsv_v` | 0.015 / 0.4 / 0.2 | 0.008 / 0.25 / 0.25 | 费用与稀有度依赖色相（`card_structural_priors.py:54` 的 `_COST_HUE_SIGMA=6.0`） |
| `mixup` / `copy_paste` | 0.0 / 0.0 | 0.10 / 0.10~0.15（仅长尾类） | 小数据抑制过拟合；Copy-Paste 定向补长尾 |
| `auto_augment` | `randaugment` | `none` | Ultralytics 该参数仅用于分类任务，检测下纯噪音配置 |
| 优化器与学习率 | AdamW `lr0=1e-3`、`wd=5e-4`、`patience` 四处不一致（30/15/12/10） | AdamW `lr0=8e-4`（微调）或 `1.5e-3`（从头）、`wd=1e-3`、`patience=30` | 小数据下更稳，收敛口径统一 |
| 推理门限 | 全类 `conf=0.25`、`iou=0.45` | `btn_battle` conf=0.45（防误触出战）、`slot_item` conf=0.20 / iou=0.55、`num_*` conf=0.30、`slot_front/bench/shop` iou=0.60 | 按类风险与密度分档，替代一刀切 |

#### 3.1.4 验收方式（当前最大缺口）

- 落 `reports/yolo_per_class.json` 输出**逐类 P/R/mAP50** 供 CI 比对（现有 `print_val_metrics` 会跳过 `ap_class_index` 缺失类）。
- 用 50 帧实机回放（含特效遮挡、商店展开/关闭、6 人口满场）做「逐类框数一致性」回归：`slot_front + slot_bench` 数量必须等于真实槽位占用数，`slot_item` 不得少检。

### 3.2 特征匹配方法审计与优化方案

#### 3.2.1 现状基线（实测）

| 组件 | 事实 |
| :--- | :--- |
| L2 主链路 | **ArcFace ONNX 闭集分类优先**，DeepMetric 仅在低 cos 或判 empty 时二次复核（`slot_metric_matcher.py:650-720`） |
| ArcFace 规格 | MobileNetV3-Large / 192×192 / 256d / **179 类**；`s=32.0, m=0.35`；训练 9000 step，同类 mixup 0.12 |
| DeepMetric | DINOv2-S 224×224 / 384d（含 `masks` 辅助输入）；MobileNetV3 学生 128×128 / 576d；CPU/DML/OpenVINO 自动切学生 |
| 图库规模 | characters 78 / characters_low 82 / items 154 / partners 11 = **325 模板** |
| 门限 | `min_valid_sim` 商店 0.40、其余 0.42；ITEM 判空 0.28；DeepMetric 0.35；时域 switch 0.88 / margin 0.16 / 确认 2 帧 |
| 多模态门禁 | HSV 2D(18×8) + 2×2 空间直方图 + 24×24 CIELAB ZNCC(1728d)，权重 0.45 / 0.55 |

#### 3.2.2 模型结构升级：Sub-center ArcFace + AdaFace + 独立空槽/道具类目

1. **Sub-center ArcFace（K=3）**：当前每个角色仅单中心，而同一角色在商店大卡、备战低清小卡（`characters_low`）、立绘头像间构图差异巨大。改为每类 3 个子中心，前向取 `max_k cos(theta_c,k)`，天然拟合多视角模态，推理开销仅增加几微秒矩阵点积。
2. **AdaFace 质量自适应 margin**：替代固定 `m=0.35`，按特征范数自适应调节角度间隔——对特效遮挡/低分辨率备战小卡更宽容，对高清商店卡更严格（固定 margin 在低质量集上一致性劣于 AdaFace）。
3. **非英雄可点击物与空槽解耦**：把 `jjwzx`、`jywzx`、星徽盲袋、1~5 费聘用书正式编入 `category_slices["specials"]`；同时将 `empty` 从 179 类闭集中拆出为独立 **64×64 轻量二分类空槽头（< 0.3ms）**，避免半透明特效帧与空槽互相抢类。
4. **多原型图库**：训练后对每类做 k-center 原型提取（K=4），检索用 `max_k cos`，并输出 `proto_gap = cos_1 - cos_2` 作为内建拒识分。

#### 3.2.3 Open-Set 统计校准与多模态门禁重构

1. 废除 `arcface_onnx.py:136-140` 的分段硬标定，改为逻辑回归校准 `p_in = sigmoid(a*cos_1 + b*(cos_1-cos_2) + c*log p_1 + d)`，用实机留出帧 + OOD 弹窗帧拟合。
2. 三级决策替代二值：`accept`（直接采信）/ `uncertain`（**仅此区间**触发商店名牌 OCR 复核，解决当前 `sim < 0.96` 导致 OCR 过度调用）/ `reject`（标 `unknown` 且不写台账，`empty` 只能由空槽头判定）。
3. 颜色门禁从「高分加性抬升」改为纯乘性重排（`metric_engine.py:2004-2005` 当前会整体抬高伪造置信度）；补充 **CIELAB `a/b` 色度直方图 + 8×8 Sobel-HOG** 梯度描述子，解决反物质军团等「同色系不同轮廓」装备图标混淆。
4. 图库 `gallery_meta.json` 写入 `model_sha256 + input_size` 指纹，防止换模后静默复用旧特征（当前只校验 schema 与文件数）。

#### 3.2.4 吞吐与延迟优化

| 项 | 现状 | 建议 | 收益 |
| :--- | :--- | :--- | :--- |
| 批次调用 | 按 slot class 分桶最多 3 次 `session.run` | 全槽位打包为 **1 次 batch forward**（后处理本就是掩码 Softmax，天然支持异构槽位） | 省 2 次 ORT 调度往返；CUDA 下调用开销占比 > 20% |
| ORT | `ORT_ENABLE_ALL`，无 `IOBinding`，DML 反而关掉 memory pattern | `IOBinding` + 预分配池；GPU 开 CUDA Graph；CPU 按 `os.cpu_count()` 自适应 intra-op 线程 | 目标 CUDA 批 10 <= 3ms、CPU 批 10 <= 10ms |
| 帧间缓存 | 内容摘要 `blake2b(crop[::4,::4])` + 12×12 缩略图 MAD < 5.5 | 零拷贝 `xxhash64`；MAD 阈值收紧至 2.5 | 单帧 20 槽省约 0.8ms，同时降低「换卡后仍命中旧结果」风险 |
| 预热 | `recognizer.py:79` 的 `warmup` 形参全仓从未被使用 | 加载后对 192×192 / 224×224 全零张量各跑 2 次，并等待首帧稳定 | 消除实机首帧 2077ms 抖动与「bench 全 name 为空、sim 0.13/0.17」现象 |

### 3.3 YOLO 目录工具与代码整理清单（僵尸代码与重复造轮子）

#### 3.3.1 重要纠偏（防误删）

`working/core/perception/metric_engine.py`（14 行）与 `ocr_engine.py`（34 行）是**依赖倒置薄门面**，真正实现在 `YOLO/deep_metric/metric_engine.py`（2395 行）与 `YOLO/rapid_ocr/ocr_engine.py`（828 行）。两者被 8 处以上 import，**删除 `YOLO/` 侧会瞬间打穿全部感知链路**。历史审计「跨目录双份实现」的表述应纠正为「唯一实现 + 薄门面，架构本身正确」。

#### 3.3.2 确认的冗余僵尸代码与负优化模块

| 对象 | 证据 | 建议 |
| :--- | :--- | :--- |
| `FaissHNSWIndexer` 全链路（`metric_engine.py:120-215`、`:802`、`:1697-1755`） | 图库仅 325 向量且 `hnsw_min_candidates=512`，生产 `gemm_accel=True` 使检索分支**执行次数为 0**；但每次刷新仍白建 5 个 HNSW 图；325×384 矩阵乘本是微秒级，HNSW 在此规模是纯负优化；且分支被启用时未命中项被填 `-1.0` 污染相似度语义 | 整链路删除（约 120 行），只保留 GEMM；如确需 ANN，阈值提到 `n_cand>=5000` 并用 `IndexFlatIP` |
| `AdaptiveClusterColdStart`（`metric_engine.py:218-295`、`:1968-1969`） | 产出的 `last_provisional_labels` 全仓零读取；内部 `samples` 无界追加、`clusters` 永不淘汰，长局内存单调增长 | 删除该类与调用点；或真正接入（返回 `provisional` 字段）并把 `samples` 改为保留质心 + 上限 LRU |
| `settings.py:414` `hnsw_ef_construction`、`:424` `multiscale_ambiguous_only` | 全仓仅定义处，零消费 | 随 HNSW 删除，文档同步 |
| `deep_metric/models/mobilenet_v3_small.pth` | SHA256 与 torchvision 官方缓存完全一致 | 删除，声明依赖 torch hub 缓存 |
| `deep_metric/runs/smoketest/`（29.5 MB）、`deep_metric/reports/`（2.7 MB）、`gallery/STARS/`（空目录）、`runs/detect/` | 全仓零引用 | 删除 |
| `weights/yolo26n.pt` | 仓内无任何 26 系代码与文档，来源不明 | 删除或补文档 |
| `.gitignore:54` 的 `_archive_unlabeled_items/`、`:50` 的 `*.bak.onnx` | 对应目录/文件已不存在 | 精简为单条防风化规则 |

#### 3.3.3 重复造底层轮子与训练脚本分叉

| 对象 | 问题 | 建议 |
| :--- | :--- | :--- |
| `training/train.py`（132 行）与 `train_incremental.py`（136 行） | 结构完全一致，仅 `lr0` 与 `patience` 两处参数不同 | 合并为 `train.py --mode {full,inc,weighted}` |
| `cloud_package*/train_weighted.py`（4 份） | 各自内联复制缓存清理、跨机路径自愈、权重备份（`trainer_common.py` 已提供） | 以云包 v3 为 SSOT 快照回流 `training/`，改为 import `trainer_common`；legacy 版移入 `training/legacy/` |
| `deep_metric/slot_randomizer.py:63-84` | 第 4 份手写 Unicode 安全读图 | 改 import `YOLO/utils/image_io.py` |
| ORT provider 选择 | `metric_engine.py:831-864`、`ocr_engine.py:184-243`、`arcface` 由外部传入，三套并行判断 | 统一到 `working/core/infra/ort_providers.py` 的单一 `select_ort_providers()` |
| `YOLO/tools/season_harvester.py`（406 行）与 `working/tools/season_harvester.py`（311 行） | 同名分叉达 399 行；`YOLO/` 版是功能超集但 `working/` 版是文档唯一登记入口；`YOLO/` 版还向生产从不读取的 `characters_high/` 写入 | 合并为唯一实现（保留超集），另一侧降为 3 行转发或删除，并修正目录写入 |
| 离线训练脚本混居运行时包 | `arcface_model.py`、`arcface_taxonomy.py`、`train_arcface_classifier.py`、`slot_randomizer.py`、`benchmark_arcface_vs_dinov2.py`、`assets/board_bg/`（4.5MB）、`class_index.json` 均在 `deep_metric/` 顶层 | 迁入 `deep_metric/offline/`，运行时目录只留模型与图库 |

#### 3.3.4 资产瘦身（可安全释放约 11.3 GB）

| 动作 | 对象 | 体积 |
| :--- | :--- | :--- |
| 直接删除（纯重复/失效） | `cloud_package/`（旧 10 类，且 `yolo11n.pt` 与 `weights/` 哈希相同）、`runs/archive/` 与 `weights/backups/` 中 6 组 SHA256 完全相同的权重、`colab_20261107.zip`、`deep_metric/runs/smoketest/`、`reports/`、`runs/detect/`、`mobilenet_v3_small.pth` | 约 4.1 GB |
| 归档出仓 | `cloud_package_yolo11s_15cls` v1（886 MB）+ v2（2.48 GB）、旧 10 类 `my_dataset/`（3.77 GB，待 v3 解压就位后） | 约 7.1 GB |
| 保留（生产必需） | `cloud_package_yolo11s_15cls_v3`（3.5 GB，唯一 15 类真值集）、`runs/my_model/weights/best.{onnx,pt}`、ArcFace/MobileNetV3/DINOv2 ONNX、PP-OCRv4 三模型、`gallery/` 325 模板与双特征库 | — |

---

## 4. 中层推理模型审计与演进方案

### 4.1 现状真相核验

| 项 | 事实 |
| :--- | :--- |
| 维度 | 生产 ONNX 输入签名实为 `('features', ['batch', 40], tensor(float))`，即 **40 维**（`feature_dim: 40`）；「30 维 / 36 维 / 11K 参数」均为未同步的陈旧注释 |
| 架构 | `Linear(40→128)+LN+SiLU` → **2×PreLNResBlock**(LN→Linear→SiLU→Dropout(.18)→Linear→Dropout(.09)) → `LN` → `Linear(128→64)+SiLU+Dropout(.09)+Linear(64→1)`，共 **80,641 参数**；不是 GBDT/Attention |
| 标准化 | 训练集 mean/std 烘焙为 buffer，ONNX 图内做 `(x-μ)/σ` |
| 损失 | **0.68 × Pairwise RankNet**（成对权重 `clip(rel_gap*0.55, 0.5, 3.0)`）+ **0.32 × 加权 Pointwise BCE**；未使用 ListNet / LambdaLoss / 温度校准 |
| 后处理 | `tanh(logit/2)` 后乘 `(+35 / -20)`；而类签名默认 45/25、docstring 写 `[-25,+45]`，**三处不一致** |
| 训练 | AdamW `lr=2e-3, wd=2e-3`，warmup 8 + cosine，epochs 45（库默认）/ 60（CLI），`samples_per_stage=10`、`negatives_per_group=6` |
| 模型选择 | 每 epoch 用 **val ndcg3** 取 best（best-of-60），**无独立 test 集** |

### 4.2 训练数据与指标的四大致命短板

**（A）44,333 条样本 0 条来自真实对局。** 训练入口只读 `data/ml/official_curated_lineups.jsonl`，样本完全由 232 套攻略合成。而仓库已有的真实数据**零消费者**：`data/ml/live_match_logs/`（4 场 1,421 事件，已人工标注 2 场 2-4/2-5 淘汰负样本 + 2 场 A8 通关）、`data/ml/user_settlement_matches.jsonl`（10 条结算，含敌方词缀）。攻略解析出的经济节奏字段 `roll_level` / `target_level`（缺失率 64% / 63%）在决策层同样零消费。

**（B）标签是特征自身的确定性函数。** `dataset_builder.py:383-402` 从已抽取的特征向量读取 `is_functional_support_or_sustain` / `triggers_new_breakpoint` / `is_redundant_bond_filler` 再推导 `rel`；标签定义为「候选是否属于本套攻略该位面名单」，而 `lock_context` 的 `stage_roles` 正是同一份名单；负样本池显式排除该名单。

**（C）泄漏定量（实测）：**

| 检验 | 结果 |
| :--- | :--- |
| 单特征 `in_locked_guide_stage` 直接当分数 | **ndcg3 = 1.0000 / top1 = 1.0000**（正样本 80.18% > 0，负样本 0.00% > 0） |
| 单特征 `in_locked_guide_final` | ndcg3 = 1.0000（正 62.45% / 负 0.00%） |
| 单特征 `is_locked_primary_carry` | ndcg3 = 1.0000（正 7.74% / 负 0.00%） |
| 单特征 `guide_max_jaccard` | ndcg3 0.8864 / top1 0.8956 |
| **消融**：30~34 号五列锁特征置 0 后重训 | ndcg3 **0.9539 → 0.8400** |
| 置换重要性首位 | `in_locked_guide_stage`（ndcg3 降至 0.8753） |

**（D）其他口径偏差：** 攻略级近重复未被阻断（260 条仅 242 个不同角色集，val 46 套中 10 套与训练 Jaccard >= 0.8，均值 0.6653），`_split_guides` 只按 `post_id` 随机 shuffle；NDCG 用二值 `y` 而非 graded `rel`；`top1_hit` 含义是「命中任一正样本」（组内正样本 1~3 个）；`trap_avoid_rate` 只在含陷阱负样本组统计，而全库陷阱羁绊仅 2 个，随机基线约 87.5%；`quality_weight` 由点赞收藏派生（均值 6.27），在线上被 `min(0.10, (qw-1)*0.08)` 截断为**恒等于 +0.10 的常数**。

### 4.3 更稳定、通关率更高的模型升级方案

#### 4.3.1 特征重构（严守公版模型 100% 账号无关红线，40 → 56 维）

**必须做的三件事：**
1. **删除泄漏与冗余维**：去掉 `in_locked_guide_stage` / `in_locked_guide_final` / `is_locked_primary_carry`（锁改为上下文条件进入 gate，不作输入答案）；删除组内常量 `missing_role_type_ratio` / `stage_plane_norm` / `gold_norm` / `pop_fill_ratio` / `board_carry_saturation`（改为 context token）；删除与 5/7 完全冗余的 `is_functional_support_or_sustain`。
2. **标签与特征解耦**：`rel` 不得再由 `f_vec` 计算，改为外部定义（实盘单回合 ΔHP、终局血量/名次、是否通关）。
3. **新增 6 类账号无关特征**（全部可从现有 SSOT 取，无个人练度）：

| 类别 | 建议特征 | 数据来源 |
| :--- | :--- | :--- |
| 生理状态 | `hp_norm`、`hp_tier_onehot[4]`、`is_low_hp_comeback`（hp<=30 且位面>=2） | `GLOBAL_MATCH_STATE.hp`、`season_rules.yaml` 血量分档 |
| 利息节奏 | `gold_mod10_gap`（距下一整十）、`gold_over_cap`、`interest_lost_if_spend`（买此卡损失几金利息）、`exp_cost_gap`（距拉人口差额） | `economy_willingness.py` 利息与升级曲线 |
| 节点节奏 | `node_in_plane_norm`、`dist_to_next_checkpoint`（距 1-7/2-5/3-5/1-9/2-7/3-7 最近距离）、`is_final` / `is_boss` / `is_encounter` | `economy_willingness.py:80-115` 节点表 |
| 阵容结构 | `front_tank_deficit`、`front_occupancy_deficit`、`bench_pressure`、`pop_deficit` | `BoardLedger` 槽位占用 |
| 装备契合 | `carry_equip_fill`（主 C 成装数/3）、`equip_synth_ready`（背包散件能否立即合成主 C Top1 神装）、`equip_owner_mismatch` | `equipment_engine.py` 配装期优先级 |
| 词缀威胁 | `affix_threat`（0~1 威胁分）、`affix_push_mechanic`（受击推条等）、`boss_counter_match`、`need_healer` | `boss_counter.py`、结算数据敌方词缀词表 |

**明确禁止进入特征**：`account_profile`、星魂/光锥/遗器、抽卡与练度。现有「账号无关」断言应扩展为白名单元数据检查。

#### 4.3.2 实盘数据闭环与防泄漏训练管线

1. **采集增强（零新采集器）**：复用 `tools/record_live_match.py`，补采 3 个字段——`action_taken`（实际买/卖/D/升本）、`action_ts`、`post_action_signature`（动作是否生效）。
2. **三层外部真实标签**：结果层（`outcome` + `final_hp` + `rank`）、回合层（单回合 ΔHP、连胜连败、是否被淘汰）、决策层（同局面下实际动作 vs 候选动作的反事实对）。
3. **采样与加权**：按 `match_id` 做 GroupKFold(5)；高难/逆风加权 `w = base × (1 + 1.0·is_A8 + 0.8·has_dangerous_affix + 0.6·is_low_hp_turn + 1.2·is_defeat_trace)`；困难负样本取自实盘「被卖掉 / 买了没上阵 / 淘汰局面」；陷阱牌样本保留。
4. **防泄漏铁律**：同一 `post_id` 与同一「角色集指纹簇」必须同折；禁止任何由标签集派生的特征；**任意单特征在 val 上 ndcg3 > 0.55 即报警并阻断导出**（本次实验证明该守卫能立刻抓到 1.0 的泄漏）。
5. **数据量目标**：先 20 场试点（约 1.5~2 万决策帧）验证管线，再 200 场（约 15 万帧）上线。

#### 4.3.3 模型架构升级：Context-Aware Set-Transformer + 多任务价值头

```text
候选 token: [cost, base, 3×pos, 3×role, 12×bond-membership, 6×guide-prior(去锁),
             3×copy/star, 4×equip-fit, 4×affix-threat]  -> Linear -> 64 -> +type-embedding
上下文 token: [hp_tier(4), gold_econ(4), node(9), plane(3), pop_deficit,
               bench_pressure, affix_severity(4), locked_bond_id, tempo_mode(5)] -> Linear -> 64
                                  |
          DeepSets / Set-Transformer (2 层, 4 head, d=96, 阵容为集合, 位置无关)
                                  |
   score_i = <MLP(cand_i), MLP(ctx)>      (上下文感知点积打分, 天然 Listwise)
   heads:  rank_logit | win_prob(BCE) | value(E[dHP]/终局名次) | trap(BCE)
```

- **损失**：`L = λ1·ListNet/LambdaLoss(组内归一化) + λ2·BCE(win) + λ3·Huber(value) + λ4·BCE(trap)`，初始 `λ = (1.0, 0.4, 0.3, 0.2)`；去掉 Pointwise BCE 与 `rel` 自证目标。
- **概率校准**：删除 `tanh(logit/2)`，在独立校准集上拟合 Temperature + Platt，输出「该卡优于平均候选」的概率；线上 bonus 由概率线性映射，且与静态加分区**互斥**（不再是相加）。
- **规模**：15~30 万参数、ONNX opset 17、CPU 单次推理 < 2ms（现有 40 维模型 0.2ms 级，余量充足）；保留「加载失败即降级规则引擎」但必须加 TTL 重试与显式告警（当前 `_available=False` 永久生效且只有 `logger.warning`）。
- **训练策略**：GroupKFold 5 折，早停用内层 test，报告均值 ± 标准差，禁止用 val 选模型。

#### 4.3.4 评测与回归门禁（替换 val_ndcg3）

| 指标 | 定义 | 门槛 |
| :--- | :--- | :--- |
| `real_top1_uplift` | 实盘帧上模型 Top1 动作与实际动作一致率及结果相关性 | >= 60% 且正相关 |
| `win_rate_delta` | 固定种子/固定局面回放：模型策略 vs 现有规则策略通关率差 | >= +5pp（A7/A8 各 >= 100 局） |
| `hp_curve_auc` | 全流程 HP 曲线下面积（稳血能力） | 不劣于基线 -2% |
| `ECE` | 概率校准误差 | <= 0.05 |
| `leak_guard` | 单特征基线 ndcg3 上限 | **< 0.55（硬门禁）** |
| `parity_test` | 同一 fixture 下 dataset 特征与 runtime 特征逐元素相等 | 100% 相等 |

### 4.4 推理模型进一步接管路线与不可逾越边界

| 分层 | 现状硬编码 / 脆弱点 | 演进方案 |
| :--- | :--- | :--- |
| **第一批：立即接管**（消除规则与 ML 双重计分） | ① 商店买卡静态 `+35/+25/+65/+25` 与 `ml_bonus` 全额重复叠加；② 备战席淘汰把「主羁绊」与「任意辅助羁绊」混为同一排序键，凑数卡挤占保护位；③ 场上替换与前后排偏好为三级硬序；④ 主角光环 `22.0/0.85/-30` 满意阈与 `max(2, plane)` 强假设；⑤ 投资环境/策略仍是纯文本匹配打分（未走神经网络）；⑥ 装备 7 级万位魔数阶梯（`100000/90000/70000/45000/20000/10000` + `rank×10000` + `60000`） | 将校准后的模型排序分升格为**唯一主价值评估器**，原静态体系加分全部降维为模型输入特征（不再外层二次相加）；统一买牌、卖牌、换位、光环、补给四处消费端评分口径；为环境/策略/装备训练独立 value head |
| **第二批：价值头扩展接管**（替代脆弱启发式与随机数） | ① `economy_willingness.py:385-386` 依赖 `w * uniform(1,2) >= 1` 随机门决定搜牌或拉人口（同一局面结果不可复现）；② `bid_scheduler.py` 15 级固定静态 Tier 且遇首个命中即返回；③ 奇美拉花园/茶歇/开拓商店固定词条权重；④ 三选一固定刷新阈值 95/85 | 由 `value_head` 比较「当前搜牌期望提质 ΔV」vs「攒钱吃息/拉人口期望 ΔV」并叠加 `P(HP<20)` 风险约束，实现确定性可复现的 D/升决策；用延迟价值模型替代静态 tier（保留 tier 作兜底序）；动态评估三选一刷新期望收益 |
| **永久红线：严禁交给模型**（确定性规则 / 类型层硬护栏） | 对齐规范 §2 / §3 / §4 全部安全铁律 | **100% 保留并下沉为不可绕过的前置校验器**：① `hud.in_action` 禁点出战；② 随便骰子零装备槽硬校验；③ 陷阱羁绊一票否决；④ 主 C/辅助/生存唯一职责防拆保底；⑤ 非英雄道具隔离；⑥ 备战席满先腾空防死锁与出战前前排空位保底；⑦ `ProgressWatchdog` 分级脱困；⑧ `Shift+Esc` 与 `(<=2,<=2)` 物理熔断；⑨ 濒死（HP<=20）与 3-7 决战强制花光兜底；⑩ 受保护配置资产只读 |

---

## 5. 底层规则覆写与模拟操作原子审计

### 5.1 特殊规则覆写有效性核查结论

全生命周期链路（YAML/Hook 解析 → `MatchRuleBus` 6 槽编译 → `arbiter.py:430-474` 脏签名同步 → 各子引擎消费 → 跨局重置）**主干真实有效**；6 槽位共 24 个覆写字段中 22 个有真实消费端。对齐规范 3.1~3.5（单一主 C、翡翠/帕姆王辅助定位、前排让位、主角光环守卫、主 C 优先留装、随便骰子零装备、低血止血、主动开列车商店）在**内置引擎侧均已落地**。需定点修复 5 处断层：

| # | 问题 | 位置 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | **`_rule_undroppable_items` 是死字段**（写入后全仓无读取，仅拆装重铸器有自己的副本）→ 光环/伙伴声明不可脱装备时，装备引擎仍可拖走覆盖 | `equipment_engine.py:98`、`:165`、`:184-192` | 在 `can_equip_item_on_role` / `plan_equipment_actions` 的换装分支与冲突消解处加 `if item in self._rule_undroppable_items: continue` |
| 2 | **`bond_biases` 正负偏置语义分裂**：主羁绊推导只接受 `bv > 0`（负偏置静默丢弃），角色分明细用 `max` 含负值 → 环境声明「避免某羁绊」在主羁绊推导中完全无感 | `synergy_and_role_rules.py:695-703` vs `:1228-1237` | 去掉 `if bv > 0.0` 并同权重计入负偏置；或明确只支持正向并在加载期告警 |
| 3 | **YAML 规则 `impact_level` 静默降级**：`getattr(reg_resolved, impact_level, high)` 恒缺省为 rank 2，用户规则永远无法覆盖 `critical` 投资规则 | `match_rule_bus.py:1211` | 让 `SpecialOverrideRule` 携带 `impact_level` 并随 `matched_rule_ids` 回传，或按 rule_id 回查 rank |
| 4 | **主角光环与主 C 池回退边界**：场上无核心角色时回退全场候选可能把光环给凑数挂件（违反 §3.3）；攻略 carry 列表无「主c」定位时回退全池可能把翡翠/帕姆王类辅助选为唯一主 C | `protagonist_node.py:748-751`、`lineup_commitment.py:283` | 前者无核心候选人时应转为刷新/放弃；后者回退时排除纯辅助/生存定位角色，或回退为「不设主 C」 |
| 5 | **双表示与非运行时说明缺位**：`max_level_cap` 同时写 `combat_bidding_overrides` 与 `behavior_flags`（两个消费端各读一处，易不一致）；`user_special_rule_notes.json` 仅 Web 读写，决策引擎零引用（用户以为写了规则就生效）；`special_overrides.yaml` 实为 `rules: []` 空表 | `match_rule_bus.py:1377`、`shop_rules.py:114`、`three_card_selector.py:273` | 合并为单字段；UI 显式标注笔记「非运行时」或提供 notes→YAML 生成器；规则编译失败从 `logger.debug` 升为 warning + 计数并写入快照 |

### 5.2 模拟操作原子应用正确性核查

22 个原子（click / drag / key / buy / refresh / buy_exp / toggle_shop / deploy / swap / sell / equip / click_item / pickup_mineral / open_train_shop / pick_card / confirm / battle / safe_exit / batch / reset_match / overlay / query）在内置状态机侧守卫较完整（`in_action`、前台、几何校验、熔断、`DirtyMask` 均已落地，`Shift+Esc` 与左上角熔断由同一 executor 保证）。桥接层存在系统性缺口：

| 守卫项 | 内置状态机 | Agent Bridge | 证据 |
| :--- | :--- | :--- | :--- |
| `in_action` 禁出战 | 双保险 | **部分**（仅上次快照，且有 `--force` 后门） | `combat_node.py:433-439`；`runtime.py:944-946`；`cli.py:161` |
| 前排失焦 | 报错但丢失原因 | 语义原子无 reason | `action.py:437-445` vs `interaction.py:126-127` |
| 商店关闭时 buy | 无 shop 卡则不产出动作 | 回 `handle_not_found` 而非 `shop_closed` | `runtime.py:901-917` |
| 随便骰子零装备 | 完整校验 | **完全无校验** | `equipment_engine.py:442-474` vs `runtime.py:1046-1060` |
| 不可卖/受保护实体 | 完整校验 | **无校验** | `combat_bid_rules.py:237-238` vs `runtime.py:1029-1044` |
| 站位约束兜底 | 有 | 无 warnings | `combat_bid_rules.py:1028-1043` vs `runtime.py` deploy |
| 拖拽落点回读 | 无（乐观记账） | 无 | `interaction.py:241-261` |

**加固清单：**
1. 新增 `focus` 原子（`ShowWindow` + `SetForegroundWindow` + 回读），并在 execute 入口失败时自动尝试一次 focus 后重试。
2. `equip` / `sell` / `battle` 入口复用与内置引擎**完全同源**的规则守卫，违规返回 `slot_not_empty` / `protected_unit` / `in_action` 等明确枚举。
3. 拖拽类动作（`deploy` / `swap` / `sell` / `equip`）改为「动作后局部重检确认槽位状态迁移成功再提交台账」，失败返回 `drag_no_drop` 并撤销记账。
4. 统一归一化坐标换算：`modals/base.py` 与 `runtime.py` 的 `× cap_w/cap_h` 改为走 `UILayoutAnchors`（消除 2562×1479 下 14px 偏差）。
5. 修复 `action.py:437-448` 空句柄短路（`h is None` 时应一律 `skipped/reason=window_not_found`，不做坐标换算也不点击）。
6. 买经验扣费改为读取 SSOT 常量或按钮 OCR，消除金币台账漂移。
7. `batch` 顶层补 `results/completed/total`，并加嵌套深度上限 1。

---

## 6. working 代码整理与目录重命名方案

### 6.1 僵尸代码与冗余生成物

| 对象 | 证据 | 建议 |
| :--- | :--- | :--- |
| `core/infra/hotkey_manager.py`（218 行）及其双入口 | 唯一实例化点在测试中；`bind_hotkey_manager` 无任何业务调用点；可达性 BFS 证明不可达；热键实际由 Tauri 全局快捷键与 `action.py:304` 轮询熔断承担 | 删除并清理 `UserPreferences.hotkeys` 死配置与 4 处误导性文档 |
| `web/`（Flask 旧栈，`server.py` 1634 行 / 41 路由 + `perception.py` + 10 个 HTML 约 460 KB） | 职责 100% 被 `api/`（FastAPI 36 路由 + WS）与 `desktop/` 覆盖；仅 `main.py --web` 与测试在用；且自持一套硬编码槽位坐标 | 先把 `studio_io.py` 的原子读写与目录探测上提至 `core/infra/`，再整体归档；同步删除 `core/season/recommender.py`（470 行，仅 `web/` 调用）与 `Flask` 依赖。可减约 3,000 行 |
| `mechanics/_repo.py` 的 `_FallbackDataRepository`（131 行） | 历史并行引导垫片，引导已完成 | 删除，统一走 `season/repository.py` |
| `shop_rules.py:1088-1218` 的 `*_canonical` 三个函数 | 无生产调用方，与生产 `three_card_selector.py` 逻辑不同 | 删除或标注 deprecated |
| 空目录 `assets/portraits/`、`data/*.bak`（6 个）、`data/ml/opening_conditions_*draft*`、`docs/` 下 3 个重复生成物 HTML（约 1 MB） | 空壳 / 本地备份 / 中间草稿 / 生成物入库 | 删除或归档；生成物改由 `make gen-tuners` 产出 |
| `docs/CORE_MODULARIZATION_AND_MAINTENANCE_PLAN.md`（104 KB） | 含 10 个已删除 `gui/` 死链，引用已下线的 `season_4_7.py`、`currency_war_data.json`、`CurrencyWarConsole.exe` | 移入 `docs/archive/` 并加历史声明；有效条目迁入 `architecture_overview.md` |
| `docs/AUDIT_REPORT_AND_ROADMAP.md` | 残留 `gui_app.py`、`scripts/`、`CurrencyWarConsole.exe` 三处已消失实体 | 归档并重写为现状版 |

### 6.2 working 内部重复造轮子（6 类，共 26 处实现）

| 能力 | 重复点 | 收敛方案 |
| :--- | :--- | :--- |
| **窗口探测** | `capture.py:285`、`api/game_detector.py:224`、`action.py:231`、`hotkey_manager.py:85`、`geometry.py:90`、`overlay.py:61`、`high_performance_capture.py:184`（7 处 4 套逻辑） | 抽 `core/infra/game_window.py`：常量 + `find_game_window()` + `client_rect()`，其余改为调用 |
| **原子文件落盘** | `web/server.py:914`、`web/studio_io.py:141`、`api/preferences_service.py:47`、`agent_bridge/overlay_feed.py:63`、`_session/store.py:222`、`tools/tuners/run_alias_tuner.py:96`、`tools/harvest_protagonist_halo_codex.py:400`（7 处） | 抽 `core/infra/atomic_io.py`（tmp + fsync + `os.replace`），全仓统一 |
| **中文滑窗模糊匹配** | `season/fuzzy_matcher.py:194`、`state_machine/match_state.py:1037`、`modals/base.py:55`、`boss_preview_node.py:145`、`tests/support/reference.py:90`（5 处同构） | 收敛到 `fuzzy_matcher.best_window_ratio()`；如需更高性能可引 `rapidfuzz` |
| **JSON 安全读 + 目录探测** | `web/server.py` 的 3 个函数与 `web/studio_io.py` 完全重复；另有 `api/season_service.py:40`、`mechanics/_repo.py` | 同进程重复函数直接改为 import；其余统一走 `season/repository.py` |
| **角色名/别名归一** | `lineup_codec.py:36`、`match_state.py:196`、`card_structural_priors.py:614`、`synergy_and_role_rules.py:248`、`equipment_catalog.py:406`、`_session/alias_expander.py`（6 处各自读表） | 由 `season/manager.py` 暴露唯一 `resolve_alias(name)` |
| **配置树与日志封装** | `settings.py`（571 行手写 frozen dataclass）+ `settings_adapter.py`（335 行桥接）；日志有 4 套独立封装 | 用已安装的 `pydantic` 统一为 `BaseModel(frozen=True)`（可省约 300 行胶水）；抽 `core/infra/logging_setup.py` |

### 6.3 目录重命名选型与全量迁移清单

#### 6.3.1 命名选型：**否决 `main/`，首选 `autochess/`，备选 `app/` 或 `engine/`**

不建议命名为 `main/` 的四条硬工程理由：
1. **Python 模块遮蔽**：目录内入口已是 `main.py`，改名后产生 `main/main.py`；契约测试 `tests/contract/test_public_api.py:208` 真实执行 `import main`，当仓库根在 `sys.path` 时会把外层命名空间包解析为 `main`，Pyright/Pylance 报 `main.show_status` 不存在。
2. **Git 分支重名**：仓库主分支正是 `main`，`git checkout main`、`git diff main` 与路径 `main/` 在终端补全中并列，歧义成本永久存在。
3. **语义反转**：`python -m main`（包入口）与 `python main.py`（脚本入口）将同时在文档出现，违反单一入口直觉。
4. **可读性**：`main/main.py`、`main/main.exe` 属公认坏味道。

**推荐 `autochess/`**：全仓零同名符号冲突；与顶层仓名 `StarRailAutoChess` 及同级专名目录 `YOLO/` 形成「决策应用 ↔ 视觉底座」对仗；工具链零歧义。下文以 `autochess/` 为例。

#### 6.3.2 第一优先级：硬性运行链路必改项（漏改即断链）

| 文件 | 行 | 现值 | 改为 |
| :--- | :--- | :--- | :--- |
| `working/cw.cmd` | 4 | `set CW_WORKING=A:/StarRailAutoChess/working` | 改为 `%~dp0` 自相对路径（彻底免疫日后改名换盘） |
| `working/cw_admin.cmd` | 6 | 同上 | 同上 |
| `working/cw_overlay.cmd` | 5 | 同上 | 同上 |
| `working/dsh_plugin/index.js` | 20 | `DEFAULT_WORKING_DIR` 硬编码 | 改为 `process.env.CW_APP_DIR || process.env.CW_WORKING_DIR || <新目录>` |
| `desktop/src-tauri/src/backend.rs` | 332、339 | `anc.join("working")`、`cwd.join("working")` | 改候选名数组循环，或扫描一级子目录寻找 `api_server.py` 锚点 |
| `YOLO/tools/season_harvester.py` | 32 | `_WORKING_DIR = _YOLO_ROOT.parent / working` | 改新名（建议抽 `YOLO/deep_metric/paths.py` 单点常量） |
| `YOLO/deep_metric/arcface_taxonomy.py` | 38 | `WORKING_DIR = PROJECT_ROOT / working` | 同上 |
| `YOLO/deep_metric/slot_randomizer.py` | 39 | `STAR_DIR = PROJECT_ROOT / working / assets / templates / stars` | 同上 |
| `YOLO/deep_metric/benchmark_arcface_vs_dinov2.py` | 59、202 | `working/captures`、`working/data/characters.json` | 同上 |

**执行时序铁律**：`改 index.js 与 backend.rs → 重建 Tauri exe → git mv working autochess → 改 3 个 .cmd 与 4 个 YOLO 脚本 → 改活文档 → node autochess/dsh_plugin/install_dsh_plugin.mjs → 跑 contract/unit 回归`。顺序错会导致桌面端与插件双失效。

#### 6.3.3 第二优先级：外部插件与构建同步

- 更新 `working/dsh_plugin/SKILL.md:67` 的 `$CW` 路径（这是 `~/.agents/skills/currency-wars-cli/SKILL.md` 的母本）。
- 执行 `npm run tauri build` 重建并覆盖根目录 `currency-war-desktop.exe`（当前已落后源码 2 天）。
- 执行 `node autochess/dsh_plugin/install_dsh_plugin.mjs`，自动同步至 `~/.dsh/profiles/{desktop,headless,web}/node_modules/dsh-currency-wars/` 与全局 skill。

#### 6.3.4 第三优先级：活文档与注释

- **最高规范 SSOT**：`docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md` 第 3、18、19、30、39~43、97~103、111 行（共 16 行），必须与代码同批改。
- 核心文档：根 `README.md`（10 处）、`docs/GIT_AND_WORKSPACE_GUIDE.md`（14 处，其中第 60 行属旧盘清理历史叙述，应加注而非机械替换）、`working/README.md`（9 处）、`YOLO/README.md`（第 6、21、149 行）、`YOLO/docs/external_interfaces.md`、`YOLO/deep_metric/BENCHMARK_REPORT.md`、`working/docs/architecture_overview.md`、`settings_guide.md`、`USER_FILL_TEMPLATES.md`、`working/tools/README.md`、`working/tests/README.md`、根 `.gitignore:3`。
- 历史带日期报告（`PROJECT_AUDIT_..._20261128.md`、`PLUGIN_PLAYTEST_GAPS_20261128.md`、两份 `STRESS_TEST_REPORT_*_20261128.md`、`DB_GAPS_MIYOUSHE_REPORT_20261128.md`）：**只在文首加注路径变更说明，不篡改正文快照**。
- 源码 docstring：`main.py:45`、`api_server.py:9`、`core/infra/config.py:6`、`core/season/schema.py:3`、`core/perception/metric_engine.py:4`、`ocr_engine.py:4`，以及 `tools/` 下 14 个脚本的帮助示例。
- **不建议手改**：`YOLO/deep_metric/models/class_index.json` 中 173 条 `working/captures/...` 路径记录，应在下次运行 taxonomy 构建脚本时再生。

#### 6.3.5 验收清单

1. `pytest tests/contract` 100% 通过（尤其 `import main` 用例）。
2. `pytest tests/unit` 0 失败。
3. `autochess\cw.cmd status` 返回 JSON；`cw_admin.cmd` 拉起后 `/api/v1/system/health` 为 200。
4. `cw_overlay.cmd` 置顶窗出现且游戏不失焦（需先补 `PyQt6` 依赖）。
5. 重建后双击根目录 exe，后端可被自动拉起（验证 BUG-DESK-01 已解）。
6. 三个 DSH profile 的插件默认路径已更新，`cw_status` 可用。
7. 全局 skill 的 `$CW` 指向新路径。
8. `python YOLO/tools/season_harvester.py --help` 可正常 import。
9. `git grep -n working` 仅剩历史声明与局部变量名，无任何真路径残留。

---

## 7. 主体代码 Rust 重写路线图

### 7.1 为什么本项目具备极佳的纯 Rust 化先天条件

当前系统背负 5.78 GB `.venv`、约 60 秒守护冷启动、双后端端口撞车、GIL 限制多线程帧率、PyQt6 额外依赖，根源在于「用 Python 充当运行时粘合剂」；但所有重算力与系统底层组件**早已脱离 Python 生态绑定**：

1. **运行时 6 个模型已 100% ONNX 化**：L1 YOLOv11（`best.onnx`）、L2 ArcFace（`arcface_slot_classifier.onnx`）、DeepMetric（`dinov2_vits14.onnx` / `metric_mobilenetv3.onnx`）、PP-OCRv4（det/cls/rec 三个 `.onnx`）、阵容排序器（`lineup_ranker.onnx`）。**运行时根本不需要 PyTorch 或 Ultralytics**，Rust `ort` crate 可直接以零拷贝张量驱动全部模型。
2. **屏幕捕获底层本就是 Rust**：`capture.py:30` 调用的 Python `windows-capture` 库，底层正是 Rust `windows-capture` crate 的 PyO3 封装。改用原生 Rust 后，D3D11 WGC 纹理可直接映射为内存切片送入预处理，省去跨 FFI 拷贝。
3. **桌面壳与窗口追踪本就是 Rust**：`desktop/src-tauri/` 已是成熟 Tauri v2 工程，已实现单实例互斥量、UAC `ShellExecuteW(runas)`、全局快捷键与 80ms 窗口追踪。

**定位原则：训练留 Python，运行时全 Rust。** 离线训练、爬虫与标注清洗归拢至独立 `training/`（仅开发者使用）；线上感知、状态机、赛季 SSOT、战术决策、键鼠执行、Agent 守护服务、置顶隐身悬浮窗与桌面端 100% 统一为单一 Rust Cargo Workspace。

### 7.2 目标 Cargo Workspace 架构

```text
StarRailAutoChess/
├── Cargo.toml                     # Workspace 根配置 (resolver = 2, LTO = thin)
├── crates/
│   ├── cw-core-types/             # 强类型领域原语：Newtype 坐标系、句柄枚举、槽位/卡牌/台账 Schema
│   ├── cw-win32/                  # WGC/BitBlt 三缓冲捕获、DPI 换算、WindMouse+SendInput、UAC、物理熔断、隐身悬浮窗
│   ├── cw-season/                 # 赛季 SSOT：强类型加载 JSON/YAML、别名归一、配方合成树、模糊匹配、阵容码编解码
│   ├── cw-vision/                 # ort 驱动 YOLO11 + ArcFace + DeepMetric + PP-OCRv4 + 透明星级模板 + 时域追踪
│   ├── cw-decision/               # BoardLedger、MatchRuleBus、单主C锁定、装备/站位/经济引擎、阵容模型推理、动作守卫
│   ├── cw-state-machine/          # StarArbiter、ModalGuard、BidScheduler、ProgressWatchdog
│   ├── cw-server/                 # 统一本地回环网关 (axum)：/api/v1/* (含 WS) 与 /bridge/*
│   └── cw-cli/                    # 单文件 cw.exe (< 5ms 启动，供 CLI 与 DSH 插件调用)
├── desktop/                       # Tauri v2 + React 前端（src-tauri 直接链接上述 crates，零 Python 子进程）
├── assets/ & models/              # 运行时唯一外部只读资产：赛季 JSON/YAML + ONNX 模型与图库向量
└── training/                      # 纯离线 Python 科研/训练区（YOLO 训练、ArcFace/蒸馏、ML 排序器与数据采集）
```

### 7.3 核心技术栈与编译期安全增益

| 子系统（现存 Python） | 目标 Crate 与依赖 | 编译期固化与架构级收益 |
| :--- | :--- | :--- |
| `core/infra/` + `overlay.py` | **`cw-win32`**：`windows`、`windows-capture`、`parking_lot`、`crossbeam-utils` | ① **坐标 Newtype 防混用**：定义 `ScreenPx` / `ClientPx` / `CapturePx` / `Anchor16x9` 四种强类型，未经 `CoordinateTransformer` 无法传给 `SendInput`，编译期根绝 P2 节的坐标错位类 Bug；② **彻底淘汰 PyQt6**：思维悬浮窗复用 Tauri 多 WebView2 窗口或约 300 行原生 Win32 Direct2D 分层窗口，通过 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` 实现玩家可见、截屏隐身、零焦点抢占 |
| `core/perception/` + `deep_metric` + `rapid_ocr` | **`cw-vision`**：`ort`（`load-dynamic` + DirectML/CUDA）、`ndarray`、`image`、`imageproc`、`geo-clipper`、`xxhash-rust`、`lru` | ① **统一硬件加速**：Windows 默认 DirectML EP（通吃 N/A/I 卡，免装数 GB CUDA DLL），高端 N 卡可选挂 CUDA EP；② **PP-OCRv4 纯 Rust 后处理**：`imageproc::contours` + `geo-clipper`（Vatti 多边形外扩）复现 DBNet 解码，CTC Greedy Decode 仅需约 40 行，旁路数字识别配合 `xxhash64` 缓存降至 < 0.3ms；③ **无 GIL 真并行**：YOLO 后处理、ArcFace 批量推理与局部 OCR 可在 `rayon` 或多 ORT Session 上真正并行 |
| `core/season/` + `data/` | **`cw-season`**：`serde`、`serde_json`、`serde_yaml`、`strsim`/`rapidfuzz` | 用 `#[serde(deny_unknown_fields)]` 在启动加载期校验全部赛季规则、装备约束与词条权重——拼写错误与死配置字段（如 `danger_min`、`main_bond_urgency_bonus`）在启动期直接报错，不再静默失效 |
| `core/decision/` | **`cw-decision`**：`ort`、`smallvec`、`bitflags`、`indexmap` | **Typestate 动作守卫令牌**：`ActionExecutor::execute(token: VerifiedAction)` 的入参设为模块私有构造；无论调用来自内置状态机还是外部 Agent HTTP `/act`，都必须先经 `ActionGuard::verify(&MatchSnapshot, &SeasonSSOT, RawAction) -> Result<VerifiedAction, GuardRejectReason>`（统一强制 `in_action`、随便骰子零装备、受保护不可卖、前台状态），从语言可见性层面封死漏检后门 |
| `api/` + `agent_bridge/` | **`cw-server` + `cw-cli`**：`axum`、`tokio`、`clap` | **终结双守护冲突**：单一进程、单一端口同时服务桌面端 REST/WS 与外部 Agent（7 个 `cw_*` 工具 JSON 协议 100% 保持兼容）；保留最小 UAC 边界——普通用户态宿主按需经 `ShellExecuteW(runas)` 提权的 `cw-daemon.exe`（约 15 MB，冷启动 < 150ms） |

### 7.4 六阶段绞杀者迁移（零业务中断）

采用**黄金样本对拍（Differential Testing）+ 自底向上逐层替换**，避免「推倒重写半年不可运行」。

| 阶段 | 周期 | 内容 | 验收 |
| :--- | :--- | :--- | :--- |
| **M0 止血与基准** | 约 1 周 | 先修第 2 节全部 P0（15 类 `data.yaml` 门禁、端口拆分、桥接守卫、移除 `--force`），并完成 `working/` → `autochess/` 重命名；导出 **100 组 Golden Fixtures**（原始 PNG 帧 + 会话状态 → YOLO 框 / 槽位识别 / OCR / 规则编译产物 / 特征向量与排序分 / 胜出动作） | Fixtures 可逐字段自动比对 |
| **M1 cw-win32** | 1~1.5 周 | 窗口枚举、单实例锁、UAC 提权下沉；`windows-capture` 无锁三缓冲环（对齐 Pinning 语义）与 BitBlt 降级；WindMouse 轨迹 + SendInput 扫描码 + ClipCursor + 独立高优熔断线程；Tauri 透明置顶窗替代 PyQt6 悬浮窗 | 捕获帧与 Python 侧逐像素一致；悬浮窗可见但截屏不可见、不抢焦点 |
| **M2 cw-vision** | 约 2 周 | ORT Session 管理（DirectML → CUDA → CPU 自动回退 + 预热）；YOLO 居中 letterbox + 分档 NMS；空槽方差预筛 + 全槽位单次 Batch ArcFace + DeepMetric 兜底；星级 Alpha-NCC 模板 + `cos_gap` 时域追踪；PP-OCRv4 旁路 + DBNet 回退 + 坐标尺寸指纹缓存 | 对拍：框 `IoU >= 0.99`、槽位身份与星级一致率 >= 99.5%、单帧 < 30ms |
| **M3 cw-season + cw-decision** | 2~2.5 周 | 强类型 SSOT 与启动期校验；BoardLedger（含拖拽落点回读）、MatchRuleBus 6 槽编译、单主 C 锁定、站位让位、主 C 留装与重铸、低血止血曲线；`ort` 跑 40 维或升级后的多任务模型；出口封装 `VerifiedAction` | 100 组复杂残局决策与黄金基线 100% 一致；特征向量最大绝对误差 < 1e-6 |
| **M4 cw-state-machine + cw-server + cw-cli** | 约 1.5 周 | StarArbiter、ModalGuard（奇美拉花园/梦境交织/巡海游侠/丹恒羁绊/茶歇/补给/武装箱/开拓商店/投资三选一/主角光环/结算）、BidScheduler、ProgressWatchdog；`axum` 同进程挂载 `/api/v1/*` + `/ws/events` + `/observe` / `/act` / `/query` / `/config` / `/overlay/*`；CLI 替换插件中的 `python -m` 调用 | 既有 React 桌面前端 TypeScript **零改动**可用；7 个 `cw_*` 工具契约不变 |
| **M5 合体打包** | 约 1 周 | 移除 `backend.rs` 的子进程监管，进程内直接运行或按需 UAC 拉起 `cw-daemon.exe`；`YOLO/` 训练代码与 `core/ml/` 离线管线整合至 `training/`，从运行时剥离全部 Python | 单文件分发，双击即用 |

### 7.5 迁移前后量化对比

| 维度 | 当前（Python） | 目标（Rust） |
| :--- | :--- | :--- |
| 运行时体积 | 5.78 GB `.venv` | 无外部解释器依赖（主程序 < 25 MB + ORT DLL + 约 160 MB 模型与图库） |
| 守护冷启动 | 约 60,000 ms | < 200 ms |
| 单帧感知+决策 | 约 120~400 ms | 约 15~35 ms |
| 后端拓扑 | 双守护双端口（冲突） | 单进程单端口双协议 |
| 安全护栏 | 运行时检查，可被调用方绕过 | 编译期 `VerifiedAction` 令牌，无法绕过 |
| 数据契约 | 运行期发现拼写错误 | `serde` 启动期硬校验 |

---

## 8. 统一优先级 Checklist

### P0（阻断上线 / 造成事故 / 使指标失真）

- [ ] 统一 `my_dataset/data.yaml` 为 15 类，训练入口加 `names == CLASS_NAMES` 断言，导出改为原子替换并保留 `.bak`（BUG-YOLO-01）。
- [ ] `metric_engine.py` 异常分支禁止落盘覆写 `metric_mobilenetv3.pt`（BUG-YOLO-02）。
- [ ] 拆分 Agent Bridge 端口或合并为单一守护服务（BUG-ARCH-01）。
- [ ] 重写 ML 标签与特征，剥离 `in_locked_guide_*` 自证特征，加 `leak_guard`（BUG-ML-01）。
- [ ] 桥接层补齐 `focus` / `shop_open` / `equip` 与 `sell` 规则守卫，移除 `--force` 后门（BUG-ATOM-01/02/03）。
- [ ] 接入实盘日志与结算数据构造真实收益标签（BUG-ML-01 配套）。
- [ ] 重建 Tauri 发布包并与目录重命名同批交付（BUG-DESK-01）。
- [ ] `requirements.txt` 补 `PyQt6`；清理冲突 ORT 包（BUG-ENV-01）。
- [ ] 修复 `--half` 的 dtype 协商并从 README 移除该参数（BUG-YOLO-03）。
- [ ] 把武装箱/盲袋/聘用书纳入 ArcFace `specials` 闭集（BUG-METRIC-01）。
- [ ] 按 backend 拆分相似度门限，时域锁改用 `cos_gap`（BUG-METRIC-02）。

### P1（明显影响精度、吞吐或决策正确性）

- [ ] CPU 推理分辨率提至 960/1024，或实现两阶段 ROI 精检，并建逐类召回回归表。
- [ ] 修正 `small_target_boost` 面积判据；统一 `focal_gamma=0.5`；类别权重改为长尾补偿 × 业务关键度；超参写入 `args.yaml` 单一来源。
- [ ] 训练数据按「采集场次/对局 ID」分组划分并补 20 个空 label。
- [ ] OCR 缓存键加 ROI 坐标尺寸与内容长度分块，低置信不缓存。
- [ ] 修复 `slot_metric_matcher.py` 的 `StopIteration` 崩溃路径。
- [ ] 建立实机分层测试集，替换「合成同分布自证」作为上线门禁。
- [ ] 商店卡补 `match_quality` 出口，OCR 复核触发条件改 `cos_gap`。
- [ ] 图库缓存绑定 `model_sha256 + input_size`。
- [ ] 抽离唯一 `build_live_score_kwargs`，消除 Train–Serve 参数级 skew（BUG-ML-02）。
- [ ] 删除 HNSW 全链路与 `AdaptiveClusterColdStart`（消除负优化与内存泄漏）。
- [ ] 拖拽动作增加落点回读，失败回 `drag_no_drop` 并撤销台账。
- [ ] 统一归一化坐标锚点换算，修复空句柄短路（P2 节坐标类 Bug）。
- [ ] 补 `equipment_mgr.reset_for_new_match()` 到「中途重进」重置路径。

### P2（工程卫生与文档债）

- [ ] 归档 `web/` 旧 Flask 栈，先上提 `studio_io.py` 原子读写，删除 `Flask` 与 `recommender.py`。
- [ ] 删除 `hotkey_manager.py` 与 `UserPreferences.hotkeys` 死配置，清理 4 处误导文档。
- [ ] 收口 6 类重复轮子（窗口探测 7 处、原子落盘 7 处、滑窗匹配 5 处、别名解析 6 处、JSON 读 3 处、配置树与日志）。
- [ ] 合并 `train.py` / `train_incremental.py` / `cloud_package*/train_weighted.py`；离线训练脚本迁入 `deep_metric/offline/`。
- [ ] 合并 `season_harvester.py` 双份分叉；`character_alias.json` 收敛为单向生成。
- [ ] 清理约 11.3 GB 冗余资产（4.1 GB 删除 + 7.1 GB 归档）。
- [ ] `working/` → `autochess/` 重命名与全量引用同步（按 6.3 节顺序执行）。
- [ ] 修正 `feature_extractor.py` / `train_lineup_model.py` 的维度注释；修正 `YOLO/README.md` 与 `external_interfaces.md` 的 10 类、Blake2b、HNSW 延迟等过期表述。
- [ ] 归档 `CORE_MODULARIZATION_AND_MAINTENANCE_PLAN.md` 与 `AUDIT_REPORT_AND_ROADMAP.md`，加历史声明。
- [ ] `main.py --status` 目录体检清单补齐 `dsh_plugin` / `assets` / `tests`。

### P3（Rust 迁移）

- [ ] M0：冻结 100 组 Golden Fixtures 对拍基准。
- [ ] M1：`cw-win32`（捕获 / 输入 / 熔断 / 悬浮窗）。
- [ ] M2：`cw-vision`（ORT + YOLO + ArcFace + DeepMetric + PP-OCRv4）。
- [ ] M3：`cw-season` + `cw-decision`（SSOT + 台账 + 规则总线 + 决策 + 模型推理 + 动作守卫）。
- [ ] M4：`cw-state-machine` + `cw-server` + `cw-cli`（状态机 + 统一网关 + CLI）。
- [ ] M5：Tauri 合体打包，剥离运行时 Python。

---

> 本文为**只读审计与方案设计交付物**，不含任何代码修改。所有结论均可回溯至对应源码文件与行号；建议按第 8 节优先级分批落地，并在每批落地后重跑 `tests/contract`、`tests/unit` 与 Golden Fixtures 对拍。
