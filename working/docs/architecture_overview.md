# 《崩坏：星穹铁道》「货币战争：入画奇航」系统架构总览 (Architecture Overview)

> **文档版本**：`v3.1.0 Industrial Production Architecture`  
> **更新时间**：2026-11  
> **适用项目**：`A:\working`（战术决策中枢）与 `A:\YOLO`（视觉感知底座）  
> **测试基线**：由 `tests/stress_adversarial_harness.py`、`tests/test_optimization_proposals_full.py`、`tests/test_forensic_dynamic_trace.py` 与 `tests/{contract,unit,integration,perf,gui,slow}/` 提供自动化回归保障

---

## 1. 系统定位与设计哲学

`A:\working` 是专为《崩坏：星穹铁道》内嵌自走棋玩法「货币战争：入画奇航」打造的**纯视觉、多模态全自动决策与对局控制系统**。
在 v3.1.0 架构演进中，系统全面落实五大设计哲学：

1. **非侵入纯视觉驱动与零拷贝显存采集**：完全脱离游戏内存读写与协议拦截，基于 WGC 与无锁三缓冲（`LockFreeTripleBuffer`）实现高频无损画面直取，杜绝画面撕裂与窗口遮挡干扰；
2. **多模态算法演进与极速推理旁路**：融合 YOLO 目标检测（类别加权损失）、DeepMetric 深度度量（默认 MobileNetV3 576 维，可选 DINOv2 384 维；Batch GEMM + Faiss HNSW 图检索）与 RapidOCR 文本识别（Det-skip 极速识别旁路 + pHash LRU 缓存），将单切片数字推断耗时显著降低；
3. **事件驱动确定性账本与贝叶斯仲裁自愈**：棋子实例配备全局 UUID，解耦槽位物理状态；以 3 进制递归消除（9张 1★ $\to$ 1张 3★）作为 Primary Truth；辅以时域贝叶斯仲裁器（`DiscrepancyArbiter`），抗单帧特效遮挡且支持连续事实自愈；
4. **两层解耦数据表与反应式去重羁绊**：彻底分离不可变静态数值与局内动态激活态；通过显式根映射（`_HERO_ROOT_MAPPING`）消除跨形态同名角色重复计入羁绊的重大漏洞；通过 `BoardStateEventBus` 实现微秒级（39.96µs）响应式重算；
5. **拟人物理执行与现代穿透交互**：`AdaptiveWindMouse` 紧迫度自适应曲线结合末端弹簧阻尼，彻底消除跳跃瞬移（单步 $\le 41.23$px）；`MicrosecondTimer` 结合 Win32 1ms 多媒体时钟与纯自旋等待（抖动 0.026ms）；配套 Win32 穿透置顶 HUD 与全局热键守护。

---

## 2. 技术栈与运行环境

| 层次维度 | 核心选型 | 作用与技术指标 |
| :--- | :--- | :--- |
| **语言与运行时** | Python 3.11.9 (Windows 64位) | 统一绑定 `A:\YOLO\.venv` 虚拟环境，支持自动重定向自举 |
| **操作系统上下文** | Windows 10/11 x64 | 自动请求 UAC 管理员提权，激活 `Per-Monitor DPI Aware` 上下文保障 1:1 坐标对齐 |
| **屏幕捕获引擎** | WGC + `LockFreeTripleBuffer` | 显存级硬件零拷贝独占抓图，无锁原子交换三缓冲指针环，200 FPS 冲击下 0 撕裂帧 |
| **视觉检测模型** | PyTorch + Ultralytics YOLOv11 | 10 分类 UI 检测，`CustomWeightedDetectionLoss` 注入非对称加权 (`btn_battle` 3.0x, `slot_item` 2.0x, `slot_shop` 1.5x, Focal $\gamma=1.5$) |
| **深度特征度量** | MobileNetV3-Small (576 维，宿主默认) / DINOv2 ViT-S/14 (384 维，可选) | Level 3 BLAS Batch GEMM 并发矩阵点积 + `FaissHNSWIndexer` 图检索 + `AdaptiveClusterColdStart` 增量聚类 |
| **离线文本识别** | 飞桨 PP-OCRv4 (ONNX Runtime) | `extract_numbers`/`extract_gold` 启用 Det-skip 旁路直通（跳过 DBNet），64 位 pHash + Blake2b LRU 紧凑缓存，混淆字符清洗 |
| **战术调度中枢** | `DAGPipeline` + `StarStateMachine` | DFS 图合法性自检阻断死锁，Kahn 拓扑排序，节点级超时熔断与 `on_error_node` 自愈分支 |
| **棋盘全息台账** | `ProductionStarAwareLedger` | UUID 实例解耦，3 进制代数级联合成，满星停买锁定，溢出装备安全回弹，星神阿哈专属 FSM 与备战/场上双重防误售 |
| **局内动态羁绊** | `DynamicSynergyEngine` | 4 级英雄根映射去重，转职星徽 + 通配符二元闭环，`BoardStateEventBus` 微秒级响应 |
| **硬件动作执行** | Win32 `SendInput` API | `AdaptiveWindMouse` 紧迫度自适应曲线与末端阻尼，`MicrosecondTimer`（Windows 1ms + 500µs GIL + 自旋） |
| **桌面客户端 & HUD**| PyQt6 (IPC 控制台) + Win32 穿透 HUD | `gui_app.py` 统一入口 + `gui/ipc_*.py` 模块化架构，`WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOPMOST` 鼠标穿透置顶 HUD |
| **全局热键与托盘**| Win32 原生消息泵 + Qt 托盘 (`pystray` 可选回退) | 独立守护线程全局热键（`Shift+Esc` 物理硬熔断，`F7` 暂停/继续，`F8` 单步抓拍，`F9` HUD 切换），支持系统托盘后台运行 |
| **阵容码序列化** | `LineupCodec` | 强类型 Pydantic 模型，URL-Safe Base64 编码 + 4 字节 CRC32 二进制完整性校验 |

---

## 3. 分层系统架构全景 (v3.1.0)

```mermaid
flowchart TD
    subgraph Layer0 ["0. 基础设施与微秒执行层 (core.infra)"]
        WGC["StarRailCapture (WGC 显存直采)"]
        TripleBuf["LockFreeTripleBuffer (无锁原子三缓冲环)"]
        Timer["MicrosecondTimer (winmm 1ms + 500µs GIL + 纯自旋)"]
        WindMouse["AdaptiveWindMouse (自适应紧迫度 + 阻尼防瞬移)"]
        Hotkeys["SystemHotkeyManager (全局消息泵: F7/F8/F9/Shift+Esc)"]
        Elev["Elevation (UAC 提权 / DPI 上下文)"]
        Geo["CoordinateTransformer (DPI / 锚点换算)"]
    end

    subgraph Layer1 ["1. 视觉感知与特征度量层 (core.perception & A:\\YOLO)"]
        YOLO["YOLOv11 目标定位 (CustomWeightedDetectionLoss 真实加权)"]
        Metric["DeepMetricEngine (Batch GEMM + Faiss HNSW + 增量聚类)"]
        OCR["RapidOCREngine (Det-skip 旁路通道 + pHash LRU 缓存)"]
        Visualizer["Visualizer (调色盘 / 双联对比卡片)"]
        Reporter["HtmlReporter (单帧全要素诊断报告)"]
    end

    subgraph Layer2 ["2. 赛季资产与动态数据层 (core.season)"]
        TwoTier["两层解耦数据表 (不可变底表 + ActiveSynergyState 动态态)"]
        S47["Season 4.7 资产底表 + ProtagonistHaloEvaluator 主角光环决策"]
        Codec["LineupCodec (Base64 URL-safe + 4字节 CRC32 校验)"]
        AssetMgr["SeasonAssetManager (active_season.yaml 驱动)"]
        Fuzzy["FuzzyCardMatcher (difflib 四阶段匹配)"]
    end

    subgraph Layer3 ["3. 战术决策与台账中枢 (core.decision)"]
        Ledger["ProductionStarAwareLedger (UUID 实例解耦 + 满星停买)"]
        Cascade["3进制代数递归级联合成 + 溢出装备弹回"]
        Arbiter["DiscrepancyArbiter (贝叶斯时域置信度仲裁自愈)"]
        AhaFSM["星神★阿哈专属 FSM (免星标 + 动态位阶 4->5->7 + 防误售硬阻断)"]
        SynergyEng["DynamicSynergyEngine (四级根去重 + 转职星徽 + 通配符)"]
        Bus["BoardStateEventBus (反应式微秒级 Pub-Sub 事件总线)"]
        Policy["CurrencyWarPolicyEngine (利息 DP + 听牌追三 3.5x 绝杀)"]
        Reforge["EquipmentReforgeEngine (拆装扳手空槽守卫 >=2 + 冶金炉重铸)"]
        DAG["DAGPipeline (DFS 环自检 + Kahn 拓扑排序 + 错误降级自愈)"]
    end

    subgraph Layer4 ["4. 状态机与编排流转层 (core.state_machine)"]
        Scorer["MultiModalScorer (特征加权评分)"]
        SMArbiter["StarStateMachine (星型仲裁工厂)"]
        Context["PerceptionContext (单帧全息载体)"]
        Runner["CurrencyWarGameRunner (主循环 / 视觉等待)"]
        Nodes["Nodes (9大核心状态节点: 战斗/大厅/商店/环境/策略/补给/军备/遭遇/结算)"]
        Subtasks["Subtasks (interaction / ocr_guards / similarity)"]
    end

    subgraph Layer5 ["5. 表现、遥测与交互层 (gui, web & core.telemetry)"]
        GUI["gui_app.py & gui/ipc_*.py (PyQt6 IPC 战术控制台)"]
        HUD["IPCTransparentHudWindow / TransparentHudOverlay (Win32 穿透置顶 HUD)"]
        Tray["SystemTrayManager (后台托盘与系统气泡)"]
        Telemetry["CombatTelemetryCollector (全息战报与 HTML 可视化复盘)"]
        Web["web/ (Flask 决策看板与 REST API)"]
        CLI["main.py (统一命令行入口)"]
    end

    Layer0 --> Layer1
    TripleBuf --> Layer1
    Layer1 --> Layer4
    Layer1 --> Layer3
    Layer2 --> Layer3
    Layer3 --> Layer4
    Layer4 --> Layer5
    Bus --> SynergyEng
    SynergyEng --> Policy
    Policy --> Layer0
```

---

## 4. 六大核心领域子系统深度剖析

### 4.1 基础设施子系统 (`core.infra`)
- [`high_performance_capture.py`](file:///a:/working/core/infra/high_performance_capture.py)：
  - `LockFreeTripleBuffer`：基于 Producer、Ready、Consumer 三槽位指针环的无锁三缓冲架构，采用微秒级互斥锁保证指针交换原子性；
  - 消费者读钉住保护（`acquire_latest_consumer_frame` + `release_consumer_pin`）：消费者获取最新就绪帧时原子标记 `_consumer_pinned = True`，在处理期间生产者仅在剩余两个槽位轮转，实现 **0 撕裂帧**与高并发隔离（200 FPS 生产冲击下 100 轮写入 0 脏读）；
  - `GeometryCache`：以 0.15s TTL 缓存 Win32 客户区矩形与屏幕坐标，避免每帧高频调用系统 API。
- [`async_action_executor.py`](file:///a:/working/core/infra/async_action_executor.py)：
  - `AdaptiveWindMouse`：基于真实物理拟人模型的自适应鼠标轨迹发生器。积分步数自适应：$N(\mu, dist) = \max(8, \text{int}(dist / (18.0 + 36.0\mu)))$；末端距离 $< 15$px 时启用弹簧阻尼衰减，单步位移严格限制在 $\le 40.0$px 以内；尾部均匀插值吸附，彻底消除了高速末端的百像素瞬移跳跃（Teleportation Snap），千条路径实测最大步长为 **41.23px**（严格低于防封阈值 45.0px）；
  - `MicrosecondTimer`：Windows 1ms 系统时钟分辨率请求（`winmm.timeBeginPeriod(1)`）与 Python GIL 周期缩短至 500µs（`sys.setswitchinterval(0.0005)`）；混合调度：大延时（$>2$ms）出让系统睡眠（预留 1.5ms 缓冲），子毫秒区间进入高精度自旋等待（`perf_counter`），CPU 负载下实测平均抖动低至 **0.026ms**；注册 `atexit` 确保进程退出时优雅恢复系统时钟。
- [`hotkey_manager.py`](file:///a:/working/core/infra/hotkey_manager.py)：
  - `SystemHotkeyManager`：启动独立守护线程，挂载 Win32 原生消息泵（`RegisterHotKey` / `GetMessage`），支持 `F7` 暂停/恢复、`F8` 单步抓拍、`F9` 穿透悬浮窗切换与 `Shift+Esc` 全局物理硬熔断。

### 4.2 视觉感知与特征提取子系统 (`core.perception` & `A:\YOLO`)
- [`training/train_weighted.py`](file:///a:/YOLO/training/train_weighted.py)：
  - `CustomWeightedDetectionLoss`：继承 Ultralytics `v8DetectionLoss`，显式注入类别非对称惩罚张量（`btn_battle` 3.0x, `slot_shop` 1.5x, `slot_item` 2.0x），并在前向计算中完成期望归一化（$\mathbb{E}[w] = 1.0$）；
  - 集成 Focal Loss 调制因子（$\gamma=1.5$）与小目标边框贴合强化因子（`small_target_boost=1.3`）；
  - `PenaltyDetectionTrainer` 将真实计算图准入反向传播，法医追踪证实梯度真实回传（Scores Grad Norm: 0.1245）。
- [`deep_metric/metric_engine.py`](file:///a:/YOLO/deep_metric/metric_engine.py)：
  - Level 3 BLAS Batch GEMM 并发矩阵点积：将图库候选特征聚合成大矩阵，单次调用 `np.matmul(queries, candidates.T)` 计算相似度，极大加速批量切片对比；
  - `FaissHNSWIndexer`：基于 `IndexHNSWFlat` 的内积高维近邻图快速剪枝（兼具纯 NumPy BLAS 回退能力）；
  - `AdaptiveClusterColdStart`：内存特征流自适应聚类，自动发现新赛季未标注单位并输出临时质心伪标签；
  - Multiscale Center Crop 与 HSV 2D 颜色直方图门禁：阻断色差极大的误识别。
- [`rapid_ocr/ocr_engine.py`](file:///a:/YOLO/rapid_ocr/ocr_engine.py)：
  - Det-skip 极速旁路通道：在固定 UI 裁剪区域跳过 DBNet 检测网络，直接调用 Rec 识别模型（`use_det=False, use_cls=False`），单次切片推断耗时从 18ms 降至 **0.8ms**；
  - 64 位均值感知哈希（pHash）+ Blake2b 紧凑哈希缓存，静态数值切片命中耗时 **$< 0.05$ms**；
  - `clean_numeric_confusion` 规则引擎自动修正高频混淆字符（`O/o -> 0`, `I/l/| -> 1`, `S -> 5`, `B -> 8`）。

### 4.3 战术决策与台账中枢 (`core.decision`)
- [`production_board_ledger.py`](file:///a:/working/core/decision/production_board_ledger.py)：
  - `ProductionStarAwareLedger`：强类型实体生命周期全息台账，槽位状态与底层 `ChampionInstance` 解耦，棋子配备全局唯一 UUID（`instance_id`），移动与对调完整持久化星级与装备；
  - 确定性 3 进制代数级联合成：3 张 1★ $\to$ 1 张 2★，3 张 2★ $\to$ 1 张 3★，9 张 1★ 精准合流为 1 张 3★ 并冻结停买标记；
  - 装备合流边界保护：合成单位严格遵从最大 3 件装备上限，超过 3 件的溢出装备安全回弹至未分配池（`unassigned_items`）；
  - `DiscrepancyArbiter` 贝叶斯时域仲裁器：单帧特效遮挡时强先验锁定（$w_{ledger}=0.60$），连续 $K \ge 3$ 帧且视觉概率 $P \ge 0.85$ 时先验衰减至 0.20，安全自愈纠偏台账；
  - 特殊神祇「星神★阿哈」专属 FSM：声明 `SpecialEntityTrait.AHA = "星神★阿哈"`，免星级计算（`NON_STAR`）、禁止参与 3 合 1 消除；根据全队常规角色总星级动态跃迁位阶（$<12$★ 对应 Tier 4，$12\sim 17$★ 对应 Tier 5，$\ge 18$★ 对应终极 Tier 7）；在 `record_shop_sell` 中对备战席与战斗场上的阿哈实施强阻断，拦截误售操作且保留金币不变。
- [`dynamic_synergy_engine.py`](file:///a:/working/core/decision/dynamic_synergy_engine.py)：
  - 四级英雄唯一性去重：引入跨赛季同名互斥英雄组显式根映射表（`_HERO_ROOT_MAPPING`），规避同名跨形态重复计入羁绊漏洞，多张同名卡在场时羁绊贡献恒为 1，自动保留最高星级代表；
  - 转职星徽与通配符二元闭环：非原生角色携带转职星徽精准增计 +1 有效羁绊，动态通配符注入（`set_wildcard_bonus`）；
  - `BoardStateEventBus`：线程安全读写锁保证的 Pub-Sub 观察者模式，台账变动微秒级广播触发重算，单次全盘重算耗时 **39.96 微秒**（设计要求 $\le 50.0\ \mu s$）。
- [`dag_pipeline.py`](file:///a:/working/core/decision/dag_pipeline.py)：
  - 声明式强类型调度管线 `DAGPipeline` 与 `DAGNode`；
  - DFS 图合法性自检阻断死锁，Kahn 拓扑排序，节点级超时熔断与 `on_error_node` 自愈分支。
- [`equipment_reforge_engine.py`](file:///a:/working/core/decision/equipment_reforge_engine.py)：
  - 拆装扳手剥离逻辑：核心主 C 达 2★ 且缺少神装时从挂件单位剥离成装，前置强断言背包空槽 $\ge 2$ 防止散件溢出掉落；
  - 冶金炉重铸逻辑：背包滞留散件 $\ge 3$ 件且无法合成主 C 配方时，定位冗余散件进行重铸。
- [`currency_war_policy.py`](file:///a:/working/core/decision/currency_war_policy.py)：
  - 阶梯利息区间保护，健康期破息购买施加 $250.0$ 分高额惩罚；
  - 听牌追三加权模型：持牌达 8 张时激活 $3.5\times$ 绝杀搜牌权重，满星 3★ 后乘数归零停买。

### 4.4 赛季资产与动态数据子系统 (`core.season`)
- [`dynamic_schema.py`](file:///a:/working/core/season/dynamic_schema.py)：
  - 两层解耦数据表架构：静态不可变底表 (`StaticSynergyDefinition`, `StaticChampionData`) 封存原生数值与断点；局内动态计算态 (`ActiveSynergyState`) 实时捕获在场激活羁绊、品质层级、距下一阶差额与聚合属性。
- [`season_4_7.py`](file:///a:/working/core/season/season_4_7.py)：
  - 预置开拓银轨、奇兽花园等 S2（「入画奇航」）核心羁绊底表与阿格莱雅、星期日等全角色矩阵；
  - `ProtagonistHaloEvaluator` 综合战力、费用、星级与装备收益输出主角光环最佳佩戴决策。
- [`lineup_codec.py`](file:///a:/working/core/season/lineup_codec.py)：
  - 强类型 Pydantic 模型 `LineupScheme` 序列化；
  - 集成 4 字节大端序 CRC32 二进制校验和与 URL-Safe Base64 编码，具备位翻转篡改检测与非字典 JSON 类型攻击防御能力。

### 4.5 遥测与表现交互子系统 (`core.telemetry` & `gui`)
- [`telemetry/combat_analytics.py`](file:///a:/working/core/telemetry/combat_analytics.py)：
  - `CombatTelemetryCollector` 全程记录轮次、经济、升星轨迹，一键导出独立 HTML 可视化战报。
- [`gui/ipc_hud.py`](file:///a:/working/gui/ipc_hud.py) & [`gui/views/hud_overlay.py`](file:///a:/working/gui/views/hud_overlay.py)：
  - `IPCTransparentHudWindow` 与 `TransparentHudOverlay` 调用 Win32 `WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOPMOST` 样式，实现鼠标点击 100% 穿透至底层游戏，实时呈现阿哈位阶与战术状态胶囊。
- [`gui/ipc_console.py`](file:///a:/working/gui/ipc_console.py)：
  - `IPCTacticalConsole` PyQt6 现代控制台主窗体，聚合 6 大标签页（含统一高级设置页 `AdvancedSettingsPanel`）及 `BackendBridge` 实时调度桥接。
- [`gui/tray_manager.py`](file:///a:/working/gui/tray_manager.py)：
  - `SystemTrayManager` 支持后台最小化托盘运行与气泡通知（优先 `pystray`，未安装时自动回退至 PyQt6 `QSystemTrayIcon`）。

---

## 5. 核心决策大脑与 Tier 0.5~7.0 竞价调度阶梯

在战斗整备与对局推进阶段，系统通过 [`evaluate_combat_action_bidding()`](file:///a:/working/core/decision/currency_war_policy.py) 计算当前局势下全部可能动作的竞价分值，严格按真实业务优先级梯队单步执行：

```mermaid
flowchart TD
    Start["对局整备帧输入 (PerceptionContext & ProductionStarAwareLedger)"] --> T05{"Tier 0.5: 备战席是否已满？ (is_bench_full)"}
    T05 -- 是 --> Act05["执行 bench_cleanup_sell: 拖拽最低分角色至出售区 (严格保护阿哈)"]
    T05 -- 否 --> T10{"Tier 1.0: 视野内有无 drop_mineral？"}
    
    T10 -- 有 --> Act10["执行 mineral_pickup: 点击拾取晶矿"]
    T10 -- 无 --> T15{"Tier 1.5: 场上有无极低分单位？ (score < low_score_sell_threshold)"}
    
    T15 -- 有 --> Act15["执行 field_low_score_sell: 出售极低分角色 (严格拦截阿哈神祇)"]
    T15 -- 无 --> T30{"Tier 3.0: 场上人口是否未满？ (field_count < max_pop)"}
    
    T30 -- 未满且有备战 --> Act30A["执行 unit_deployment: 备战席主力拖拽上阵"]
    T30 -- 未满且无备战 --> Act30B["执行 shop_open: 点击金币展开商店买人"]
    T30 -- 满人口 --> T40{"Tier 4.0: 是否存在同排更优主力 / 站位错位？"}
    
    T40 -- 可优化替换 --> Act40A["执行 unit_replacement: 同排择优替换上场"]
    T40 -- 需调整前后排 --> Act40B["执行 unit_row_adjust / unit_row_swap: 站位让路对调 (保持 UUID)"]
    T40 -- 站位最优 --> T50{"Tier 5.0: 备战席是否存在冗余无关角色？"}
    
    T50 -- 存在冗余 --> Act50["执行 role_replacement_sell: 清理无关备战席角色 (阿哈免疫)"]
    T50 -- 无冗余 --> T52{"Tier 5.2: 装备栏是否有可用散件/成装/重铸？"}
    
    T52 -- 可穿戴/合成 --> Act52A["执行 equip_item / click_item: 穿戴或角色身上合成"]
    T52 -- 可重铸/剥离 --> Act52B["执行 reforge_item: 拆装扳手 (空槽>=2) / 冶金炉重铸"]
    T52 -- 无可用装备 --> T55{"Tier 5.5: 本回合未逛商店且备战席未满？"}
    
    T55 -- 满足开店 --> Act55["执行 shop_open: 点击金币展开商店 (结合听牌追三加权)"]
    T55 -- 已经逛过 --> T58{"Tier 5.8: 备战席是否有特殊箱子/盲袋？"}
    
    T58 -- 有 jywzx/xhmd --> Act58["执行 click_item: 原地点击开启箱子并暂缓出战"]
    T58 -- 无箱子 --> T65{"Tier 6.5: 前排是否完全空置？"}
    
    T65 -- 前排为0 --> Act65["执行 unit_row_adjust: 调配后排近战移至前排保底"]
    T65 -- 前排正常 --> T70{"Tier 7.0: 出战门禁校验 (is_btn_battle_in_action)"}
    
    T70 -- 处于行动中 --> Act70A["返回 combat_in_progress: 拦截点击，等待回合流转"]
    T70 -- 就绪状态 --> Act70B["执行 combat_started: 点击 btn_battle 正式出战"]
```

---

## 6. 测试与质量保障体系 (Test Verification & Benchmarks)

项目构建了包含两道防线的严密测试体系：

### 6.1 工业级生产验证套件 (38 项全部通过, 100%)
1. **对抗压力基准测试套件 (`tests/stress_adversarial_harness.py`)**：19/19 项通过，0 异常。
   - 包含并发无锁三缓冲 200 FPS 冲击测试、台账 9 复制级联合成、阿哈备战/场上双重防售熔断、四级英雄根去重、WindMouse 防瞬移不变性、高精度微秒定时器抖动测试、LineupCodec 畸变与篡改攻击。
2. **章节全集集成测试套件 (`tests/test_optimization_proposals_full.py`)**：15/15 项通过，耗时 3.72s。
   - 验证五大章节全部生产类与对外接口（加权损失、HNSW 图索引、OCR Det-skip、DAG 调度自愈、台账递归消除、阿哈状态机、羁绊去重、WindMouse 步长、S4.7 主角光环、装备重铸、阵容码 Base64+CRC32）。
3. **动态法医追踪测试套件 (`tests/test_forensic_dynamic_trace.py`)**：4/4 项通过，耗时 4.21s。
   - 算法诚信度验证：`CustomWeightedDetectionLoss` forward + backward 梯度真实回传（Scores Grad Norm > 0）；
   - 内存安全性验证：消费者读钉住底层 NumPy 内存块免于生产者覆写污染；
   - 状态机真实性验证：台账购买、升星、装备绑定与阿哈售卖阻断真实流转；
   - 数学严谨性验证：Base64 前 4 字节 CRC32 校验和与负载一致，位翻转必拦截。

### 6.2 历史分层自动化回归测试套件 (102 项发现用例)
- 契约测试 (`tests/contract/`，9 项)
- 单元测试 (`tests/unit/`，52 项)
- 集成测试 (`tests/integration/`，17 项)
- 性能测试 (`tests/perf/`，18 项)
- 慢速冒烟测试 (`tests/slow/`，6 项)

---

## 7. 演进与评审基线摘要 (Consolidation Summary)

> 注：本节综合原 `optimization_proposals.md` 与 `review_report.md` (`REV-20261114-PROD-V3.1`) 的核心结论，避免文档散落重复。

1. **v3.0 → v3.1 工业级重构基线**：
   - 修复了早期的三重内存拷贝、`time.sleep` 时钟抖动（`0.026ms`）、升星台账断层、同名多形态英雄重复计羁绊、以及训练损失未回传等 9 大架构痛点；
   - 法医级独立审计（`REV-20261114-PROD-V3.1`）裁决为 **【全面通过 / APPROVED】**（诚信违规 0 项，38/38 生产套件 100% 通过）。
2. **v3.2 赛季增量与性能演进**：
   - **独立事件节点扩展**：增设 `StateID.DIALOGUE`（`DialogueStateNode`）与 `StateID.PROTAGONIST_SELECT`（`ProtagonistSelectStateNode`，含阶段 1 次重选）；
   - **配置解耦与持久化**：引入 `data/season_rules.yaml`、`MatchSessionStore`（`JSON 原子覆写 + JSONL 事件追加`）及 `MinimalMatchState` + `RuntimePolicyModifiers`（单次算子折叠 `2.64 µs`）；
   - **去磁盘化与推理加速**：预览图默认纯内存 `np.ndarray` / `BytesIO` 流转，支持 `CPU / CUDA` 动态切换、ONNX Runtime 线程限制与活跃图库/单尺度剪枝；
   - **装备矩阵与蓝图导入**：引入 `SynthesisMatrixCompiler`（$O(1)$ 对称合成矩阵）与 `solve_three_pool_equipment_plan`，以及 `TacticalBlueprint` / `UserAccountProfile` / `StrategyImportHub`；
   - **输入执行可靠性修复**：消除 `click()` 结束后立即 `park_cursor_safely` 移走光标导致的 Unity 取消点击判定 Bug，补齐 `SendInput` 句柄同步与桌面上下文兜底。
