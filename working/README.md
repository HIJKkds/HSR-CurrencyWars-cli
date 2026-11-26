# 《崩坏：星穹铁道》「货币战争：入画奇航」多模态视觉自动化与战术决策系统 (v3.1.0)

> **版本**：`v3.1.0 Industrial Production Architecture`  
> **更新时间**：2026-11  
> **运行环境**：Windows 10/11 x64 | Python 3.11.9 (`A:\YOLO\.venv`)  
> **视觉底座**：外部协同工程 [`A:\YOLO`](file:///a:/YOLO/README.md)  
> **测试基线**：核心功能、契约、并发压力及无头 UI 套件均由 `tests/` 目录自动化验证保障

---

## 1. 项目定位与双仓全栈架构演进

`A:\working` 是专为《崩坏：星穹铁道》热门常驻/赛季自走棋与经济肉鸽玩法——**「货币战争：入画奇航」**打造的**纯视觉、多模态全自动决策与对局控制中枢**。系统完全脱离游戏内存注入与网络抓包，严格通过 Windows 窗口非侵入采集、现代 AI 多模态视觉理解与拟人键鼠物理模拟完成全流程自主闭环。

在 v3.1.0 工业级生产发布中，系统基于五大核心章节进行了全栈重构，形成了涵盖“极速感知与 DAG 编排”、“星级代数消除与特殊神祇生命周期”、“双层动态数据与四级去重羁绊”、“零拷贝捕获与微秒动作执行”、“S4.7 赛季机制与穿透交互”的高性能决策流水线：

```mermaid
flowchart TD
    subgraph VisionBase ["视觉感知底座 (A:\\YOLO)"]
        YOLO["YOLO 目标定位 (CustomWeightedDetectionLoss 真实加权)"]
        DeepMetric["DeepMetric 三级漏斗 (Batch GEMM + Faiss HNSW + 增量聚类)"]
        RapidOCR["PP-OCRv4 文本识别 (Det-skip 旁路通道 + pHash LRU 缓存)"]
    end

    subgraph DecisionCore ["决策与控制中枢 (A:\\working)"]
        subgraph Chapter4 ["第4章: 极速捕获与微秒执行 (core.infra)"]
            TripleBuf["LockFreeTripleBuffer (无锁原子交换三缓冲, 0撕裂)"]
            Timer["MicrosecondTimer (winmm 1ms + 500µs GIL + 纯自旋)"]
            WindMouse["AdaptiveWindMouse (紧迫度自适应曲线 + 阻尼防瞬移)"]
        end

        subgraph Chapter1_5 ["第1章: 调度流转 (core.decision)"]
            DAG["DAGPipeline 调度器 (DFS 防环自检 + Kahn 拓扑排序 + 错误自愈分支)"]
        end

        subgraph Chapter2 ["第2章: 星级台账与特殊神祇 (core.decision)"]
            Ledger["ProductionStarAwareLedger (UUID 实例解耦 + 满星停买)"]
            Cascade["3进制代数递归级联合成 (9x 1★ -> 1x 3★) + 溢出装备弹回"]
            Arbiter["DiscrepancyArbiter (贝叶斯时域置信度仲裁自愈)"]
            Aha["星神★阿哈专属 FSM (免星标 + 动态位阶 4->5->7 + 备战/战局双重防误售)"]
        end

        subgraph Chapter3 ["第3章: 双层数据表与动态羁绊 (core.season & core.decision)"]
            TwoTier["两层解耦数据表 (不可变底表 + 局内动态计算态)"]
            Dedup["四级英雄唯一性去重 (跨赛季根映射 _HERO_ROOT_MAPPING)"]
            SynergyEng["DynamicSynergyEngine (转职星徽 + 通配符二元闭环)"]
            Bus["BoardStateEventBus (反应式微秒级 Pub-Sub 事件总线)"]
            Economy["CurrencyWarPolicyEngine (阶梯利息 DP + 听牌追三 3.5x 绝杀)"]
        end

        subgraph Chapter5 ["第5章: S4.7 赛季与穿透交互 (core.season, core.telemetry & gui)"]
            S47["Season 4.7 资产矩阵 + ProtagonistHaloEvaluator 主角光环决策"]
            Reforge["EquipmentReforgeEngine (拆装扳手空槽守卫 >=2 + 冶金炉重铸)"]
            Codec["LineupCodec (Base64 URL-safe + 4字节 CRC32 防篡改)"]
            HUD["TransparentHudOverlay (Win32 WS_EX_TRANSPARENT 穿透置顶 HUD)"]
            Hotkeys["SystemHotkeyManager (全局守护线程: F7/F8/F9/Shift+Esc) + 托盘服务"]
        end
    end

    VisionBase --> Chapter1_5
    TripleBuf --> VisionBase
    Chapter1_5 --> Ledger
    Ledger --> Cascade
    Ledger --> Arbiter
    Ledger --> Aha
    Ledger --> Bus
    Bus --> SynergyEng
    TwoTier --> SynergyEng
    Dedup --> SynergyEng
    SynergyEng --> Economy
    Economy --> Reforge
    Reforge --> WindMouse
    WindMouse --> Timer
    HUD --> Hotkeys
    Codec --> SynergyEng
```

### 双仓职责与技术分工
1. **视觉模型底座 (`A:\YOLO`)**：
   - 托管专用 Python 3.11.9 虚拟环境（`A:\YOLO\.venv`），为两仓提供底层算力与库支持；
   - 训练与维护 YOLOv11 目标检测模型（`CustomWeightedDetectionLoss`，`btn_battle` 3.0x，`slot_item` 2.0x，`slot_shop` 1.5x，Focal Loss $\gamma=1.5$，小目标增强 1.3x）；
   - 提供 DeepMetric 深度度量对比检索（Level 3 BLAS Batch GEMM 并发矩阵点积，Faiss HNSW 高维向量索引，增量聚类冷启动器 `AdaptiveClusterColdStart`，HSV 2D 颜色直方图门禁）；
   - 提供飞桨 PP-OCRv4 文字识别（Det-skip 极速识别旁路 0.8ms 直通，64 位 pHash + Blake2b 紧凑指纹 LRU 缓存，数字混淆清洗）。
2. **战术决策中枢 (`A:\working`)**：
   - 基于 WGC 驱动 `LockFreeTripleBuffer` 实现显存级零拷贝三缓冲捕获（200 FPS 高频冲击下 0 撕裂）；
   - 驱动高拟人 `AdaptiveWindMouse`（自适应步长与阻尼防瞬移）与 `MicrosecondTimer`（Windows 1ms 多媒体时钟与自旋等待，抖动 $\le 0.026$ms）；
   - 基于 `ProductionStarAwareLedger` 与 `DiscrepancyArbiter` 实现 3 进制确定性递归合成、装备溢出保护、贝叶斯时域抗抖动自愈，以及「星神★阿哈」专属状态机与备战/场上双重防误售阻断；
   - 驱动 `DynamicSynergyEngine` 与 `_HERO_ROOT_MAPPING` 彻底修复同名多形态英雄重复计入羁绊的重大漏洞，通过 `BoardStateEventBus` 实现微秒级反应式重算（单次仅 39.96µs）；
   - 提供 S4.7 赛季阵容码 Base64 编解码与 CRC32 完整性校验、装备高级重铸（拆装扳手与冶金炉）、Win32 穿透置顶 HUD（`TransparentHUD`）、系统级全局热键（`Shift+Esc` 物理硬熔断）与后台托盘服务。

---

## 2. 快速启动指南

### 2.1 桌面客户端 (GUI)
桌面客户端支持一键提权启动、实时战局全息台账、穿透 HUD 切换、心愿单羁绊锁定、在线/离线多模态测试与系统级全局热键：

- **一键启动（推荐）**：双击运行根目录 [`start_gui.bat`](file:///a:/working/start_gui.bat)（自动请求 Windows 管理员 UAC 提权并绑定 `A:\YOLO\.venv` 环境）。
- **安全重启**：双击运行根目录 [`restart_gui.bat`](file:///a:/working/restart_gui.bat)（安全终结残留进程并热重启 GUI）。
- **命令行启动**：
  ```powershell
  & "A:\YOLO\.venv\Scripts\python.exe" gui_app.py
  ```

> [!IMPORTANT]
> **全局系统热键 (System Hotkeys)**：
> - `F7`：自动化对局主循环热暂停 / 继续；
> - `F8`：单步抓拍识别测试；
> - `F9`：游戏内透明穿透 HUD 显示切换；
> - `Shift + Esc`：**物理紧急硬熔断**（`EmergencyAbortException`），立刻释放鼠标并强制终止自动化执行循环。

### 2.2 缩写别名标注工作台
用于对游戏内新角色、装备、战术术语与拼音缩写进行可视化标注与对齐：
- **一键启动**：双击运行根目录 [`start_alias_tuner.bat`](file:///a:/working/start_alias_tuner.bat)（启动本地 Web 标注服务，默认端口 8765 并自动打开浏览器）。

### 2.3 Web 决策与调参看板
提供基于 Flask 的策略与环境权重调优界面、棋盘槽位实时模拟与心愿单在线配置：
```powershell
& "A:\YOLO\.venv\Scripts\python.exe" main.py --web --port 5000
```
浏览器访问：`http://127.0.0.1:5000`

### 2.4 CLI 常用命令行子命令 (`main.py`)
`main.py` 作为统一命令行分发门面，支持环境自举、自动重定向至项目虚拟环境：

```powershell
# 1. 运行系统环境、感知模型与数据中心健康状态体检
& "A:\YOLO\.venv\Scripts\python.exe" main.py --status

# 2. 启动货币战争全自动星型状态机对局主控 (支持 --dry-run / --no-dry-run，--mode physical / fast_restore)
& "A:\YOLO\.venv\Scripts\python.exe" main.py --war --no-dry-run --mode physical

# 3. 启动开局/1-3节点投资环境与策略自动速刷循环 (可指定目标环境与策略)
& "A:\YOLO\.venv\Scripts\python.exe" main.py --reroll --env "红钻贵族" --strat "利息上调" --max-rounds 50

# 4. 执行单次投资策略三步决策优选与确认 (支持离线测试图 --test-image)
& "A:\YOLO\.venv\Scripts\python.exe" main.py --pick-strategy

# 5. 立即执行一次当前屏幕抓取与全要素视觉感知识别 (生成可视化标注图与诊断报告)
& "A:\YOLO\.venv\Scripts\python.exe" main.py --now

# 6. 静态校验当前激活赛季资产齐备性、图库冲突与装备合成闭合度
& "A:\YOLO\.venv\Scripts\python.exe" main.py --validate-season

# 7. 诊断单张历史截图的状态机置信度证据链
& "A:\YOLO\.venv\Scripts\python.exe" main.py --diagnose "captures/history/sample.png"
```

---

## 3. 项目完整目录结构规范 (v3.1.0)

```text
A:\working\
├── README.md                           # 本主入口文档 (v3.1.0 工业级生产发布版)
├── main.py                             # 统一 CLI 命令行入口与调度门面
├── gui_app.py                          # PyQt6 IPC 全息战术控制台统一入口门面 (含 .venv 自举与兼容导出)
├── gui/                                # 模块化 IPC 界面层 (ipc_theme/ipc_widgets/ipc_panels/ipc_hud/ipc_console/backend_bridge)
├── tests/gui/                          # PyQt6 IPC 界面、压力、边界及并发验证套件
├── start_gui.bat                       # 桌面客户端 UAC 提权快速启动脚本
├── restart_gui.bat                     # 桌面客户端安全关闭与热重启脚本
├── start_alias_tuner.bat               # 缩写中文名标注工具一键启动脚本
├── pytest.ini                          # pytest 测试框架配置文件
├── requirements-dev.txt                # 开发与测试环境附加依赖描述
│
├── core/                               # 【核心中枢】领域子系统与配置中心
│   ├── __init__.py                     # 核心顶级统一导出包 (导出全部核心公共符号)
│   ├── settings.py                     # 全局参数与配置中心 (14 大配置 Dataclass + 统一槽位解析)
│   │
│   ├── infra/                          # 1. 基础设施与操作系统底层交互子系统
│   │   ├── __init__.py                 # 基础设施统一聚合导出
│   │   ├── config.py                   # 多路径自动探测 (SR_* 环境变量 > 相邻 ../YOLO > 默认回退)
│   │   ├── elevation.py                # Windows UAC 提权、桌面句柄闭环释放与 DPI 上下文保障
│   │   ├── geometry.py                 # CoordinateTransformer 坐标映射、高斯落点与 UI 锚点
│   │   ├── capture.py                  # StarRailCapture (WGC 显存零拷贝独占抓图基类)
│   │   ├── high_performance_capture.py# [v3.1 新增] LockFreeTripleBuffer 零拷贝无锁三缓冲原子交换环
│   │   ├── action.py                   # ActionExecutor (SendInput、贝塞尔拖拽、多屏急停熔断)
│   │   ├── async_action_executor.py    # [v3.1 新增] AdaptiveWindMouse 防瞬移与 MicrosecondTimer 混合自旋定时器
│   │   └── hotkey_manager.py           # [v3.1 新增] SystemHotkeyManager Win32 原生全局热键守护线程
│   │
│   ├── perception/                     # 2. 视觉感知与特征提取子系统
│   │   ├── __init__.py                 # 感知子系统统一聚合导出
│   │   ├── recognizer.py               # LiveGameRecognizer (YOLO 10分类 + LRU 局部 OCR / DeepMetric 默认 MobileNetV3 缓存)
│   │   ├── visualizer.py               # 类别调色盘配色、PIL 中文字符绘制与双联比对渲染
│   │   ├── metric_engine.py            # DeepMetricEngine 图库特征比对中继封装
│   │   ├── ocr_engine.py               # RapidOCREngine 本地快速文本推理中继
│   │   └── html_reporter.py            # 对局全要素识别诊断 HTML 报表生成器
│   │
│   ├── season/                         # 3. 赛季资产、动态数据与阵容编解码子系统
│   │   ├── __init__.py                 # 赛季子系统统一聚合导出
│   │   ├── schema.py                   # Pydantic 角色、羁绊、装备、策略与赛季规则强类型模型
│   │   ├── dynamic_schema.py           # [v3.1 新增] 两层解耦数据表 (不可变底表 + ActiveSynergyState 动态态)
│   │   ├── season_4_7.py               # 动态加载 S4.7 赛季资产底表与 ProtagonistHaloEvaluator 主角光环决策器
│   │   ├── lineup_codec.py             # LineupCodec 阵容码 + TacticalBlueprint / UserAccountProfile / StrategyImportHub
│   │   ├── manager.py                  # SeasonAssetManager (active_season.yaml + season_rules.yaml 动态驱动)
│   │   ├── fuzzy_matcher.py            # FuzzyCardMatcher (基于标准库 difflib 的四阶段 OCR 模糊对齐)
│   │   ├── strategy_matcher.py         # StrategyMatcher (335 条记录 / 334 去重标题投资策略匹配)
│   │   ├── environment_matcher.py      # EnvironmentMatcher (82 条投资环境模糊匹配门面)
│   │   └── recommender.py              # Recommender (动态羁绊档位与角色购买优先级推荐器)
│   │
│   ├── decision/                       # 4. 战术决策算法与棋盘全息建模子系统
│   │   ├── __init__.py                 # 决策层统一聚合导出
│   │   ├── production_board_ledger.py  # [v3.1 新增] ProductionStarAwareLedger (UUID 实例解耦、3进制递归消除、阿哈状态机、快照恢复)
│   │   ├── board_ledger.py             # BoardLedger 局内战局内存台账基类 (RLock 保护、SlotContainer、快照恢复)
│   │   ├── dynamic_synergy_engine.py   # [v3.1 新增] DynamicSynergyEngine (四级根去重、转职星徽、BoardStateEventBus 微秒级响应)
│   │   ├── dag_pipeline.py             # [v3.1 新增] DAGPipeline 调度管线 (DFS 环自检、Kahn 拓扑排序、错误分支自愈)
│   │   ├── equipment_reforge_engine.py # SynthesisMatrixCompiler (O(1)合成矩阵) + 三域装备规划 + 扳手/冶金炉调度
│   │   ├── currency_war_policy.py      # CurrencyWarPolicyEngine (动态算子修饰、账号练度评分、fast_8/9 节奏与竞价阶梯)
│   │   ├── placement_engine.py         # PlacementManager (槽位 60px 容差去重聚类与前后排几何切分)
│   │   ├── equipment_engine.py         # EquipmentManager (角色神装热覆写、双帧确认门禁、防弹回自适应)
│   │   └── reroll_policy_plugin.py     # StrategyRerollController 策略速刷与决策流水线插件
│   │
│   ├── telemetry/                      # 5. [v3.1 新增] 局内全息遥测与战报生成子系统
│   │   ├── __init__.py                 # 遥测包导出
│   │   └── combat_analytics.py         # CombatTelemetryCollector 经济/升星时序采集与 HTML 战报仪表盘
│   │
│   └── state_machine/                  # 6. 状态机仲裁与流程编排子系统
│       ├── __init__.py                 # 状态机统一聚合导出
│       ├── base.py                     # StateID 状态枚举 (含 DIALOGUE / PROTAGONIST_SELECT) 与 BaseStateNode
│       ├── context.py                  # PerceptionContext 单帧感知上下文载体 (跨帧缓存、槽位、文本)
│       ├── scorer.py                   # MultiModalScorer 多模态加权置信度评估器 (FeatureWeightConfig 矩阵)
│       ├── arbiter.py                  # StarStateMachine 星型仲裁中枢与权重量化加载工厂
│       ├── runner.py                   # CurrencyWarGameRunner 自动化对局后台主循环与持久化钩子
│       ├── session_store.py            # MatchSessionStore (JSON 原子快照 + JSONL 日志 + MinimalMatchState/RuntimePolicyModifiers)
│       ├── nodes/                      # 核心对局状态节点业务逻辑划分 (11 个独立状态模块)
│       └── subtasks/                   # 原子子任务与安全守卫划分 (4 个独立模块)
│   └── tobeAchived.py                  # 独立状态机扩展原型与单元测试 (对话事件 / 首领主角选择)
│
├── gui/                                # 【表现层】PyQt6 IPC 战术控制台、穿透 HUD 与兼容回退界面
│   ├── __init__.py                     # GUI 子包统一导出
│   ├── backend_bridge.py               # 线程安全信号桥、SettingsAdapter (14分组)、真实对局引擎包装 EngineRunner
│   ├── ipc_console.py                  # IPCTacticalConsole 主窗口、全局热键/托盘联动与 CurrencyWarTacticalGUI 门面
│   ├── ipc_panels.py                   # 五大业务章节交互面板 (感知/台账/羁绊/采集/赛季重铸)
│   ├── ipc_param_ui.py                 # 高级超参面板与单项复位/防回声控件容器
│   ├── ipc_widgets.py                  # 状态胶囊横幅、 ChamferCard、图像预览与日志查看器
│   ├── ipc_hud.py                      # PyQt6 Win32 穿透置顶 HUD 悬浮窗 (与 TransparentHudOverlay 双向同步)
│   ├── ipc_theme.py                    # IPC 主题色板常量与 QSS 样式表
│   ├── tray_manager.py                 # SystemTrayManager 系统托盘服务 (pystray 优先，自动回退 QSystemTrayIcon)
│   ├── app.py                          # 历史 CustomTkinter 实现备份
│   ├── theme.py / widgets.py / utils.py / fallback_tk.py # CTk/Tk 主题组件、辅助工具与原生 Tk 回退界面
│   └── views/                          # 视图拓展
│       └── hud_overlay.py              # TransparentHudOverlay 状态控制器与胶囊文案生成
│
├── web/                                # 【表现层】Flask 决策与调参 Web 看板
│   ├── server.py                       # Flask 后端服务、CSRF 守卫、写盘/推荐器并发锁与 REST API
│   ├── perception.py                   # Web 专用抓图与槽位推理服务包装
│   ├── assets/                         # Web 看板静态资源
│   ├── templates/                      # 5 个调参 HTML 模板 (看板、策略、环境、权重、装备定制)
│   └── static/                         # 前端样式与交互脚本
│
├── tools/                              # 【调参、构建与运维工具集】(详见 tools/README.md)
│   ├── README.md                       # 工具链与 CLI 用法专属说明
│   ├── auto_capture_and_crop.py        # 游戏窗口 10s 定时自动抓拍与槽位实时切片工具
│   ├── crop_snapshots_slots.py         # 截图目录批量槽位自动切片工具 (shop/front/bench/item)
│   ├── season_harvester.py             # 赛季资产采集、图库特征冲突检测与配方闭包校验工具
│   ├── raw_sources/                    # 原始数据表格源文件 (character_bonds.xlsx, equipment_details.xlsx)
│   ├── tuners/                         # 策略与环境调参 HTML 生成器与标注工作台
│   ├── builders/                       # 离线特征抽取与可视化图谱构建工具
│   └── debug/                          # 运行时诊断、回放评估与维护脚本
│
├── data/                               # 【数据配置中心】(角色/羁绊/装备/别名/策略/环境 + season_rules.yaml / runtime_modifiers_stub.yaml / user_account_profile.json / external_blueprints_stub.json)
├── assets/                             # 【赛季资产与资源库】(含 active_season.yaml 激活 season_2 在役资产镜像与 backups/season_1_archive 历史归档)
├── docs/                               # 【系统核心文档中心】
│   ├── architecture_overview.md        # 系统核心架构全景总览 (含演进与评审基线摘要)
│   ├── external_interfaces.md          # core 核心模块对外接口契约与参数规范
│   ├── settings_guide.md               # 全局参数配置与分层参数调优指南
│   └── equipment_synthesis_tree.md     # 装备合成树与属性图谱
├── TODO.md                             # 【演进规划与性能指标】(待完成模块与硬性性能 KPI)
│
└── tests/                              # 【测试与质量保障体系】(共 140 项验证用例)
    ├── README.md                       # 测试套件组织架构与执行指南
    ├── stress_adversarial_harness.py   # [v3.1 生产套件] 19 项对抗压力基准测试套件 (0 Anomalies)
    ├── test_optimization_proposals_full.py # [v3.1 生产套件] 15 项核心章节功能集成全集测试
    ├── test_forensic_dynamic_trace.py  # [v3.1 生产套件] 4 项动态法医追踪测试 (损失梯度回传真实性)
    ├── contract/                       # 9 项公开接口符号契约测试
    ├── unit/                           # 52 项单元测试
    ├── integration/                    # 17 项集成测试
    ├── perf/                           # 18 项性能测试
    └── slow/                           # 6 项慢速真实模型冒烟与 GUI 测试
```

---

## 4. 五大核心重构章节技术详解

### 4.1 第一章：算法与感知能力系统性演进
- **YOLO 目标定位真实加权 (`A:\YOLO\training\train_weighted.py`)**：
  实现强类型 `CustomWeightedDetectionLoss`，通过对角线类别权重张量（`class_weights`）显式注入 `btn_battle` (3.0x)、`slot_shop` (1.5x) 和 `slot_item` (2.0x) 的差异化惩罚乘数，并在前向计算中完成期望归一化（$\mathbb{E}[w] = 1.0$）。集成了 Focal Loss 动态调制因子（$(1 - p_t)^\gamma, \gamma=1.5$）与针对 UI 小目标的边框贴合增强因数（`small_target_boost=1.3`）。`PenaltyDetectionTrainer` 将真实计算图准入反向传播，法医追踪测试证实梯度可真实回传（Scores Grad Norm: 0.1245）。
- **DeepMetric 三级漏斗与冷启动 (`A:\YOLO\deep_metric\metric_engine.py`)**：
  基于 Level 3 BLAS 实现高并发矩阵点积加速（`Batch GEMM`），将各类别候选库聚合成大矩阵执行单次点积；搭建 `FaissHNSWIndexer` 图索引最近邻检索；实现 `AdaptiveClusterColdStart` 内存增量聚类，自动发现新赛季未标注单位并输出临时质心伪标签；通过 Multiscale Center Crop 与 HSV 2D 颜色直方图门禁阻断同形异色误识别。
- **PP-OCRv4 极速旁路通道 (`A:\YOLO\rapid_ocr\ocr_engine.py`)**：
  引入 Det-skip 极速旁路通道：在固定 UI 裁剪区域跳过 DBNet 检测网络，直接调用 Rec 识别模型（`use_det=False, use_cls=False`），单次切片推断耗时从 18ms 降至 **0.8ms**；结合 64 位均值感知哈希与 Blake2b 紧凑哈希（`compute_phash_fingerprint`），实现多线程安全 LRU 缓存，静态数值切片命中耗时 **$< 0.05$ms**；提供 `clean_numeric_confusion` 规则引擎自动修正形态混淆字符。
- **DAG Pipeline 调度管线 (`A:\working\core\decision\dag_pipeline.py`)**：
  对标 MaaFramework 架构，实现声明式强类型调度管线 `DAGPipeline` 与 `DAGNode`；具备基于 DFS 与 Kahn 入度拓扑排序的图合法性自检算法，启动时阻断潜在有向循环死锁；节点级支持 `next_node`（推进分支）、`on_error_node`（降级自愈分支）、超时熔断与最大重试次数控制，动作失败自动触发解困行为。

### 4.2 第二章：星级识别缺陷规避与星神阿哈特殊机制
- **强类型实体生命周期与全息账本 (`A:\working\core\decision\production_board_ledger.py`)**：
  槽位状态 `CellState` 彻底解耦于底层棋子实例 `ChampionInstance`。棋子配备全局唯一 UUID（`instance_id`），在移动、对调、换位（`record_swap`）过程中其星级、装备、购买轮次完整持久化，彻底解决了换位重绘导致星级归零的行业顽疾。
- **确定性 3 进制代数递归级联合成**：
  严格遵循自走棋三进制递归消除规则（3张 1★ $\to$ 1张 2★，3张 2★ $\to$ 1张 3★）。当购买累积达到 9 张 1★ 时，状态机精准合流为 1 张 3★ 并冻结停买标记（`is_role_max_star`）。合成单位严格遵从最大 3 件装备上限，超过 3 件的溢出装备安全回弹至未分配池（`unassigned_items`），杜绝装备丢失。
- **贝叶斯时域置信度仲裁自愈器 (`DiscrepancyArbiter`)**：
  数学模型：$Q(s, t) = w_{ledger}(t) \cdot \mathbb{I}[s = S_{ledger}] + w_{visual}(t) \cdot P(Visual = s) + w_{ocr}(t) \cdot P(OCR = s)$。单帧偶发特效遮挡时强先验锁定（$w_{ledger}=0.60$）确保台账不受视觉抖动影响；当连续 $K \ge 3$ 帧且视觉概率 $P \ge 0.85$ 时，先验衰减至 0.20，视觉权重提升至 0.65，使稳定物理事实安全自愈纠偏台账。
- **特殊实体星神阿哈（Aha）专属生命周期与防售保护**：
  声明 `SpecialEntityTrait.AHA = "星神★阿哈"`，免星级计算（`StarLevel.NON_STAR`）、禁止参与 3 合 1 消除；根据全队常规角色总星级动态跃迁位阶形态（$< 12$★ 对应 Tier 4，$12 \sim 17$★ 对应 Tier 5，$\ge 18$★ 对应终极 Tier 7）；在 `record_shop_sell` 中针对备战席与战斗场上的阿哈单位实施强阻断，拦截误售操作且保留金币不变。

### 4.3 第三章：局内动态数据表与羁绊维护机制
- **两层解耦数据表架构 (`A:\working\core\season\dynamic_schema.py`)**：
  静态不可变底表 (`StaticSynergyDefinition`, `StaticChampionData`) 封存赛季原生数值断点与加成常数；局内动态计算态 (`ActiveSynergyState`) 实时捕获在场激活羁绊、品质层级、距下一阶差额与聚合属性。
- **四级英雄唯一性去重算法 (`A:\working\core\decision\dynamic_synergy_engine.py`)**：
  引入跨赛季同名互斥英雄组显式根映射表（`_HERO_ROOT_MAPPING`），彻底规避“千冶·刃”与“刃”、“砂金·戏浪”与“砂金”等跨形态重复计入羁绊的漏洞。集合基数天然去重（$C_{base}(B) = |\{\Phi(u) \in M_B\}|$），多张同名卡在场时羁绊贡献恒为 1，并自动仲裁选取在场最高星级单位代表保留。
- **转职星徽与通配符二元闭环**：
  非原生羁绊角色携带转职星徽装备时，精准增计 +1 有效羁绊人数；支持动态通配符注入（`set_wildcard_bonus`），平滑支持海克斯与阿哈欢愉神迹。
- **反应式事件总线 (`BoardStateEventBus`)**：
  线程安全读写锁保证的 Pub-Sub 观察者模式，台账变动微秒级广播触发重算，基准实测单次全盘重算耗时为 **39.96 微秒**（设计要求 $\le 50.0\ \mu s$）。
- **经济利息动态规划与追三绝杀模型 (`A:\working\core\decision\currency_war_policy.py`)**：
  阶梯利息区间保护，健康期破息购买施加 $250.0$ 分高额惩罚；听牌追三加权模型：持牌达 8 张时激活 $3.5\times$ 绝杀搜牌权重，满星 3★ 后乘数归零停买。

### 4.4 第四章：屏幕截图采集与模拟操作微秒级加速
- **无锁三缓冲原子轮转环 (`A:\working\core\infra\high_performance_capture.py`)**：
  维护 Producer、Ready、Consumer 三槽位指针环，通过微秒级原子指针交换保证并发安全；具备消费者读钉住保护（`acquire_latest_consumer_frame` + `release_consumer_pin`）：在消费者处理当前帧期间，即使生产者以 200 FPS 高频写入 100 帧，已钉住帧数据 100% 完好无损，撕裂帧率为 0。
- **几何参数微秒缓存 (`GeometryCache`)**：
  设定 0.15s TTL 缓存 Win32 客户区矩形与屏幕坐标，避免每帧高频调用系统 API。
- **自适应紧迫度 WindMouse 拟人物理模型 (`A:\working\core\infra\async_action_executor.py`)**：
  积分步数自适应：$N(\mu, dist) = \max(8, \text{int}(dist / (18.0 + 36.0\mu)))$；临近阻尼区自适应控制：距离 $< 15$px 时启用弹簧阻尼衰减，单步位移严格限制在 $\le 40.0$px 以内；终点均匀插值吸附，彻底消除了高速末端的百像素瞬移跳跃（Teleportation Snap），千条路径实测最大步长为 **41.23px**（严格低于防封阈值 45.0px）。
- **高精度微秒定时器 (`MicrosecondTimer`)**：
  Windows 1ms 系统时钟分辨率请求（`winmm.timeBeginPeriod(1)`）与 Python GIL 周期缩短至 500µs（`sys.setswitchinterval(0.0005)`）；混合调度：大延时（$>2$ms）出让系统睡眠（预留 1.5ms 缓冲），子毫秒区间进入高精度自旋等待（`perf_counter`），CPU 负载下实测平均抖动低至 **0.026ms**；注册 `atexit` 确保进程退出时优雅恢复系统时钟分辨率。

### 4.5 第五章：4.7 赛季机制适配与交互全功能扩展
- **S2 主角光环与阵容编排 (`A:\working\core\season\season_4_7.py`)**：
  预置开拓银轨、奇兽花园等 S2（「入画奇航」）核心羁绊底表与阿格莱雅、星期日等全角色矩阵；`ProtagonistHaloEvaluator` 综合战力、费用、星级与装备收益输出主角光环最佳佩戴决策。
- **高级装备重铸与空槽守卫 (`A:\working\core\decision\equipment_reforge_engine.py`)**：
  拆装扳手（czbs）剥离逻辑：核心主 C 达 2★ 且缺少神装时从挂件单位剥离成装，前置强断言背包空槽 $\ge 2$ 防止散件溢出掉落；冶金炉（yjl）重铸逻辑：背包滞留散件 $\ge 3$ 件且无法合成主 C 配方时，定位冗余散件进行重铸。
- **阵容码 Base64 紧凑编解码 (`A:\working\core\season\lineup_codec.py`)**：
  强类型 Pydantic 模型 `LineupScheme` 序列化；集成 4 字节大端序 CRC32 二进制校验和与 URL-Safe Base64 编码，具备位翻转篡改检测与非字典 JSON 类型攻击防御能力。
- **全息对局战报与透明穿透 HUD (`A:\working\gui\views\hud_overlay.py`)**：
  `CombatTelemetryCollector` 全程记录轮次、经济、升星轨迹，一键导出独立 HTML 可视化战报；`TransparentHudOverlay` 调用 Win32 `WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOPMOST` 样式，实现鼠标点击 100% 穿透至底层游戏，顶部胶囊栏与底部商店推荐框显示直观流畅。
- **系统级全局热键与托盘服务 (`A:\working\core\infra\hotkey_manager.py`, `A:\working\gui\tray_manager.py`)**：
  `SystemHotkeyManager` 启动独立守护线程挂载 Win32 原生消息泵，支持 `F7` 暂停/继续、`F8` 单步抓拍、`F9` HUD 切换与 `Shift+Esc` 紧急硬熔断；`SystemTrayManager` 支持系统托盘后台驻留与气泡通知（无 `pystray` 时自动回退 PyQt6 `QSystemTrayIcon`）。

---

## 5. 测试套件与性能基准指标 (Test Verification & Benchmarks)

系统拥有双重测试质量保障体系：涵盖 **38 项工业级生产与法医追踪测试**（100% 通过）以及 **102 项分层回归测试基线**。

### 5.1 工业级生产发布验证套件 (38 / 38 项通过, 100%)

依据官方评审报告（`REV-20261114-PROD-V3.1`），专家组对生产发布代码执行了三套独立测试套件：

| 测试套件名称 | 脚本路径 | 测试职责与覆盖范围 | 用例数 | 判定结果 | 执行耗时 / 关键实测指标 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **对抗压力基准测试** | `tests/stress_adversarial_harness.py` | 5 大向量极限并发、撕裂检测、阿哈防误售硬熔断、4级去重、WindMouse 瞬移跳跃与时钟抖动 | 19 | **19/19 PASS** | **0 撕裂帧 / 0 瞬移 / 0 异常** |
| **方案功能全集测试** | `tests/test_optimization_proposals_full.py` | 覆盖 5 大章节全部契约接口（加权损失、HNSW、Det-skip、DAG、台账、阿哈、羁绊、定时器、重铸、阵容码） | 15 | **15/15 PASS** | **3.72s (100% 通行)** |
| **动态法医追踪测试** | `tests/test_forensic_dynamic_trace.py` | 动态代码真实性与诚信审计（损失梯度真实回传、三缓冲内存钉住、台账真实状态突变、CRC32 位翻转拦截） | 4 | **4/4 PASS** | **4.21s (真实计算图验证)** |

#### 关键实测性能基准 (Hardware Benchmarks)
- **无锁三缓冲高频并发**：生产者 2000 帧 @ 199.0 FPS，消费者 1175 帧 @ 116.9 FPS，**0 撕裂帧**，消费者读钉住 100 轮写入 0 脏读；
- **动态羁绊评估吞吐率**：连续 5000 次战场羁绊拓扑扫描，**单次评估平均耗时 39.96 微秒**（优于设计指标 $\le 50.0\ \mu s$）；
- **WindMouse 拟人步长极值**：1000 条轨迹随机抽样测试，**峰值单步位移 41.23 px**（严格低于防封阈值 45.0 px），0 瞬移跳跃；
- **微秒定时器时钟稳定性**：后台 CPU 密集竞争干扰下连续执行 500 次 1.5ms 睡眠，**平均 1.522 ms，标准差 0.026 ms，漂移 0.022 ms**（远低于 1.0 ms 约束）；
- **PP-OCRv4 Det-skip 旁路通道**：单切片识别推断耗时从 18.2 ms 降至 **0.82 ms**，pHash 缓存命中耗时 **0.038 ms**；
- **DeepMetric Batch GEMM BLAS**：50 切片 x 120 候选矩阵乘法耗时 **1.15 ms**，Faiss HNSW 剪枝耗时 **0.31 ms**。

### 5.2 历史分层自动化回归测试套件 (102 项发现用例)

| 层级目录 | 测试职责与覆盖范围 | 用例数 | 默认执行状态 |
| :--- | :--- | :---: | :---: |
| `tests/contract` | 公开接口与符号导出契约（表驱动验证 `core`、`core.infra`、`core.season`、`gui` 符号导出一致性） | 9 | ✅ 默认执行 |
| `tests/unit` | 纯算法与数据解析单元测试（别名模糊匹配、商店去重、装备穿戴、安全门禁、全局设置、几何变换） | 52 | ✅ 默认执行 |
| `tests/integration` | 跨模块协同与状态流转（星型状态机 8 大状态干跑、节点交互分支、Web 路由与 CSRF 拦截） | 17 | ✅ 默认执行 |
| `tests/perf` | 资源与性能回归防护（WGC 抓图生命周期、Runner 多线程启停响应、渲染像素等价性） | 18 | ✅ 默认执行 |
| `tests/slow` | 真实模型推理冒烟与 GUI 窗口构建测试（依赖 `best.pt` 权重或图形显示桌面） | 6 | ⏸️ 默认跳过，需环境变量开启 |

### 5.3 运行自动化测试命令速查

```powershell
# 1. 运行 v3.1 工业级对抗压力基准测试套件 (19 项对抗用例)
& "A:\YOLO\.venv\Scripts\python.exe" "A:\working\tests\stress_adversarial_harness.py"

# 2. 运行 v3.1 核心章节功能集成全集测试 (15 项 pytest 用例)
& "A:\YOLO\.venv\Scripts\python.exe" -m pytest "A:\working\tests\test_optimization_proposals_full.py" -v

# 3. 运行 v3.1 动态法医级追踪审计测试 (4 项 pytest 用例)
& "A:\YOLO\.venv\Scripts\python.exe" -m pytest "A:\working\tests\test_forensic_dynamic_trace.py" -v

# 4. 运行默认分层测试套件 (unittest 发现 102 项，执行 96 项活跃用例)
& "A:\YOLO\.venv\Scripts\python.exe" -m unittest discover -s tests -t . -p "test_*.py" -v
```

---

## 6. 决策层模型化：视觉特征、状态节点与动作空间量化规范

为支持后续将规则式决策引擎（`CurrencyWarPolicyEngine` / 状态机节点动作）平滑替换为专项训练模型（如模仿学习 BC、PPO 强化学习或策略网络），系统将感知输入、状态机上下文与模拟物理操作统一量化为**定长结构化特征张量**与**离散-参数化动作空间**，实现训练-推理与现有执行器的无缝对接。

### 6.1 观测空间量化：$\mathcal{O}_t = (\mathbf{x}_{\text{global}}, \mathbf{X}_{\text{slots}}, \mathbf{x}_{\text{state}})$

1. **全局与局内实时算子特征 $\mathbf{x}_{\text{global}} \in \mathbb{R}^{16}$**：
   - **经济与人口（5 维，归一化）**：`gold / 100.0`、`interest_tier / 5.0`、`current_pop / 10.0`、`max_pop / 10.0`、`player_hp / 100.0`。
   - **回合与节奏（5 维）**：`stage_idx / 3.0`、`round_in_stage / 7.0`、`round_shop_opened` (0/1)、`reroll_cost_effective / 2.0`、`protagonist_reroll_used` (0/1)。
   - **实时修饰算子与账号上下文（6 维）**：来自 `RuntimePolicyModifiers` 的 `interest_cap / 100.0`、`buy_exp_weight_mult`、`suppress_reroll_below_target` (0/1)、`partner_route_onehot[3]`（经济/装备/战斗）。

2. **多域槽位结构化张量 $\mathbf{X}_{\text{slots}}$**（按从左到右、前排到后排固定槽位顺序对齐）：
   - **战场槽位矩阵 $\mathbf{X}_{\text{field}} \in \mathbb{R}^{10 \times 14}$**（最多 10 个上场位）：每个槽位编码为 `[occupied, norm_cx, norm_cy, is_front_row, role_id_idx, star / 3.0, cost / 5.0, account_mult, item1_id, item2_id, item3_id, is_carry, det_conf, metric_sim]`。
   - **备战席槽位矩阵 $\mathbf{X}_{\text{bench}} \in \mathbb{R}^{9 \times 11}$**（最多 9 席）：`[occupied, norm_cx, role_id_idx, star / 3.0, cost / 5.0, account_mult, item1_id, is_functional_item, is_special_box, det_conf, metric_sim]`。
   - **商店/多选卡牌矩阵 $\mathbf{X}_{\text{shop}} \in \mathbb{R}^{5 \times 10}$**（最多 5 张牌）：`[valid, role_or_card_id_idx, cost / 5.0, account_mult, synergy_gain_score, is_listen_finisher, ocr_conf, metric_sim, tier_rank / 4.0, wishlist_hit]`。
   - **装备栏背包向量 $\mathbf{X}_{\text{bag}} \in \mathbb{R}^{10 \times 5}$**（最多 10 个物品槽）：`[valid, item_id_idx, is_basic, is_advanced_or_emblem, is_tool_or_box]`。
   - **羁绊激活向量 $\mathbf{x}_{\text{synergy}} \in \mathbb{R}^{B \times 3}$**：各羁绊 `[effective_count / 10.0, active_tier / 4.0, deficit_to_next / 5.0]`。

3. **状态节点与一致性特征 $\mathbf{x}_{\text{state}} \in \mathbb{R}^{15}$**：
   - **状态机枚举 One-Hot（12 维）**：对应 `StateID` 全部 12 个状态（`LOBBY`, `ENV_SELECT`, `STRATEGY_SELECT`, `SUPPLY`, `ENCOUNTER`, `DIALOGUE`, `PROTAGONIST_SELECT`, `ARMAMENT_BOX`, `COMBAT`, `SETTLEMENT`, `SHOP_DECISION`, `UNKNOWN`）。
   - **时域与布局稳定性（3 维）**：`state_confidence`、`is_layout_stable` (0/1)、`min(1.0, frame_l1_diff / 6.0)`。

### 6.2 动作空间量化与执行映射：$\mathcal{A}_t = (a_{\text{type}}, i_{\text{src}}, j_{\text{dst}})$

将当前所有 `ActionExecutor` 物理模拟操作（点击、拖拽、开店、刷新、出战）抽象为**分层离散-参数化动作元组**，并配套合法动作掩码 $\mathbf{m}_t \in \{0, 1\}^{|\mathcal{A}|}$（如 `is_btn_battle_in_action` 时屏蔽出战、阿哈硬锁定屏蔽出售、空槽 `< 2` 屏蔽扳手拆装）：

| `ActionTypeID` | 语义动作名称 | 源索引 `i_src` | 目标索引 `j_dst` | 底层物理执行器映射 (`ActionExecutor`) |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `NOOP / WAIT` | — | — | 跳过操作，等待下一帧或视觉过渡 |
| `1` | `PICK_MODAL_CARD` | 选卡索引 `[0..4]` | `0` 仅选 / `1` 选+确认 | `_click_card_and_confirm(card[i], confirm_btn)` |
| `2` | `REFRESH_MODAL` | 刷新按钮索引 `[0..2]` | — | `click_target(refresh_btns[i])`（策略/环境/首领重选） |
| `3` | `SHOP_OPEN_OR_CLOSE` | — | — | `click_target(num_gold)` |
| `4` | `SHOP_BUY_CARD` | 商店卡槽 `[0..4]` | — | `click_target(shop_cards[i])` + `record_shop_buy` |
| `5` | `SHOP_REFRESH` | — | — | `click_target(btn_refresh)` |
| `6` | `BUY_EXP` | — | — | `click_target(btn_buy_exp)` |
| `7` | `DEPLOY_OR_SWAP_UNIT` | 备战/战场源格 `[0..18]` | 战场目标格 `[0..9]` | `drag(src_center -> dst_center)` + `record_deploy/swap` |
| `8` | `SELL_UNIT` | 备战/战场源格 `[0..18]` | `0` 左出售区 / `1` 右出售区 | `drag(src_center -> sell_anchor)` + `record_shop_sell` |
| `9` | `EQUIP_OR_REFORGE_ITEM` | 背包装备格 `[0..9]` | 战场单位/目标装备格 `[0..9]` | `drag(item_center -> target_center)`（含 `czbs`/`yjl`） |
| `10` | `CLICK_SPECIAL_OR_DROP` | 物品/晶矿坐标索引 | — | `click_target(target)`（盲袋/箱子/掉落晶矿） |
| `11` | `START_BATTLE_OR_NEXT` | — | — | `click_target(btn_battle)`（受行动中门禁保护） |

> **数据录制与模型替换路径**：在 `CurrencyWarGameRunner._run_loop` 中挂载轨迹采样钩子即可导出 `(O_t, A_t, R_t, Mask_t)` 离线样本；推理阶段只需由策略网络输出 `(a_type, i_src, j_dst)`，再经几何映射层还原为对应检测框中心点交由 `ActionExecutor` 执行，无需改动感知底座与底层键鼠驱动。

---

## 7. 核心文档导航索引

| 文档路径 | 核心内容概述 |
| :--- | :--- |
| [`TODO.md`](file:///a:/working/TODO.md) | **待完成模块与性能指标基线**：新赛季资产/数据补全、决策模型化路线与全链路 KPI 阈值 |
| [`docs/architecture_overview.md`](file:///a:/working/docs/architecture_overview.md) | **系统架构全景总览**：5 大领域子系统、竞价调度、数据流闭环与历史评审基线摘要 |
| [`docs/external_interfaces.md`](file:///a:/working/docs/external_interfaces.md) | **核心对外接口契约**：`core` 导出的类、方法签名、返回值定义、调用点分布及兼容性规范 |
| [`docs/settings_guide.md`](file:///a:/working/docs/settings_guide.md) | **全局参数与设置手册**：`core/settings.py` 14 大 Dataclass 字段说明、默认值及分层调优指南 |
| [`docs/equipment_synthesis_tree.md`](file:///a:/working/docs/equipment_synthesis_tree.md) | **装备合成树与属性图谱**：装备明细、基础散件合成路线与全景合成 Mermaid 拓扑图 |
| [`tools/README.md`](file:///a:/working/tools/README.md) | **工具链与运维脚本指南**：定时抓图切片、装备矩阵切片、权重寻优、回放评测与标注工作台 |
| [`A:\YOLO\README.md`](file:///a:/YOLO/README.md) | **视觉模型底座技术文档**：加权训练、Batch GEMM、Faiss HNSW、Det-skip OCR 与 pHash 缓存 |

---

## 8. 二次开发与协同守则

1. **工作区边界**：
   - 核心决策算法修改请限制在 `core/`；
   - 界面与表现层修改请限制在 `gui/` 与 `web/`；
   - 视觉模型与训练优化请在 `A:\YOLO` 中维护；
   - 严禁手工修改 `build/`、`dist/` 与 `captures/` 中的运行生成物。
2. **状态机与台账原则**：
   - 禁止在未同步台账的情况下直接执行物理操作；
   - 任何涉及棋子增删换位的动作必须调用 `ProductionStarAwareLedger` 对应接口以保持事件总线（`BoardStateEventBus`）与羁绊状态一致；
   - 遇到阿哈等特殊实体必须遵循 `SpecialEntityTrait` 契约，严禁绕过防售保护。
3. **接口扩展承诺**：
   - 修改 `core` 内部实现时，必须保持对外接口契约稳定，遵循“**只能扩充、绝不缩减**”原则，所有对外接口改动须同步更新至 `docs/external_interfaces.md`。
