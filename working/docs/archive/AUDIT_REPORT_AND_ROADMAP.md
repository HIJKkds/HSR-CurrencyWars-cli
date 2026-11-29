> [!NOTE] 历史归档声明（2026-11-29）
>
> 本文档已归档至 `working/docs/archive/`，仅作历史快照参考，不再维护更新。当前权威规范与设计对齐请以 [`docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md`](../../../docs/DESIGN_PHILOSOPHY_AND_ALIGNMENT.md) 为准。
# CurrencyWar (货币战争) Season 2「入画奇航」全链路审计与可落地规划报告

> **审计范围**：`A:\working`（主工程）、`A:\YOLO`（YOLO / DeepMetric / RapidOCR 视觉子工程与 `.venv`）、`A:\label`（Label Studio 标注与样本数据）  
> **交付状态**：全链路 9 维审计已完成；工程侧 **R3 阻断修复与扩展口脚手架（E1–E3）** 已全部落地并通过全量回归验证（`284 passed, 32 subtests passed`，`--validate-season` `Errors: 0`）。配套用户填表模板见同目录 `USER_FILL_TEMPLATES.md`。

---

## 第一部分：9 大核心维度全链路审计现状（含文件与符号依据）

### 1. 代码完成度（Code Completeness）
- **整体评价**：核心引擎架构完整（基础设施、感知、赛季数据、决策、状态机、桌面 PyQt6 GUI 与 Web 面板均有清晰分层），自动化测试基线扎实。审计阶段暴露的跨模块接线断裂、GUI 损坏导入与遗留 Season 1 工具路径已在本次 R3 修复中集中清理。
- **关键核查依据**：
  - 主入口 `A:\working\main.py`、`A:\working\gui_app.py`（自动使用 `A:\YOLO\.venv\Scripts\python.exe`）、`A:\working\web\server.py` 均可定位；`main.py:76` 已由“YOLO 10分类定位权重”修正为“YOLO 15分类定位权重”。
  - `core/decision/board_ledger.py:957` 与 `core/decision/equipment_engine.py:660` 存在 `# TODO(视觉配装匹配预留)`（英雄身上已装备道具目前依赖拖拽记忆而非实时视觉配对）。
  - `core/decision/production_board_ledger.py` 与 `core/decision/dag_pipeline.py` 目前为预留/测试组件，未接入主循环。
  - GUI 损坏导入与 HTML 路径（`gui/ipc_console.py`、`gui/ipc_panels.py`）已在本次 R3 中修复。

### 2. 功能完整度（Functional Completeness）
- **整体评价**：Season 2「入画奇航」基础静态表（61 角色、29 羁绊、189 装备、55 合成配方）与 13 个状态机节点框架已就绪，本次 R3 已打通“视觉感知 → `GLOBAL_MATCH_STATE` → `MatchSessionStore` → `CurrencyWarPolicyEngine` → 状态节点 → GUI 状态/血量监控”的端到端运行闭环。
- **关键核查依据**：
  - `GLOBAL_MATCH_STATE.resolve_and_set_partner_from_text()` / `update_from_perception()` 已接入运行器与仲裁器生命周期。
  - `MatchSessionStore.compute_runtime_modifiers()` 与 `CurrencyWarPolicyEngine.apply_runtime_modifiers()` 已接入决策循环，并与 `SpecialOverrideRegistry` 联动。
  - `DynamicSynergyEngine.evaluate_board()` 已接入 `BoardLedger.empowered_synergy_roles`（巡海游侠临时羁绊生效）。
  - `gui/backend_bridge.py` 已兼容 `CurrencyWarGameRunner` 的字典状态包，并从 `GLOBAL_MATCH_STATE.hp` 读取真实生命值。

### 3. 感知 / 图像识别链路（Perception / Image Recognition Pipeline）
- **整体评价**：`A:\YOLO` 已通过 Colab 训练出 15 分类 `yolo11s` 检测模型（`imgsz=1280`，mAP50=`0.98784`），RapidOCR PP-OCRv4 ONNX 与 DeepMetric 推理封装完备。本次 R3 已补齐 `yolo_imgsz=1280` 配置、15 分类 OCR（`num_hp`/`num_stage`/`slot_partner`/`slot_special_shop`）及可视化调色板；遗留的环境项为 ONNXRuntime CUDA DLL 冲突与 DeepMetric Backbone 统一。
- **关键核查依据**：
  - `A:\YOLO\runs\my_model\weights\best.pt`（19.26 MB）与 `best.onnx`（38.28 MB）均为 **15 分类**（`0..14`：`btn_battle`..`slot_special_shop`）。
  - `core/settings.py` 与 `core/perception/recognizer.py` 已支持 `yolo_imgsz=1280` 及 `num_hp`/`num_stage`/`slot_partner`/`slot_special_shop` OCR；`core/perception/visualizer.py` 已补全 `10..14` 调色板。
  - **待环境维护项**：`A:\YOLO\.venv` 同时安装了 `onnxruntime==1.29.0` 与 `onnxruntime-gpu==1.30.0`，运行时触发 `cublasLt64_13.dll missing (Error 126)`（因本机 `torch==2.6.0+cu124` 为 CUDA 12.4，ORT 1.30 依赖 CUDA 13），当前自动回退 CPU；另需在补齐 Season 2 图库后统一 `manifest.json` (`dinov2`) 与 `DeepMetricSettings.backbone` (`mobilenet_v3`)。

### 4. 模板库（Template Library）
- **整体评价**：**实机可运行的最大阻断项**。Season 2 活跃模板库中目前仅有 90 张未命名的 `snapshot_*` 原始切片，命名角色/装备/空槽模板覆盖率均为 0%。
- **关键核查依据**：
  - `A:\YOLO\deep_metric\gallery\` 当前 90 张切片：`characters/`（35 张）、`characters_low/`（22 张）、`items/`（33 张），均为 `snapshot_20261117_*` 未命名文件；缺少 `empty` 空槽负样本。
  - `A:\working\captures\snapshots\crops\` 已预切出 **3,329 张候选切片**（`slot_bench`: 1,347、`slot_front`: 1,478、`slot_shop`: 504）可供用户快速挑选命名。
  - `data\character_alias.json` 覆盖 61/61 角色，但仅覆盖 69/189 装备。
  - `tools/season_harvester.py` 已在本次 R3 修复：按槽位类别分目录（`slot_shop -> characters`，`slot_front/bench -> characters_low`）、默认输出至 `get_gallery_dir()`、命名为 `<name>_v<idx>.png`（完全匹配 `get_canonical_label()`）。

### 5. 数据闭环（Data Loop）
- **整体评价**：三工作区间存在版本断层（`A:\working\captures\snapshots\` 为 Season 2 15 类数据，`A:\label\mydata\` 与 `A:\YOLO\my_dataset\` 仍为 Season 1 10 类数据）。本次 R3 已补齐转换导出脚本与离线诊断工具的 Unicode/默认路径问题。
- **关键核查依据**：
  - 15 分类真值训练集（705 图 / 7,089 框）当前存放在 `A:\YOLO\cloud_package_yolo11s_15cls_v2\my_dataset.zip`，需解压同步到 `A:\YOLO\my_dataset\`。
  - 新增 `A:\working\scripts\export_label_studio_to_yolo15.py`，支持直接将 Label Studio JSON 导出为标准 15 类 YOLO 数据集与 `data.yaml`。
  - `tools/crop_snapshots_slots.py` 已支持 `imgsz=1280` 与 `slot_partner`/`slot_special_shop`；`tools/debug/{diagnose_frames,diagnose_state_machine,replay_dataset_benchmark}.py` 已改为 Unicode 安全读取并自动回退扫描 `captures/snapshots`。

### 6. 状态机覆盖（State Machine Coverage）
- **整体评价**：13 个 `StateID` 已完整覆盖，本次 R3 已补齐 `LOBBY` 评分分支、`runner.py` 15 类 `has_interactive_ui`、`DialogueStateNode` `PartnerRecord` 类型修复与 `num_stage` OCR 接入；剩余为各新状态节点的策略权重数据填充（U3–U4）。
- **关键核查依据**：
  - `stage_schedule.json`、`protagonist_halo_weights.json`、`special_multi_select_weights.json` 当前为空桩，`dreamweave_weights.json` 为全 `80.0` 占位值，待用户填入真实 Season 2 权重即可直接生效。

### 7. 特殊伙伴 / 环境扩展口（Special Partner & Environment Extension Hooks）
- **整体评价**：**本次 R3 已彻底补齐**。系统现已具备“声明式 YAML 规则 + Python Hook 回调 + 静态数值算子”三层扩展体系，支持零代码或轻量代码覆盖任意特殊伙伴与特殊投资环境的行为逻辑。
- **关键核查依据**：
  - 新增 `core/decision/special_overrides.py`（`SpecialOverrideRegistry`、`OverrideContext`、`OverridePatch`、`register_partner_hook`、`register_environment_hook`）与 `data/special_overrides.yaml`。
  - 已接入 `currency_war_policy.py`、`economy_willingness.py`、`shop_node.py`、`combat_node.py`、`protagonist_node.py`、`special_multi_select_node.py`、`dialogue_node.py` 及 `season/manager.py`（暴露 `bond_special_interactions`）。

### 8. 实机联调（Live Machine Integration）
- **整体评价**：底层 WGC/BitBlt 抓屏、Per-Monitor DPI、16:9 坐标变换与 `SendInput` 拟人化点击已完备；PyQt6 控制台热键（F8 暂停 / Shift+Esc 急停 / F9 抓拍）与系统托盘已在本次 R3 修复导入与主线程调度。
- **关键注意事项**：
  - `CurrencyWarConsole.exe` 清单默认为 `asInvoker`，若 `StarRail.exe` 以管理员权限运行，需右键“以管理员身份运行”或通过 `start_gui.bat` 提权以避免 UIPI 拦截鼠标注入。

### 9. 打包部署（Packaging & Deployment）
- **整体评价**：`A:\working\CurrencyWarConsole.exe`（8,704 字节）为面向本机 `A:\YOLO\.venv` 的轻量无黑框启动器，本机开箱即用；如需跨机器分发独立便携版，需后续补齐 `requirements.txt`、`sys._MEIPASS` 路径解析及 PyInstaller `.spec`。

---

## 第二部分：可落地步骤清单（用户人工填充 vs 工程侧补齐/联调）

### A. 用户人工数据 / 策略填充部分（详细模板见 `docs/USER_FILL_TEMPLATES.md`）

| 步骤 | 任务名称 | 前置依赖 | 目标文件 / 目录 | 完成标准 |
|---|---|---|---|---|
| **U1** | **补全 Season 2 模板库（最关键阻断项）** | 无（工具已修复） | `A:\YOLO\deep_metric\gallery\{characters,characters_low,items}\`、`character_alias.json` | 移出 90 张未命名 `snapshot_*`；补齐 61 角色高/低清图、常用装备图与 `empty_v1.png`；补全装备别名；`main.py --validate-season` 通过且无冲突。 |
| **U2** | **补全 Season 2 图像标注与训练集回流** | 无（导出脚本已就绪） | `A:\label\`、`A:\working\captures\snapshots\` | 在 Label Studio 补标薄弱类与新状态界面，用 `scripts/export_label_studio_to_yolo15.py` 导出 15 类 YOLO 数据集。 |
| **U3** | **填充奇遇伙伴变体与关卡阶段表** | 无 | `data/partner_variants.json`、`data/stage_schedule.json`、`assets/seasons/season_2/season_rules.yaml` | 填入 Season 2 奇遇伙伴变体 `effect_keywords`、`supply_stages`/`boss_stages`/`encounter_stages` 及 `partners`。 |
| **U4** | **填充主角光环 / 特殊多选 / 织梦权重** | 无 | `data/protagonist_halo_weights.json`、`data/special_multi_select_weights.json`、`data/dreamweave_weights.json` | 填入光环 T 级/权重/适配角色、列车商店定价与权重、织梦单角色差异化权重。 |
| **U5** | **精调角色、羁绊、装备、投资权重与账号练度** | 无 | `data/{characters,bonds,equipment_weights,investment_*_weights,user_account_profile}.json` | 补全 `equipment_weights.json`、调优环境/策略权重（可用 `docs/*_tuner.html`）、填入个人账号角色星魂/专武练度。 |
| **U6** | **编写特殊伙伴 / 特殊环境替代逻辑** | 无（扩展口已就绪） | `data/special_overrides.yaml`、`data/runtime_modifiers_stub.yaml`（可选 Python Hook） | 为特殊机制伙伴与投资环境编写声明式覆盖规则或注册 Python Hook。 |

### B. 工程侧补齐 / 联调部分

| 步骤 | 任务名称 | 状态 | 目标文件 / 模块 | 完成标准 / 结果 |
|---|---|---|---|---|
| **E1** | 15 分类感知、OCR 补齐与 `GLOBAL_MATCH_STATE` 生命周期接线 | **✅ 已完成 (本次 R3)** | `core/settings.py`, `core/perception/{recognizer,visualizer}.py`, `core/state_machine/*` | `yolo_imgsz=1280` 配置化；15 类 OCR 与调色板补齐；`slot_partner` 自动解析与 `DialogueStateNode` 修复；M1 单元测试全绿。 |
| **E2** | 运行时策略修正接线与特殊伙伴/环境替代逻辑扩展口 | **✅ 已完成 (本次 R3)** | `core/decision/special_overrides.py`, `data/special_overrides.yaml`, `currency_war_policy.py`, `dynamic_synergy_engine.py`, `season/manager.py` | 声明式 YAML + Python Hook 扩展口落地并接入全决策/状态机链路；巡海游侠临时羁绊生效。 |
| **E3** | PyQt6 GUI 修复与数据闭环/采集工具对齐 | **✅ 已完成 (本次 R3)** | `gui/{ipc_console,backend_bridge,ipc_panels}.py`, `main.py`, `tools/{season_harvester,crop_snapshots_slots}.py`, `tools/debug/*.py`, `scripts/export_label_studio_to_yolo15.py` | 热键/托盘导入与主线程回调修复；GUI 状态/血量同步；HTML 调参器指向 `docs/`；采集器与调试脚本修复；新增 15 类导出脚本。 |
| **E4** | 清理 `A:\YOLO\.venv` ORT-GPU CUDA 冲突与同步 `my_dataset` | ⏳ 待环境维护 | `A:\YOLO\.venv`, `A:\YOLO\my_dataset\` | 卸载 CUDA 13 版 `onnxruntime-gpu==1.30.0`（或换 CUDA 12 版）；解压 `my_dataset.zip` 同步 15 类本地训练集。 |
| **E5** | 统一 DeepMetric Backbone 并执行离线基准回放 | ⏳ 待 U1 完成后 | `core/settings.py`, `manifest.json`, `tools/debug/replay_dataset_benchmark.py` | 使用真实 Season 2 模板库实测 `dinov2` vs `mobilenet_v3` 准确率与延迟并统一配置。 |
| **E6** | `StarRail.exe` 实机联调与 bad-case 闭环验证 | ⏳ 待 U1/U3/U4 后 | 实机环境 + `CurrencyWarConsole.exe` / `start_gui.bat` | 同权限验证抓屏、鼠标点击、热键急停与各新状态节点实机表现。 |
| **E7** | 统一依赖清单与跨机独立 exe 打包（按需） | ⏳ 按需后续 | `requirements.txt`, `tests/slow/test_gui_build.py`, PyInstaller `.spec` | 如需跨机分发再补充 `sys._MEIPASS` 资源定位与完整打包配置。 |

---

## 第三部分：本次 R3 工程侧实际变更清单与最终回归验证

### 1. 本次 R3 新增与修改文件汇总
- **新增核心与配置模块**：
  - `core/decision/special_overrides.py`（特殊伙伴 / 环境 / 策略替代逻辑注册中心与执行器）
  - `data/special_overrides.yaml`（用户声明式替代规则表与完整示例）
  - `scripts/export_label_studio_to_yolo15.py`（Label Studio JSON → YOLO 15 类数据集导出工具）
  - `docs/AUDIT_REPORT_AND_ROADMAP.md`（本报告）
  - `docs/USER_FILL_TEMPLATES.md`（用户人工填表模板指南）
  - `tests/unit/test_m1_perception.py`、`tests/unit/test_m1_state_lifecycle.py`、`tests/unit/test_m1_decision_and_overrides.py`、`tests/unit/test_m2_gui_and_tooling.py`
- **修改核心与感知模块**：
  - `core/settings.py`、`core/perception/recognizer.py`、`core/perception/visualizer.py`
  - `core/decision/currency_war_policy.py`、`core/decision/economy_willingness.py`、`core/decision/dynamic_synergy_engine.py`、`core/decision/board_ledger.py`
  - `core/season/manager.py`
  - `core/state_machine/{match_state,session_store,runner,arbiter,scorer}.py`
  - `core/state_machine/nodes/{combat_node,dialogue_node,protagonist_node,shared_helpers,shop_node,special_multi_select_node}.py`
- **修改 GUI 与工具模块**：
  - `gui/ipc_console.py`、`gui/backend_bridge.py`、`gui/ipc_panels.py`、`main.py`
  - `tools/season_harvester.py`、`tools/crop_snapshots_slots.py`
  - `tools/debug/{diagnose_frames,diagnose_state_machine,replay_dataset_benchmark}.py`

### 2. 最终自动化测试与静态校验结果
- **全量回归测试**（`$env:QT_QPA_PLATFORM="offscreen"; & "A:\YOLO\.venv\Scripts\python.exe" -m pytest tests/unit/ tests/integration/ tests/gui/ tests/test_adversarial_m4_challenger.py tests/test_optimization_proposals_full.py -q`）：
  - 结果：**`284 passed, 32 subtests passed`**（0 failed，较原有 `253 passed, 32 subtests passed` 基线净增 **31 项**新增单元测试，全部通过）。
- **赛季资产静态校验**（`& "A:\YOLO\.venv\Scripts\python.exe" main.py --validate-season`）：
  - 结果：**`[通过]`（致命错误 Errors: 0 项）**；61 角色、29 羁绊、189 装备、55 配方全部校验通过（当前 5 项 Warning 均来自旧未命名 `snapshot_*` 模板冲突，完成 U1 后自动消除）。
