# `A:\working\tools` 工具链与运维脚本指南

本目录汇集《崩坏：星穹铁道》「货币战争：入画奇航」项目的**数据采集切片、资产图谱构建、参数调优工作台、状态机诊断与基准回放**等辅助工具脚本。

> **运行环境**：Windows 10/11 x64 | 统一使用 `A:\YOLO\.venv\Scripts\python.exe` 执行（或在 `A:\working` 根目录以 `python -m tools.<子模块>` 方式调用）。

---

## 1. 目录结构总览

```text
A:\working\tools\
├── README.md                              # 本工具链文档
├── __init__.py                            # tools 子包导出说明
├── auto_capture_and_crop.py               # 游戏窗口定时自动截图 (10s) 与槽位实时切片工具
├── crawler.py                             # 米游社 SR WIKI 货币战争图鉴 / nanoka.cc 爬虫与数据同步工具
├── crop_snapshots_slots.py                # 快照截图槽位自动切片工具 (slot_shop / slot_front / slot_bench / slot_item)
├── season_harvester.py                    # 赛季图库自动采集 (OCR 归档) 与余弦冲突静态校验器
│
├── builders/                              # 【资产与离线特征构建工具】
│   ├── crop_equipment_matrix.py           # 12x12 装备合成矩阵图精准切片 (79 个装备/散件/星徽)
│   ├── export_equipment_tree.py           # 导出结构化装备合成树 JSON 与 Markdown 文档
│   ├── extract_sample_features.py         # 样本集多模态感知特征批处理提取与缓存器
│   └── render_state_visual_diagrams.py    # 状态机 UI 特征示意图批量渲染工具 (输出至 docs/state_diagrams)
│
├── debug/                                 # 【诊断、权重寻优与回放测试工具】
│   ├── clean_captures.py                  # captures 目录冗余清理、历史归档与角色切片整理
│   ├── diagnose_frames.py                 # 实机画面帧状态机流转快速诊断
│   ├── diagnose_state_machine.py          # 状态机多模态逐样本可解释性证据链诊断
│   ├── optimize_state_weights.py          # 多模态状态打分器权重 (w_yolo/w_ocr/w_layout) 网格寻优
│   └── replay_dataset_benchmark.py        # 历史对局原图端到端全链路回放基准评测 (P50/P90/P99 延迟)
│
├── tuners/                                # 【可视化调参与标注前端工作台】
│   ├── build_alias_tuner_html.py          # 生成离线单文件缩写中文名标注工作台 HTML
│   ├── run_alias_tuner.py                 # 缩写中文名标注本地 HTTP 服务 (端口 8765，双向写盘)
│   ├── generate_environment_tuner.py      # 生成投资环境权重与 T 度分级交互式 HTML 看板
│   └── generate_strategy_tuner.py         # 生成投资策略权重与 T 度分级交互式 HTML 看板
│
└── raw_sources/                           # 【原始数据表格源文件】
    ├── character_bonds.xlsx               # 角色与羁绊原始数据表
    └── equipment_details.xlsx             # 装备合成与属性明细原始数据表
```

---

## 2. 核心工具详解与 CLI 用法

### 2.1 顶层采集与切片工具

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`auto_capture_and_crop.py`](file:///a:/working/tools/auto_capture_and_crop.py) | 基于 `get_shared_capture()` 每隔指定时间（默认 10s）自动对游戏窗口截图存盘至 `captures/snapshots`，同时实时切出 `slot_bench`、`slot_shop`、`slot_front` 放入对应文件夹。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/auto_capture_and_crop.py` |
| [`crop_snapshots_slots.py`](file:///a:/working/tools/crop_snapshots_slots.py) | 扫描指定目录下截图，优先读取同名 YOLO `.txt` 标注，无标注时自动调用 YOLO 模型裁剪出 `slot_shop`、`slot_front`、`slot_bench`、`slot_item` 区域，支持内容去重与类别/置信度/设备参数。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/crop_snapshots_slots.py --input-dir captures/snapshots --output-dir captures/snapshots/crops --dedup` |
| [`season_harvester.py`](file:///a:/working/tools/season_harvester.py) | **赛季图库采集与校验器**：`harvest` 模式从视频/截图流式抽取槽位并通过 RapidOCR 自动命名归档；`validate` 模式校验模板齐备性、配方闭合度及特征余弦冲突矩阵。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/season_harvester.py --mode validate`<br>`& "A:\YOLO\.venv\Scripts\python.exe" tools/season_harvester.py --mode harvest --source captures/snapshots` |
| [`crawler.py`](file:///a:/working/tools/crawler.py) | **米游社 SR WIKI / nanoka 图鉴爬虫与同步器**：自动抓取货币战争图鉴（`238` 投资策略、`239` 投资环境、`240` 羁绊）至 `data/sr_wiki_*.json`，支持 `--sync-existing` 合并更新项目权重表、羁绊表与档位表。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/crawler.py --miyoushe-children 238 239 240 --sync-existing` |

**`crop_snapshots_slots.py` 支持参数**：
- `--input-dir`：输入图片目录（默认 `A:\working\captures\snapshots`）
- `--output-dir`：切片输出目录（默认 `A:\working\captures\snapshots\crops`）
- `--labels-dir`：可选外部 YOLO `.txt` 标签目录
- `--weights`：自定义 YOLO 权重路径（默认生产权重）
- `--conf` / `--iou`：检测置信度阈值（默认 `0.25`）与 NMS IoU 阈值（默认 `0.45`）
- `--dedup`：开启内容哈希去重，跳过完全重复的切片
- `--device`：指定推理设备（如 `cpu`、`cuda:0`）
- `--classes`：指定要切片的类别（默认全选：`slot_shop slot_front slot_bench slot_item`）

---

### 2.2 `builders/` —— 资产构建与特征提取

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`crop_equipment_matrix.py`](file:///a:/working/tools/builders/crop_equipment_matrix.py) | 基于 12×12 下三角矩阵结构对装备合成总表大图进行几何网格精准切片，自动归档为 `base/`（基础散件）、`synthetic/`（二合一成装）、`emblems/`（转职星徽）及 `gallery/`。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/builders/crop_equipment_matrix.py` |
| [`export_equipment_tree.py`](file:///a:/working/tools/builders/export_equipment_tree.py) | 从 `data/equipment.json` 提取全量装备配方，生成完整合成树与反查表，输出至 `data/equipment_synthesis_tree.json` 与 `docs/equipment_synthesis_tree.md`。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/builders/export_equipment_tree.py` |
| [`extract_sample_features.py`](file:///a:/working/tools/builders/extract_sample_features.py) | 批量遍历实机样本目录，调用 `LiveGameRecognizer` 提取 YOLO 类别统计、OCR 词条及布局特征并自动赋予标签，导出至 `captures/sample_features_cache.json` 供权重寻优使用。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/builders/extract_sample_features.py --max-samples 500` |
| [`render_state_visual_diagrams.py`](file:///a:/working/tools/builders/render_state_visual_diagrams.py) | 使用 Pillow 绘制各状态节点（1280×720）UI 特征与布局示意图，批量保存至 `docs/state_diagrams/`。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/builders/render_state_visual_diagrams.py` |

---

### 2.3 `debug/` —— 诊断、调优与基准回放

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`diagnose_frames.py`](file:///a:/working/tools/debug/diagnose_frames.py) | 快速对指定截图（或默认 `captures/history` / `test_samples`）执行单帧识别、状态仲裁与 `dry_run` 决策推演。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/debug/diagnose_frames.py captures/test_samples/sample.png` |
| [`diagnose_state_machine.py`](file:///a:/working/tools/debug/diagnose_state_machine.py) | 输出多模态置信度证据链详表（`w_yolo`、`w_ocr`、`w_layout`、排他罚分与归一化权重），支持加载自定义 `optimal_weights.json`。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/debug/diagnose_state_machine.py --image captures/history/raw.png` |
| [`optimize_state_weights.py`](file:///a:/working/tools/debug/optimize_state_weights.py) | 读取 `sample_features_cache.json`，在保持纯视觉状态 `w_ocr = 0.0` 约束下对状态打分权重执行网格搜索，导出最优权重配置文件。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/debug/optimize_state_weights.py --cache-path captures/sample_features_cache.json` |
| [`replay_dataset_benchmark.py`](file:///a:/working/tools/debug/replay_dataset_benchmark.py) | 对 `captures/history` 下的历史原图批量回放，评测 YOLO + DeepMetric + RapidOCR + 状态机端到端准确率与 P50/P90/P99 耗时分布。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/debug/replay_dataset_benchmark.py` |
| [`clean_captures.py`](file:///a:/working/tools/debug/clean_captures.py) | 整理 `captures/` 目录：聚合角色切片至 `role_crops/`，带时间戳归档原图至 `history/`，清理冗余临时会话目录释放磁盘空间。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/debug/clean_captures.py` |

---

### 2.4 `tuners/` —— 可视化标注与调参工作台

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`build_alias_tuner_html.py`](file:///a:/working/tools/tuners/build_alias_tuner_html.py) | 扫描 `A:\YOLO\deep_metric\gallery` 下图库切片并内联为 Base64，结合官方名词自动补全生成脱机可用的缩写中文名标注 HTML 页面。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/tuners/build_alias_tuner_html.py` |
| [`run_alias_tuner.py`](file:///a:/working/tools/tuners/run_alias_tuner.py) | 启动本地 HTTP 服务（默认端口 `8765`），提供 `/api/get_aliases` 与 `/api/save_aliases` 接口将标注结果实时原子写入别名字典；也可直接双击根目录 [`start_alias_tuner.bat`](file:///a:/working/start_alias_tuner.bat) 启动。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/tuners/run_alias_tuner.py` |
| [`generate_environment_tuner.py`](file:///a:/working/tools/tuners/generate_environment_tuner.py) | 读取 `data/sr_wiki_investment_environments.json`，生成支持品质切换、T0~T4 分级、分类筛选与 JSON 导出的投资环境调参 HTML。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/tuners/generate_environment_tuner.py` |
| [`generate_strategy_tuner.py`](file:///a:/working/tools/tuners/generate_strategy_tuner.py) | 读取 `data/sr_wiki_investment_strategies.json`，生成支持可编辑权重表格、T 度看板视图与 JSON 导出的投资策略调参 HTML。 | `& "A:\YOLO\.venv\Scripts\python.exe" tools/tuners/generate_strategy_tuner.py` |

---

## 3. 开发与使用规范

1. **导入副作用约束**：所有 `tools/` 下的脚本均应保持模块导入零副作用（主逻辑置于 `main()` 或 `if __name__ == "__main__":` 下，参考单元测试 `test_tools_import_cleanliness`）。
2. **Unicode 路径安全**：涉及图像读取或写入的工具统一使用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode(...).tofile(...)`，避免 Windows 中文路径报错。
3. **公共入口**：状态机诊断与赛季验证也已集成至根目录 [`main.py`](file:///a:/working/main.py)（`--validate-season`、`--diagnose <image>`），可直接通过主入口调用。
