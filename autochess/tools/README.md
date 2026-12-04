# `autochess/tools` 工具链与运维脚本指南

本目录汇集《崩坏：星穹铁道》「货币战争：入画奇航」项目的**数据采集切片、资产图谱构建、数据集标注导出、模型训练蒸馏、参数调优工作台、状态机诊断与基准回放**等辅助工具脚本。

> **运行环境**：Windows 10/11 x64 | 在 `autochess/` 目录下统一使用 `..\YOLO\.venv\Scripts\python.exe` 执行（或以 `python -m tools.<子模块>` 方式调用）。

---

## 1. 目录结构总览

```text
autochess/tools/
├── README.md                              # 本工具链文档
├── __init__.py                            # tools 子包导出说明
├── _common.py                             # 共享基建：路径/日志/JSON/HTTP 重试/HTML/图像切片去重/HTML 外壳
│
├── 【采集、切片与图鉴/攻略爬取】
├── auto_capture_and_crop.py               # 游戏窗口定时自动截图 (10s) 与槽位实时切片工具
├── capture_interval.py                    # 轻量级定时截取游戏窗口原图工具 (默认 3s/帧)
├── crop_snapshots_slots.py                # 快照截图槽位自动切片工具 (slot_shop/front/bench/item)
├── crop_and_dedup_slots.py                # 15 分类 YOLO 槽位切片与多模式智能视觉去重工具
├── season_harvester.py                    # 赛季图库自动采集 (OCR 归档) 与余弦冲突静态校验器
├── record_live_match.py                   # 实战被动只读观察记录脚本 (录制决策/战果/弹窗 JSONL)
├── parse_settlement_screenshots.py        # 结算界面截图批量解析器 (阵容/星级/装备/首领/词缀)
├── harvest_protagonist_halo_codex.py      # 游戏内《主角光环图鉴》适配角色自动采集与回写脚本
├── crawler.py                             # 米游社 SR WIKI 货币战争图鉴 / nanoka.cc 爬虫与同步工具
├── miyoushe_guide_harvester.py            # 米游社货币战争攻略贴礼貌限流采集与离线导入工具
├── currency_wars_showcase_harvester.py    # 官方货币战争专题展示页无损 JSON 采集与 HAR 导入工具
│
├── 【模板合成、模型训练与数据清洗】
├── build_star_templates.py                # 从 1/2 星参考图合成 1~4 星透明 RGBA 模板
├── distill_metric_mobilenetv3.py          # DINOv2-Small -> MobileNetV3-Small 知识蒸馏脚本
├── colab_train_lineup_model.py            # 通过 Google Colab CLI 调用云端 GPU 训练阵容排序模型
├── apply_cleaned_opening_conditions.py    # 依据清洗草稿与别名词表确定性回填官方攻略开局条件
│
├── builders/                              # 【资产、图鉴与离线特征构建工具】
│   ├── build_skin_templates.py            # 角色皮肤半身立绘精配准与差分抠像模板生成器
│   ├── consolidate_equipment_codex.py     # 实机装备图鉴整合进项目 SSOT 数据集
│   ├── crawl_bwiki_competitors.py         # 抓取 BWIKI「竞争对手一览」生成 Boss 与词条 JSON
│   ├── crawl_sr_wiki_equipment_8195.py    # 抓取米游社《货币战争·入画奇航》(8195) 全量装备数据
│   ├── crop_equipment_matrix.py           # 12x12 装备合成矩阵图精准切片 (基础散件/成装/星徽)
│   ├── deploy_codex_item_gallery.py       # 将装备图鉴图标按拼音首字母部署至 DINOv2 模板库
│   ├── export_equipment_tree.py           # 导出结构化装备合成树 JSON 与 Markdown 文档
│   ├── extract_sample_features.py         # 样本集多模态感知特征批处理提取与缓存器
│   ├── harvest_codex_equipment.py         # 被动监听游戏内「装备图鉴」右侧详情框采集解析工具
│   └── render_state_visual_diagrams.py    # 状态机 UI 特征示意图批量渲染工具 (docs/state_diagrams)
│
├── dataset/                               # 【数据集标注与 YOLO 导出工具】
│   ├── annotate_snapshots_for_label_studio.py  # 用生产 YOLO 权重预标注截图并导出 Label Studio 任务
│   └── export_label_studio_to_yolo15.py        # Label Studio JSON -> YOLO 15 分类数据集导出工具
│
├── debug/                                 # 【诊断、权重寻优与回放测试工具】
│   ├── clean_captures.py                  # captures 目录冗余清理、历史归档与角色切片整理
│   ├── diagnose_frames.py                 # 实机画面帧状态机流转快速诊断
│   ├── diagnose_state_machine.py          # 状态机多模态逐样本可解释性证据链诊断
│   ├── optimize_state_weights.py          # 多模态状态打分器权重 (w_yolo/w_ocr/w_layout) 网格寻优
│   └── replay_dataset_benchmark.py        # 历史对局原图端到端全链路回放基准评测 (P50/P90/P99)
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

### 2.1 顶层采集、切片与图鉴/攻略爬虫

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`auto_capture_and_crop.py`](auto_capture_and_crop.py) | 基于 `get_shared_capture()` 定时截取游戏窗口存盘至 `captures/snapshots`，同时切出 `slot_bench`/`slot_shop`/`slot_front`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/auto_capture_and_crop.py` |
| [`capture_interval.py`](capture_interval.py) | 轻量级定时截取游戏窗口原图（默认 3s/帧，零推理开销），支持 `stop.flag` 优雅停止。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/capture_interval.py --interval 3.0` |
| [`crop_snapshots_slots.py`](crop_snapshots_slots.py) | 扫描截图目录，优先读取同名 YOLO `.txt` 标注，无标注时调用 YOLO 模型裁剪槽位并支持去重。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/crop_snapshots_slots.py --input-dir captures/snapshots --output-dir captures/snapshots/crops --dedup` |
| [`crop_and_dedup_slots.py`](crop_and_dedup_slots.py) | 15 分类 YOLO 槽位切片与视觉去重（支持 `perceptual`/`metric`/`exact` 模式及视频抽帧）。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/crop_and_dedup_slots.py --classes partner slot_item` |
| [`season_harvester.py`](season_harvester.py) | **赛季图库采集与校验器**：`harvest` 流式抽取槽位并 OCR 归档；`validate` 校验模板、配方与余弦冲突矩阵。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/season_harvester.py --mode validate`<br>`& "..\YOLO\.venv\Scripts\python.exe" tools/season_harvester.py --mode harvest --source captures/snapshots` |
| [`record_live_match.py`](record_live_match.py) | 实战被动只读观察记录脚本（零键鼠注入），实时追踪买卖、站位、战果与弹窗并落盘 JSONL。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/record_live_match.py --interval 0.8` |
| [`parse_settlement_screenshots.py`](parse_settlement_screenshots.py) | 批量解析 16:9 结算截图（胜负、评级、词缀、首领、阵容、星级、站位与装备）导出 JSONL。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/parse_settlement_screenshots.py captures/settlements` |
| [`harvest_protagonist_halo_codex.py`](harvest_protagonist_halo_codex.py) | 在《主角光环图鉴》自动翻页识别适配角色并回写 `data/protagonist_halo_weights.json`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/harvest_protagonist_halo_codex.py --probe-current` |
| [`crawler.py`](crawler.py) | **米游社 SR WIKI / nanoka 图鉴爬虫与同步器**：抓取策略/环境/羁绊至 `data/sr_wiki_*.json` 并同步权重表。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/crawler.py --miyoushe-children 238 239 240 --sync-existing` |
| [`miyoushe_guide_harvester.py`](miyoushe_guide_harvester.py) | 米游社货币战争攻略贴礼貌限流采集与离线批量导入，经 `GuideParser` 输出 `data/ml/curated_lineups.jsonl`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/miyoushe_guide_harvester.py --import-file data/ml/raw_guides/sample.json` |
| [`currency_wars_showcase_harvester.py`](currency_wars_showcase_harvester.py) | 官方「货币战争专题展示页」Playwright 响应监听采集、HAR 导入与离线重解析工具。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/currency_wars_showcase_harvester.py --reparse-raw` |

**`crop_snapshots_slots.py` 支持参数**：
- `--input-dir`：输入图片目录（默认 `captures/snapshots`）
- `--output-dir`：切片输出目录（默认 `captures/snapshots/crops`）
- `--labels-dir`：可选外部 YOLO `.txt` 标签目录
- `--weights`：自定义 YOLO 权重路径（默认生产权重）
- `--conf` / `--iou`：检测置信度阈值（默认 `0.25`）与 NMS IoU 阈值（默认 `0.45`）
- `--dedup`：开启内容哈希去重，跳过完全重复的切片
- `--device`：指定推理设备（如 `cpu`、`cuda:0`）
- `--classes`：指定要切片的类别（默认全选：`slot_shop slot_front slot_bench slot_item`）

---

### 2.2 模板合成、模型训练与数据清洗

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`build_star_templates.py`](build_star_templates.py) | 从实机 1/2 星参考切片过滤背景并合成 1~4 星透明 RGBA 模板（输出至 `assets/templates/stars/`）。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/build_star_templates.py` |
| [`distill_metric_mobilenetv3.py`](distill_metric_mobilenetv3.py) | 使用 DINOv2-Small 教师表征蒸馏轻量 MobileNetV3-Small（3.6MB ONNX）并保持 I/O 契约。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/distill_metric_mobilenetv3.py` |
| [`colab_train_lineup_model.py`](colab_train_lineup_model.py) | 打包最小运行快照并调用 `colab` CLI 申请云端 GPU 训练阵容排序模型，拉回 `lineup_ranker.onnx`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/colab_train_lineup_model.py --gpu T4` |
| [`apply_cleaned_opening_conditions.py`](apply_cleaned_opening_conditions.py) | 依据清洗草稿 `opening_conditions_cleaned_draft.jsonl` 确定性回填并更新 `data/ml/official_curated_lineups.jsonl`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/apply_cleaned_opening_conditions.py` |

---

### 2.3 `builders/` —— 资产构建、图鉴整理与特征提取

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`build_skin_templates.py`](builders/build_skin_templates.py) | 对官方 376×512 角色皮肤立绘做多尺度 NCC 配准与差分抠像，生成商店/低阶模板并重建特征缓存。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/build_skin_templates.py` |
| [`harvest_codex_equipment.py`](builders/harvest_codex_equipment.py) | 被动截屏监听游戏内「装备图鉴」右侧详情框，识别装备名、图标与适配角色并生成人工校对页。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/harvest_codex_equipment.py --watch` |
| [`consolidate_equipment_codex.py`](builders/consolidate_equipment_codex.py) | 将 154 件实机装备图鉴规范化并增量整合进 `equipment.json` 与 `character_equipment.json`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/consolidate_equipment_codex.py` |
| [`deploy_codex_item_gallery.py`](builders/deploy_codex_item_gallery.py) | 将装备图鉴图标按拼音首字母部署至 `../YOLO/deep_metric/gallery/items/` 并同步别名字典与缓存。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/deploy_codex_item_gallery.py` |
| [`crawl_bwiki_competitors.py`](builders/crawl_bwiki_competitors.py) | 抓取 BWIKI「竞争对手一览」页面，生成 `data/bwiki_bosses.json` 与 `data/bwiki_affixes.json`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/crawl_bwiki_competitors.py` |
| [`crawl_sr_wiki_equipment_8195.py`](builders/crawl_sr_wiki_equipment_8195.py) | 抓取米游社《货币战争·入画奇航》专题页 (8195) 全量装备数据至 `data/sr_wiki_equipment_8195.json`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/crawl_sr_wiki_equipment_8195.py` |
| [`crop_equipment_matrix.py`](builders/crop_equipment_matrix.py) | 基于 12×12 下三角矩阵结构对装备合成总表大图进行几何网格切片并按类别归档。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/crop_equipment_matrix.py` |
| [`export_equipment_tree.py`](builders/export_equipment_tree.py) | 从 `data/equipment.json` 提取全量装备配方，生成 `data/equipment_synthesis_tree.json` 与合成树文档。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/export_equipment_tree.py` |
| [`extract_sample_features.py`](builders/extract_sample_features.py) | 批量遍历实机样本目录提取 YOLO/OCR/布局特征，导出至 `captures/sample_features_cache.json` 供寻优使用。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/extract_sample_features.py --max-samples 500` |
| [`render_state_visual_diagrams.py`](builders/render_state_visual_diagrams.py) | 使用 Pillow 绘制各状态节点（1280×720）UI 特征与布局示意图，批量保存至 `docs/state_diagrams/`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/builders/render_state_visual_diagrams.py` |

---

### 2.4 `dataset/` —— 数据集标注与 YOLO 导出

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`annotate_snapshots_for_label_studio.py`](dataset/annotate_snapshots_for_label_studio.py) | 使用生产 YOLO 权重对 `captures/snapshots` 批量推理预标注，导出 Label Studio 任务 JSON 与 XML 配置。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/dataset/annotate_snapshots_for_label_studio.py` |
| [`export_label_studio_to_yolo15.py`](dataset/export_label_studio_to_yolo15.py) | 将 Label Studio 导出的 JSON 标注转换并切分为 15 分类标准 YOLO 数据集与 `data.yaml`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/dataset/export_label_studio_to_yolo15.py --input captures/label_studio/export.json --images-dir captures/snapshots --output ../YOLO/my_dataset_v15` |

---

### 2.5 `debug/` —— 诊断、调优与基准回放

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`diagnose_frames.py`](debug/diagnose_frames.py) | 快速对指定截图（或默认 `captures/history` / `test_samples`）执行单帧识别、状态仲裁与 `dry_run` 决策推演。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/debug/diagnose_frames.py captures/test_samples/sample.png` |
| [`diagnose_state_machine.py`](debug/diagnose_state_machine.py) | 输出多模态置信度证据链详表（`w_yolo`、`w_ocr`、`w_layout`、排他罚分与归一化权重），支持自定义 `optimal_weights.json`。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/debug/diagnose_state_machine.py --image captures/history/raw.png` |
| [`optimize_state_weights.py`](debug/optimize_state_weights.py) | 读取 `sample_features_cache.json`，在保持纯视觉状态 `w_ocr = 0.0` 约束下对状态打分权重执行网格搜索。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/debug/optimize_state_weights.py --cache-path captures/sample_features_cache.json` |
| [`replay_dataset_benchmark.py`](debug/replay_dataset_benchmark.py) | 对 `captures/history` 下的历史原图批量回放，评测端到端准确率与 P50/P90/P99 耗时分布。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/debug/replay_dataset_benchmark.py` |
| [`clean_captures.py`](debug/clean_captures.py) | 整理 `captures/` 目录：聚合角色切片至 `role_crops/`，带时间戳归档原图至 `history/`，清理冗余临时目录。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/debug/clean_captures.py` |

---

### 2.6 `tuners/` —— 可视化标注与调参工作台

| 脚本 | 核心功能 | 常用命令 |
| :--- | :--- | :--- |
| [`build_alias_tuner_html.py`](tuners/build_alias_tuner_html.py) | 扫描 `../YOLO/deep_metric/gallery` 下图库切片并内联为 Base64，生成脱机可用的缩写中文名标注 HTML 页面。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/tuners/build_alias_tuner_html.py` |
| [`run_alias_tuner.py`](tuners/run_alias_tuner.py) | 启动本地 HTTP 服务（默认端口 `8765`），提供 `/api/get_aliases` 与 `/api/save_aliases` 接口将标注结果实时原子写入别名字典。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/tuners/run_alias_tuner.py` |
| [`generate_environment_tuner.py`](tuners/generate_environment_tuner.py) | 读取 `data/sr_wiki_investment_environments.json`，生成支持品质切换、T0~T4 分级与 JSON 导出的投资环境调参 HTML。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/tuners/generate_environment_tuner.py` |
| [`generate_strategy_tuner.py`](tuners/generate_strategy_tuner.py) | 读取 `data/sr_wiki_investment_strategies.json`，生成支持可编辑权重表格、T 度看板视图与 JSON 导出的投资策略调参 HTML。 | `& "..\YOLO\.venv\Scripts\python.exe" tools/tuners/generate_strategy_tuner.py` |

---

## 3. 开发与使用规范

1. **导入副作用约束**：所有 `tools/` 下的脚本均应保持模块导入零副作用（主逻辑置于 `main()` 或 `if __name__ == "__main__":` 下，参考单元测试 `test_tools_import_cleanliness`）。
2. **Unicode 路径安全**：涉及图像读取或写入的工具统一使用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode(...).tofile(...)`，避免 Windows 中文路径报错。
3. **公共入口**：状态机诊断与赛季验证也已集成至根目录 [`main.py`](../main.py)（`--validate-season`、`--diagnose <image>`），可直接通过主入口调用。
