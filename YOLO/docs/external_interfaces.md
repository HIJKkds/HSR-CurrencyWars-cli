# YOLO 模块对外输出接口与参数规范 (YOLO External Interface Specification)

本文档系统梳理 `A:\YOLO` 工程向宿主项目（`A:\StarRailAutoChess\autochess` 等业务系统）输出的所有**代码级 API、模型权重产物、特征图库资产、数据流管道与运行环境接口**，为跨模块解耦、模块调用及重构提供统一的接口契约规范。

---

## 1. 架构定位与系统边界

`A:\YOLO` 是整个自动化决策系统的**视觉感知底座与特征度量中枢**。宿主项目（`A:\StarRailAutoChess\autochess`）主要通过 `sys.path.insert(0, str(get_yolo_home()))` 动态挂载该模块，形成由外向内的能力供给关系：

```mermaid
flowchart TD
    subgraph YOLO_Project ["A:\YOLO (视觉与度量底座)"]
        YOLO_M["YOLOv11 目标检测 (10分类)<br/>runs/my_model/weights/best.pt (5.5 MB)"]
        DM_E["DeepMetricEngine (度量对比检索)<br/>独立默认 DINOv2 (384维) / 宿主默认 MobileNetV3 (576维)"]
        OCR_E["RapidOCREngine (PP-OCRv4 文字识别)<br/>全图定位 / 通用数字与金币专用解析"]
        GALLERY["特征图库与元数据 (AssetGallery)<br/>characters / items / alias / npz"]
        HARVEST["SeasonHarvester (赛季自动化采集与校验)<br/>流式抽帧 harvest / 余弦冲突矩阵 validate"]
        UTILS["公共图像工具库 (utils.image_io)<br/>中文/Unicode 跨平台安全 imread/imwrite"]
        SCRIPTS["独立调试与评测套件 (scripts/debug)<br/>check_dataset / evaluate_val / debug_inference"]
        TRAIN["训练与导出管道 (training)<br/>train / incremental / weighted / export"]
        VENV["独立专用运行环境<br/>A:\YOLO\.venv\Scripts\python.exe"]
    end

    subgraph Working_Project ["A:\StarRailAutoChess\autochess (业务控制系统)"]
        SYS_CFG["core.infra.config.SystemConfig<br/>(路径探测与环境注入)"]
        PERCEPT["core.perception.recognizer.LiveGameRecognizer<br/>(全要素视觉感知门面)"]
        FSM["core.state_machine / core.infra.action<br/>(状态机决策与闭环执行)"]
        SEASON_MGR["core.season.manager.SeasonAssetManager<br/>(赛季卡牌与装备匹配)"]
    end

    YOLO_M -->|目标定位坐标与类别| PERCEPT
    DM_E -->|卡牌/装备 384维/576维特征比对| PERCEPT
    OCR_E -->|OCR词元与纯数值提取| PERCEPT
    GALLERY -->|模板图与别名索引| SEASON_MGR
    HARVEST -->|图库扩充与余弦冲突检查| Working_Project
    UTILS -->|中文路径安全读写| DM_E & OCR_E & HARVEST
    VENV -->|Python 3.11 隔离运行时| SYS_CFG
```

---

## 2. Python 核心模块与代码级接口

### 2.0 跨平台图像安全工具模块 (`utils.image_io`)

为解决 Windows 平台原生 `cv2.imread` / `cv2.imwrite` 处理中文/非 ASCII 路径静默失败（返回 `None` 或假死）的缺陷，提供全局统一的底层图像 I/O 函数：

```python
from utils.image_io import imread_unicode, imwrite_unicode

# 1. 跨平台安全读取图像 (先校验 os.path.isfile，避免空文件/目录异常)
image = imread_unicode(file_path: Union[str, Path], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]

# 2. 跨平台安全写入图像 (自动规范化 ext 前导点并创建父级目录)
success = imwrite_unicode(file_path: Union[str, Path], image: np.ndarray, ext: Optional[str] = None) -> bool
```

---

### 2.1 深度度量对比学习中枢 (`deep_metric.metric_engine`)

提供基于 DINOv2 ViT-S/14（384 维，独立调用默认）或 MobileNetV3-Small（576 维，宿主 `LiveGameRecognizer` 默认）的深度度量学习特征提取、高速矩阵余弦相似度比对、HSV 颜色直方图空间门禁联合校验、以及卡牌切片识别能力。

#### 2.1.1 类：`DeepMetricEngine`

##### 构造函数
```python
DeepMetricEngine(
    model_path: Optional[str] = None,
    gallery_dir: Optional[str] = None,
    device: str = "cuda",
    input_size: Optional[Tuple[int, int]] = None,
    backbone_type: str = "dinov2",  # 独立调用默认 "dinov2" (384维)；LiveGameRecognizer 默认透传 "mobilenet_v3" (576维)
    label_resolver: Optional[Callable[[str, str], str]] = None
)
```
* **参数**：
  * `model_path` (`Optional[str]`): 模型权重路径（支持 `.pt` 或 `.onnx`）。显式传入时自动按文件名推断骨干类型（`mobilenet` / `dinov2`）并严格按指定路径加载，不被默认权重覆盖；缺省时优先选用本地权重 `dinov2_vits14.onnx` 或 `metric_mobilenetv3.pt`。
  * `gallery_dir` (`Optional[str]`): 素材库根目录。缺省时使用 `deep_metric/gallery/`。
  * `device` (`str`): 推理后端设备，`"cuda"`（优先使用 CUDA 并开启 AMP FP16）或 `"cpu"`。
  * `input_size` (`Optional[Tuple[int, int]]`): 图像预处理尺寸 `(宽, 高)`。DINOv2 默认 `(224, 224)`，MobileNetV3 默认 `(128, 128)`。
  * `backbone_type` (`str`): 特征骨干网络类型；`DeepMetricEngine` 独立调用默认 `"dinov2"`（384 维），而宿主 `LiveGameRecognizer` 默认配置 `GLOBAL_SETTINGS.deep_metric.backbone = "mobilenet_v3"`（576 维）。
  * `label_resolver` (`Optional[Callable[[str, str], str]]`): 可选业务规范化名称解析回调 `(raw_label, category) -> canonical_name`，缺省时自动按需回退探测 `core.season.manager` 完成外置解耦。

##### 核心方法

##### 1. `query(...) -> List[Dict[str, Any]]`
在素材库中对单个切片进行相似度检索。
```python
def query(
    self,
    crop_image: Union[str, Path, np.ndarray],
    category: Optional[str] = None,
    top_k: int = 3,
    min_similarity: float = 0.30,
    multiscale: bool = True,
    early_exit_thresh: float = 0.75,
    aggregate_canonical: bool = True,
    enable_color_verification: bool = True
) -> List[Dict[str, Any]]
```
* **参数**：
  * `crop_image`: 待识别切片（支持文件路径或 BGR numpy 数组）。
  * `category`: 类别过滤（缺省检索全库；`"characters"` 自动聚合 `{"characters", "characters_low", "characters_high", "low"}`，`"characters_high"`/`"high"` 匹配 `{"characters_high", "characters"}`，`"characters_low"`/`"low"` 匹配 `{"characters_low", "low"}`，其余类别精确匹配）。
  * `top_k`: 返回的最优候选数量（默认 3）。
  * `min_similarity`: 融合相似度截断阈值（默认 0.30）。
  * `multiscale`: 是否开启中心区域二次多尺度去噪比对。
  * `early_exit_thresh`: 级联早停阈值（全图特征相似度 $\ge 0.75$ 时跳过二次裁剪以提升吞吐）。
  * `aggregate_canonical`: 是否自动聚合去除 `_v2`, `_1` 等后缀的多版本模板。
  * `enable_color_verification`: 是否启用 2D HSV 颜色直方图空间门禁联合校验（默认 `True`，压制反差色误判）。
* **返回**：按融合相似度降序排列的字典列表：
  ```python
  [
      {
          "rank": 1,
          "name": "砂金",
          "canonical_name": "砂金",
          "variant_name": "砂金_v1",
          "category": "characters",
          "similarity": 0.8842,           # 最终融合相似度分值
          "raw_similarity": 0.8910,       # 深度度量骨干网络原生特征相似度
          "color_similarity": 0.8650,     # HSV 色彩直方图相似度
          "template_path": "A:/YOLO/deep_metric/gallery/characters/砂金.png"
      },
      ...
  ]
  ```

##### 2. `query_batch(...) -> List[List[Dict[str, Any]]]`
批量多图并行检索接口，单次 GPU Forward 完成全切片特征计算。
```python
def query_batch(
    self,
    crop_images: List[Union[str, Path, np.ndarray]],
    categories: Optional[Union[str, List[Optional[str]]]] = None,
    top_k: int = 3,
    min_similarity: float = 0.30,
    multiscale: bool = True,
    early_exit_thresh: float = 0.75,
    aggregate_canonical: bool = True,
    enable_color_verification: bool = True
) -> List[List[Dict[str, Any]]]
```
* **参数**：与 `query` 一致并支持 `aggregate_canonical: bool = True`；`crop_images` 接收切片数组列表；`categories` 支持列表（严格校验长度与 `crop_images` 一致，否则抛出 `ValueError`）或单个字符串广播。
* **返回**：与 `crop_images` 严格对齐的双层结果列表；不论 `aggregate_canonical` 取值，单条结果字典均统一包含 `rank`、`name`、`canonical_name`、`variant_name`、`category`、`similarity`、`raw_similarity`、`color_similarity`、`template_path` 字段。

##### 3. `recognize_crop(...) -> Optional[Dict[str, Any]]`
Stage-2 槽位正交识别接口，支持中心立绘比例裁剪（自动将比例夹紧至 `[0.0, 1.0]`）与掩码屏蔽（自动对齐空间尺寸并转为单通道 `uint8`）。
```python
def recognize_crop(
    self,
    crop_image: np.ndarray,
    category_filter: Optional[str] = None,
    top_k: int = 1,
    center_roi_ratio: Optional[Tuple[float, float, float, float]] = None,
    mask: Optional[np.ndarray] = None,
    min_similarity: float = 0.30,
    enable_color_verification: bool = True
) -> Optional[Dict[str, Any]]
```

##### 4. 特征计算与维护接口
* `extract_feature(image: Union[str, Path, np.ndarray]) -> np.ndarray`：提取单张图像的 384/576 维 L2 单位归一化特征向量。
* `extract_features_batch(images: List[np.ndarray]) -> np.ndarray`：批量提取特征矩阵 `(N, embedding_dim)`。
* `compare(imageA: Union[str, Path, np.ndarray], imageB: Union[str, Path, np.ndarray]) -> float`：计算两张图的余弦相似度分值，区间 $[-1.0, 1.0]$。
* `refresh_gallery(force: bool = False) -> None`：按确定性排序扫描图库，采用每批 32 张分块编码并更新缓存；空库时调用 `gallery.clear_cache()` 完整清空内存与磁盘缓存（含 `features`、`labels`、`categories`、`file_paths`、`mtimes`、`skipped_mtimes` 及 `color_hists`）。
* `export_onnx(output_path: Optional[str] = None) -> str`：导出 ONNX 模型，缺省路径随 `backbone_type` 自动选择 `dinov2_vits14.onnx` 或 `metric_mobilenetv3.onnx`。若当前后端已为 ONNX，自动执行安全复制，杜绝 NoneType eval 崩溃。

---

#### 2.1.2 类：`AssetGallery`
负责素材库特征矩阵与索引的内存管理及 `.npz` 磁盘缓存同步。
* `__init__(gallery_dir: Union[str, Path], embedding_dim: int = 384, cache_prefix: str = "dinov2")`
* `canonical_labels -> List[str]`：所有模板的主标签列表。
* `is_cache_valid() -> bool`：基于 `VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}` 与相对 POSIX 路径精确比对有效图像文件及 `skipped_mtimes`（不可读图像 mtime），杜绝非图片文件干扰与反复重编码。
* `get_color_histogram(file_path: str) -> Optional[np.ndarray]`：基于 `OrderedDict` 与 `threading.Lock` 的线程安全 HSV 颜色直方图 LRU 缓存（内置 1024 条容量上限淘汰机制）。
* `load_cache() -> bool`：通过 `with np.load(...)` 安全加载 `.npz` 并校验张量形状与元数据长度一致性，兼容历史绝对路径与相对路径格式。
* `save_cache() -> None`：将相对 POSIX 路径索引与特征原子写盘（临时文件 + `os.replace`）。
* `clear_cache() -> None`：清空内存字段与颜色直方图缓存，并移除对应的 `.npz` 与 `.json` 缓存文件。

#### 2.1.3 模块辅助函数
* `imread_unicode(file_path: Union[str, Path]) -> Optional[np.ndarray]`：跨平台中文安全读图。
* `get_canonical_label(raw_label: str) -> str`：去除 `_v2`, `_v3`, `_1` 等后缀，获取标准角色标识。

---

### 2.2 轻量通用 OCR 识别引擎 (`rapid_ocr.ocr_engine`)

基于百度飞桨 PP-OCRv4 ONNX 模型构建的本地脱敏文字识别引擎，用于数值读取与界面文案解析。

#### 2.2.1 类：`RapidOCREngine`

##### 构造函数
```python
RapidOCREngine(
    models_dir: Optional[str] = None,
    use_angle_cls: bool = False,
    det_score_thresh: float = 0.5,
    text_score_thresh: float = 0.5
)
```
* **参数**：
  * `models_dir`: ONNX 模型目录，默认 `A:/YOLO/rapid_ocr/models`；引擎初始化映射至 RapidOCR 参数 `use_cls`、`det_box_thresh`、`text_score` 与 `intra_op_num_threads=4`（已移除全局 320px/max 缩放限制以保护小字）。
  * `use_angle_cls`: 是否启用文字方向分类器（默认 `False`，避免额外耗时）。
  * `det_score_thresh`: 文本检测框过滤阈值（默认 0.5）。
  * `text_score_thresh`: 文本识别置信度阈值（默认 0.5，在 `detect_and_recognize`、`recognize_roi`、`extract_gold` 中均严格生效）。

##### 核心方法

##### 1. `detect_and_recognize(...) -> Tuple[List[Dict[str, Any]], float]`
全图文本定位与文字识别，自动对小尺寸（$< 36\text{px}$）图块执行 2x 双三次插值上采样，并按 `text_score_thresh` 过滤低置信度结果。
```python
def detect_and_recognize(image: Union[str, Path, np.ndarray]) -> Tuple[List[Dict[str, Any]], float]
```
* **返回**：`(识别列表, 耗时ms)`。列表元素结构：
  ```python
  {
      "text": "Gold: 9980",
      "score": 0.977,
      "box": [x_min, y_min, x_max, y_max],
      "polygon": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
      "center": (cx, cy)
  }
  ```

##### 2. `detect(image: Union[str, np.ndarray]) -> List[Dict[str, Any]]`
`detect_and_recognize` 的精简别名，仅返回检测到的文本字典列表。

##### 3. `recognize_roi(image: np.ndarray, box: List[int]) -> Tuple[str, float]`
对局部区域 `[x1, y1, x2, y2]` 进行精细文字提取。越界或空裁剪区直接返回 `("", 0.0)`，小尺寸自动 2x 放大并按 `text_score_thresh` 过滤结果。
* **返回**：`(拼接后的文本内容, 平均置信度得分)`。

##### 4. `extract_numbers(image: np.ndarray, box: Optional[List[int]] = None) -> Optional[int]`
专为人口数、血量、等级、轮次等通用数值设计的纯整数提取器。
> [!NOTE]
> 已彻底移除原版本中对 `extract_gold()` 的无条件调用，杜绝品阶/金币逻辑对通用数字提取的串扰。

##### 5. `extract_gold(image: np.ndarray, box: Optional[List[int]] = None) -> Optional[int]`
专为金币设计的独立数值提取器：先按空白分词并过滤品阶前缀（`^[Gg](?:[Oo0-9]{1,2})?$`，避免拼接后误吞多段数字），再结合垂直居中空间几何约束（`rel_y ~ 0.45`）与 `text_score_thresh` 过滤干扰文本。

##### 6. `self_test() -> None`
快速合成画布并校验 OCR 文字、通用整数与金币专用解析正确性的自检脚本。

#### 2.2.2 辅助函数
* `safe_read_image(image_path: Union[str, Path]) -> Optional[np.ndarray]`：内部直接委托至 `utils.image_io.imread_unicode`，保留函数签名 100% 兼容。

---

### 2.3 赛季图库自动采集与静态校验器 (`tools.season_harvester`)

负责新赛季实机视频/截图切片提取、OCR 对齐归档与图库冲突检测。

#### 2.3.1 类：`SeasonHarvester`

##### 构造函数
```python
SeasonHarvester(season_dir: Optional[Union[str, Path]] = None)
```
* **参数**：`season_dir` 可缺省。缺省时自动按顺序定位：
  1. `os.environ["SR_PROJECT_ROOT"] / "assets" / "seasons" / "season_2"`
  2. 邻近相对路径 `A:/StarRailAutoChess/autochess/assets/seasons/season_2`
  3. `SeasonAssetManager()` 内部默认路径。

##### 核心方法
* `harvest(source_path: Union[str, Path], output_dir: Optional[Union[str, Path]] = None) -> None`：
  前置校验 `source_path` 存在性与 `frame_step > 0`，采用流式生成器 `_iter_frames()` 逐帧读取长视频或截图（彻底杜绝 OOM）；对 `r.boxes is None` 进行安全守护，定位 `slot_shop`、`slot_bench`、`slot_item`、`slot_front` 后调用 RapidOCR 并通过 `_match_candidate_name`（优先精确匹配，否则 `len >= 2` 按候选名长度降序匹配）存入 `characters_high`、`characters_low` 或 `items`。
* `validate() -> bool`：
  1. 若赛季配置目录缺失，输出明确错误日志并返回 `False`；
  2. 静态检查角色、装备、羁绊表完整性及合成配方闭合性；
  3. 实例化 `DeepMetricEngine` 计算模板全量两两特征余弦相似度矩阵；
  4. 检出高重叠冲突对（$\text{sim} > 0.92$），输出详细警告报告。

##### 2.3.2 命令行接口 (CLI)
```powershell
# 静态校验赛季资产与特征余弦冲突矩阵
python tools/season_harvester.py --mode validate

# 从实机录屏或截图目录流式采集新素材
python tools/season_harvester.py --mode harvest --source "path/to/video.mp4"
```

---

### 2.4 模型训练、导出与调试脚本命令表

| 脚本文件 | CLI 核心命令 | 参数与默认值 | 功能说明 |
| :--- | :--- | :--- | :--- |
| `training/train.py` | `python training/train.py [epochs] [batch] [--imgsz S] [--name N] [--half]` | `epochs`: 默认 50<br>`batch`: 默认 8<br>`--imgsz`: 默认 960 | YOLOv11 基础模型全量重训脚本，基于扩增数据集从预训练基底重新收敛，默认导出 FP32 动态 ONNX（`--half` 启用 FP16） |
| `training/train_incremental.py` | `python training/train_incremental.py [epochs] [batch] [--imgsz S] [--name N] [--half]` | `epochs`: 默认 30<br>`batch`: 默认 8<br>`--imgsz`: 默认 960 | 增量微调脚本，以当前 `best.pt` 为起点微调，学习率降低防遗忘 |
| `training/train_weighted.py` | `python training/train_weighted.py [epochs] [batch] [--imgsz S] [--name N] [--half]` | `epochs`: 默认 30<br>`batch`: 默认 8<br>`--imgsz`: 默认 960 | 类别敏感惩罚强化微调 (btn_battle 3.0x, slot_item 2.0x, slot_shop 1.5x) |
| `training/export.py` | `python training/export.py [fmt] [--weights W] [--imgsz S] [--half]` | `fmt`: 默认 `onnx`<br>`--weights`: 默认 `best.pt`<br>`--imgsz`: 默认 960 | 模型端侧导出工具，显式指定不存在权重时抛出 `FileNotFoundError`，默认 FP32 动态轴导出（`--half` 启用 FP16） |
| `scripts/debug/check_dataset.py` | `python scripts/debug/check_dataset.py` | 无须参数，自动读取 `my_dataset` | 数据集规范与完整性校验，检查 10 分类配置（兼容 list/dict `names`）、空框/越界/NaN/Inf、缺图及 train/val 重叠 |
| `scripts/debug/evaluate_val.py` | `python scripts/debug/evaluate_val.py` | 无须参数，自动遍历 `val.txt` | 验证集全要素 Precision / Recall / mAP50 / mAP50-95 评测并保存画框可视化（自动基于临时自愈 `data.yaml` 运行） |
| `scripts/debug/debug_inference.py` | `python scripts/debug/debug_inference.py [img]` | `img`: 缺省自动选取 `val.txt` 首图 | 生产模型快速单图推理测试（带空检测框守护），输出检测框并保存画框结果至 `runs/detect/` |
| `cloud_package/train_weighted.py` | `python train_weighted.py [epochs] [batch] [--imgsz S] [--half]` | `epochs`: 默认 50<br>`batch`: 默认 16<br>`--imgsz`: 默认 960 | Colab 云端自包含独立加权训练脚本，内置跨平台路径无损修复与权重备份逻辑 |

---

## 3. 模型权重与视觉产物输出契约

宿主项目通过 `core.infra.config.SystemConfig` 探测并消费以下模型文件：

### 3.1 YOLO 10 分类目标检测权重
* **主要文件**：
  * `A:/YOLO/runs/my_model/weights/best.pt`（当前生产环境 PyTorch 最优模型，5.27 MB）
  * `A:/YOLO/runs/my_model/weights/best.onnx`（生产环境 ONNX 导出版，默认 FP32 约 10.49 MB，可通过 `--half` 导出 FP16）
  * `A:/YOLO/runs/my_model/weights/last.pt`（最新轮次断点权重，5.27 MB）
  * `A:/YOLO/runs/my_model/weights/backups/`（历史阶段性演进备份权重归档目录）
  * `A:/YOLO/weights/yolo11n.pt`（官方 YOLOv11 Nano 预训练底模，5.35 MB）
  * `A:/YOLO/weights/yolo26n.pt`（备选底模权重，5.29 MB）
* **输出类别映射契约 (`data.yaml`)**：

| class_id | 类别标识 (`names`) | 业务含义 | 宿主项目下游消费者 |
| :---: | :--- | :--- | :--- |
| `0` | `btn_battle` | 战斗/出发按钮 | `CombatGatekeeperSubTask` / 状态机判定 |
| `1` | `btn_refresh` | 刷新商店按钮 | `RerollSubTask` / `ShopSubTask` |
| `2` | `btn_buy_exp` | 购买研习/经验按钮 | `BuyExpSubTask` |
| `3` | `num_gold` | 金币数值区域 | `RapidOCREngine.extract_gold` |
| `4` | `num_pop` | 人口数值区域 | `RapidOCREngine.extract_numbers` |
| `5` | `slot_front` | 上阵/棋盘槽位 | `UnitDeploymentSubTask` / `BoardLedger` |
| `6` | `slot_bench` | 备战席槽位 | `UnitDeploymentSubTask` / `BenchCleanup` |
| `7` | `slot_shop` | 商店卡牌槽位 | `ShopSubTask` / `DeepMetricEngine` |
| `8` | `slot_item` | 装备/道具槽位 | `EquipmentSubTask` / `DeepMetricEngine` |
| `9` | `drop_mineral` | 掉落矿物 | `MineralPickupSubTask` (物理点击拾取) |

### 3.2 深度度量学习权重
* `A:/YOLO/deep_metric/models/dinov2_vits14.onnx`：ViT-S/14 高维特征提取模型（384 维，84.26 MB，独立 `DeepMetricEngine` 默认后端）。
* `A:/YOLO/deep_metric/models/metric_mobilenetv3.pt`：MobileNetV3 PyTorch 特征提取权重（576 维，3.66 MB，宿主 `LiveGameRecognizer` 默认生产后端）。
* `A:/YOLO/deep_metric/models/metric_mobilenetv3.onnx`：用于 CPU/DirectML 端侧部署的 ONNX 模型（3.57 MB）。

### 3.3 RapidOCR ONNX 模型套件
* `A:/YOLO/rapid_ocr/models/ch_PP-OCRv4_det_infer.onnx`：文本框检测模型。
* `A:/YOLO/rapid_ocr/models/ch_PP-OCRv4_rec_infer.onnx`：字符识别推理模型。
* `A:/YOLO/rapid_ocr/models/ch_ppocr_mobile_v2.0_cls_infer.onnx`：文字方向二分类模型。

---

## 4. 静态图库资产与数据元数据接口

位于 `A:/YOLO/deep_metric/gallery/`，是业务层判定角色与装备身份的“真值库”：

* **图像模板库**：
  * `characters/`：高精度角色立绘参考图（如 `agly.png`, `bst.png`, `df.png` 等）。
  * `characters_low/`（与同级 `low/` 独立副本目录，各含 75 个实机低分辨率小头像模板图）。
  * `items/`：装备与道具图标。
* **特征向量持久化缓存**：
  * `gallery_features_dinov2.npz`：DINOv2 预提取特征缓存（形状 `(N, 384)`，`float32`）。
  * `gallery_features.npz`：MobileNetV3 预提取特征矩阵（形状 `(N, 576)`）。
  * `gallery_meta_dinov2.json` / `gallery_meta.json`：包含 `labels`、`categories`、`file_paths`（相对 POSIX 路径，兼容历史绝对路径）、`mtimes` 与 `skipped_mtimes` 的索引文件。
* **名称与别名映射表**：
  * `character_alias.json`：中文全称、缩写与别名映射关系（供 OCR 纠错与调优器使用）。
  * `character_mapping.json`：规范名映射。
  * `characters_low_map.json`：低清切片对齐表。

---

## 5. 运行环境与解释器接口

`A:\YOLO` 自带隔离的完整 Python 3.11 虚拟环境，宿主项目在启动时自动检测并借用该环境执行深度学习计算：

* **专用 Python 解释器路径**：
  ```
  A:\YOLO\.venv\Scripts\python.exe
  ```
* **宿主项目环境引导逻辑**：
  宿主项目在 `main.py` 及 `gui_app.py` 中通过以下机制绑定该运行环境：
  ```python
  from core.infra.config import get_venv_python, get_yolo_home

  VENV_PYTHON = get_venv_python() # 默认指向 A:\YOLO\.venv\Scripts\python.exe
  yolo_home = get_yolo_home()      # 默认指向 A:\YOLO

  if str(yolo_home) not in sys.path:
      sys.path.insert(0, str(yolo_home))
  ```
* **环境变量控制规范**：
  宿主项目支持以下环境变量覆盖：
  * `SR_YOLO_HOME`：重定向 YOLO 工程根路径。
  * `SR_YOLO_WEIGHTS`：指定特定的目标检测权重路径。
  * `SR_GALLERY_DIR`：指定自定义图库路径。
  * `SR_VENV_PYTHON`：覆盖专用 Python 解释器路径。
  * `SR_ALLOW_TORCH_HUB`：设为 `1` 时允许 DINOv2 联网拉取模型；默认 `0` 离线使用本地 Hub 缓存或 ONNX。
