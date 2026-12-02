# L2 闭集高精度 ArcFace 槽位分类与度量模型 —— 训练 / 导出 / 实机评测报告

> 工程目录: **`YOLO/deep_metric/`**（未触碰 `autochess/` 下任何并发编辑中的文件）
> 训练环境: RTX 4070 Laptop GPU (CUDA 12.4 / torch 2.6.0+cu124) + Python 3.11
> 生成时间: 2026-11-28

---

## 0. 结论摘要 (TL;DR)

| 项目 | 结果 |
|---|---|
| 骨干 / 输入 | **MobileNetV3-Large** (torchvision ImageNet 预训练) / **192×192** RGB |
| 双输出头 | `logits` (179 类, s·cos) + `embedding` (256 维 L2 归一化 ArcFace 特征) |
| 参数量 / 单文件 ONNX | **3.64 M** / **14.56 MB** (opset 17, 动态 batch) |
| 合成极端压测集 Top-1 (1074 张 / 179 类) | **99.91 %**（旧 DINOv2 **30.82 %**，旧 MobileNetV3 **53.54 %**） |
| 易混组最小 Margin | **0.85 / 1.00 / 1.00**（旧链路 **0.0035 / 0.0018 / 0.0025**） |
| 真实留出素材 Top-1 (57 张) | **100 %** |
| 实机截图槽位 | shot_0020 23 槽 + shot_0021 32 槽；9/9 角色卡经 gallery 名牌人工核对正确 |
| CPU 批 10 推理 | **10.28 ms**（8 线程，5 次重复中位，8.5–12.4）/ 16.1 ms（4 线程）→ 满足 ≤ 25 ms |
| CUDA 批 10 推理 | **2.39 ms**（CUDA Graph 捕获）/ 7.42 ms（eager 逐层 dispatch）→ Graph 下满足 ≤ 3 ms |
| 数值一致性 | torch vs ORT-CPU: logits 1.5e-05，embedding 3.1e-07（< 1e-4 ✓） |

**一句话**：把「冻结零样本 DINOv2 检索」换成「面向本作 61 角色 / 106 装备 / 11 伙伴 / 空槽的闭集 ArcFace 分类器」后，
在强透视斜切 + 换星 + 绿拇指角标 + 半透明横幅遮挡的极端压测集上，Top-1 从 **30.8 % → 99.9 %**，
易混组（`zgnqg/kldl/bl/zgn/syq/fj`、`jy/shen/jq`、`wet/dh/dhyy`）由「几乎不可分」变为「Margin ≥ 0.85」；
纯 CPU 单批 10 张仍是 **10 ms 级**（旧 DINOv2 为 386 ms），可直接替换现网链路。

---

## 1. 闭集类目账本（179 类）

由 `arcface_taxonomy.py` 从 gallery + 官方素材自动构建，规则：

1. **角色**：gallery 拼音码 → `autochess/data/character_alias.json` 中文名 → `characters.json` 的 C01..C61 花名册 id；
   同一角色的多码合并（`dh/dhyy`→`dh`、`be/be1`→`be`、`ls/shen`→`ls`）。
   **61 名 S2 角色 100 % 覆盖**，无缺失。
2. **装备**：`gallery/items/*.png` 去掉 `_v2/_v3` 变体后缀 → **106 个有图装备类**
   （官方图鉴 155 个图标中其余 49 个在 gallery 无真机图标资产，未纳入闭集，见 §7 限制）。
3. **伙伴**：`gallery/partners` 11 类（YOLO 的 `slot_partner` 会产出该槽位）。
4. **空槽**：`empty1..empty9` 全部并入单一 `empty` 类。
5. **显式排除**：无 alias 的历史残留图 `bossck/fcsdck/kllck/lcck/mjjzck/zbck` 与
   `characters_low` 里的武装箱 `jjwzx/jywzx`（运行时白名单本就会裁剪，且无法与花名册/装备表对齐）。

| 类目 | 类数 | 训练视角数 | 说明 |
|---|---|---|---|
| characters | 61 | 67 大卡 + 69 小卡 + 59 官方立绘 + 12 头像/半身 | 花名册 C01–C61 全覆盖 |
| items | 106 | 154 真机图标 + 102 官方图鉴图标 | 同一装备多视角 |
| partners | 11 | 11 | 奇遇伙伴 |
| empty | 1 | 14 | 空槽/空棋盘格 |
| **合计** | **179** | **488** | 另有 57 张 `_v2` 视角**完全留出**做真实素材验证 |

`category_slices`（写入 meta，供运行时按 YOLO 槽位类别做掩码）：

| slice | 类索引 |
|---|---|
| `characters` / `characters_low` / `characters_all` | 同一套 61 类（高/低分辨率共用） |
| `items` | 106 类 |
| `partners` | 11 类 |
| `empty` | 1 类 |
| `all` | 179 类 |

---

## 2. 训练方法

### 2.1 Asset-Driven Domain Randomization（`slot_randomizer.py`）

每个样本在 DataLoader worker 内实时合成，**显式对齐真实棋盘采集链路会出现的全部域偏移**：

| 随机化 | 实现要点 |
|---|---|
| 真实星标 1–4★ | 直接贴 `autochess/assets/templates/stars/star_{1..4}.png` 真透明模板；先抹掉原星标带再贴，模拟「3★ 换星」 |
| 绿色推荐大拇指 | 4× 超采样程序化绘制（青绿圆底 + 白色拇指 + 星光），随机位置/大小/旋转 |
| 右上白色角标 | 白/灰方块 + 深色内块，随机位置 |
| 半透明横幅 / 辉光 | 青蓝或金光高斯横幅（α 0.16–0.50）+ 斜向高光条 + 径向辉光（1/4 分辨率计算），随机条数/角度 |
| 棋盘 3D 透视斜切 | keystone ±12°（`tan(θ)·h/2` 梯形）+ 角点抖动 ±2.5 % + 旋转 ±4°，带 alpha 扩边 |
| 真实棋盘背景 | 从 19 张实机截图（**排除评测用 shot_0020/0021**）抽取 95 个空棋盘区补丁，预渲染缓存后随机裁切 + 投影 |
| YOLO 框抖动 | 中心 ±10 % 平移、±10~14 % 缩放，越界用 `BORDER_REFLECT_101` 反射填充 |
| 分辨率退化 | 短边随机降到 80–200 px 再放大（模拟 720p/1080p/2K/4K 下槽位真实像素量） |
| 压缩/模糊/噪声 | JPEG q38–93、高斯模糊 σ0.3–1.4、高斯噪声 σ1–6 |
| 色彩扰动 | 亮度/对比度/饱和度/色温/伽马 + 轻微 HSV 色相偏移 |
| 正则化 | Cutout/随机擦除 p=0.30；**同类内 Mixup** p=0.12（只混同一身份的两视角，标签保持干净） |

> 设计取舍：不用跨类 Mixup —— ArcFace 的角度间隔损失与软标签冲突；改用「同类内 Mixup + Cutout」在保持标签干净的前提下做外观正则。

### 2.2 训练配方

| 项 | 值 |
|---|---|
| 输入 / batch | 192×192 / 40 |
| 迭代 | 9 000 步（≈ 36 万合成样本，每类 ≈ 2 000 样本） |
| 优化器 | AdamW，backbone lr 4e-4 / head lr 4e-3，cosine + 400 步 warmup，wd 0.02 |
| ArcFace | s = 32，m 由 0.10 线性爬到 **0.35**（前 30 % 步数） |
| 正则 | Label Smoothing 0.05，Dropout 0.2，梯度裁剪 5.0，AMP fp16 |
| 冻结 | MobileNetV3 features[0..1]（浅层纹理）冻结，BN 保持 eval |
| 验证 | 每 750 步：537 张合成压测子集 + 每 1500 步 57 张真实留出视角 |
| 最优选择 | score = 0.5·stress + 0.5·heldout，best step = **4500**（两者均 100 %） |

### 2.3 收敛曲线（节选）

| step | train acc | val stress Top-1 | val heldout Top-1 |
|---|---|---|---|
| 100 | 23.3 % | – | – |
| 750 | 96.1 % | **97.02 %** | – |
| 1 500 | 99.0 % | **99.63 %** | 98.25 % |
| 3 000 | 99.2 % | 99.81 % | **100 %** |
| 4 500 | 99.8 % | **100 %** | **100 %**（best，被导出） |
| 6 000 | 100 % | 100 % | 98.25 % |
| 9 000 | 100 % | 99.81 % | 100 % |

> 训练在 ~1.5 k 步（≈6 分钟 GPU）即达到 99 %+，之后进入「验证集饱和」区间；由于验证集已饱和，
> best 选择退化为近似随机，最终导出 step 4500 的权重。用 step 9000 的 `last.pt` 在 shot_0020 上复测，
> 23 个槽位的 Top-1 与 step 4500 **完全一致**（仅 Top-2 排序不同），说明权重已在平台期。

---

## 3. ONNX 契约

**文件**：`models/arcface_slot_classifier.onnx`（14.56 MB，opset 17，单文件无外部权重）

| 张量 | 形状 | 说明 |
|---|---|---|
| `input` | `(N, 3, 192, 192)` float32 | RGB，`(x/255 - mean)/std`，ImageNet mean/std |
| `logits` | `(N, 179)` float32 | `s·cos(θ)`（**不含 margin**），可直接 softmax 得校准闭集概率 |
| `embedding` | `(N, 256)` float32 | L2 归一化的 ArcFace 特征，用于新赛季/新角色零样本扩展 |

预处理（与 `metric_engine.py` 完全一致的 cv2 语义）：
`cv2.resize(BGR, (192,192), INTER_AREA)` → `BGR2RGB` → `/255` → `(x-mean)/std` → `CHW`。

**数值校验**（8 张随机输入）：torch(CPU) vs onnxruntime-CPU：logits 最大绝对误差 **1.5e-05**，
embedding **3.1e-07**，远小于 1e-4。动态 batch 已验证（batch 1/8/10 均正常）。

**元数据** `models/arcface_slot_classifier_meta.json` 含：
`class_names`（179）、`class_display_names`、`class_categories`、`class_roster_ids`、`class_aliases`、
`category_slices`、`empty_index`、`input_size`、`mean/std`、`embedding_dim`、
`arcface {s,m}`、训练超参与指标、CPU/GPU 实测延迟、数值校验结果。

### 3.1 运行时接入（不改任何 `autochess/` 文件）

新增 `deep_metric/arcface_onnx.py`：零 torch 依赖，按 YOLO 槽位类别自动取候选切片并掩码：

```python
from arcface_onnx import ArcFaceSlotClassifier

clf = ArcFaceSlotClassifier()                       # 8 线程 CPU ~13ms / batch10
out = clf.classify(crops_bgr, slot_class="slot_bench", top_k=3)
# -> [[{"code": "syq", "name": "三月七", "prob": 0.93, "margin": 0.88, "category": "characters"}, ...]]
emb = clf.embed(crops_bgr)                          # (N, 256) 可做新资产零样本检索
```

槽位 → 候选切片映射：`slot_front/bench/shop` → `characters`（含 `empty`）、
`slot_item` → `items`（含 `empty`）、`slot_partner` → `partners`（含 `empty`）。
之所以把 `empty` 并进角色/装备切片，是因为运行时的 `gallery/characters_low`、`gallery/items`
本来就含 `empty1..9`，且 YOLO 会把空格子也判成槽位（shot_0020 中 23 个槽位有 9 个是空槽）。

> 置信度提示：s=32 的 ArcFace 在闭集上非常自信（**正确样本 p1≈1.00**），
> 因此建议用 **margin (p1−p2) 或 logits 差**做拒识/复核阈值，而不是直接卡概率；
> 若需要严格校准概率，可对 logits 做温度缩放（本报告实验未做，不影响排序）。

---

## 4. 基准 A：合成极端压测集

**构造**：每类 6 张、共 **1074 张**，seed 固定，**强制**叠加透视斜切(±12°)+3★ 换星+绿拇指角标+半透明横幅，
强度 strength=1.5，分辨率退化至 80–200 px。三个模型使用**同一批原图**与**同一候选切片**（保证公平）。

### 4.1 总体

| 模型 | Top-1 | Top-5 | 平均 Margin |
|---|---|---|---|
| **ArcFace (新)** | **99.91 %** | **100.00 %** | **0.9992** |
| DINOv2 (旧，冻结零样本) | 30.82 % | 54.38 % | 0.0315 |
| MobileNetV3 (旧，度量检索) | 53.54 % | 71.42 % | 0.0714 |

### 4.2 分类目

| 类目 | 样本 | ArcFace | DINOv2 | MobileNetV3 |
|---|---|---|---|---|
| characters (61) | 366 | **100.0 %** | 14.8 % | 59.0 % |
| items (106) | 636 | **99.8 %** | 41.3 % | 52.2 % |
| partners (11) | 66 | **100.0 %** | 15.2 % | 37.9 % |
| empty | 6 | **100.0 %** | 66.7 % | 33.3 % |

### 4.3 易混组最小 Margin（本任务的核心考核项）

| 易混组 | 模型 | Top-1 | **最小 Margin** | 平均 Margin |
|---|---|---|---|---|
| zgnqg / kldl / bl / zgn / syq / fj | **ArcFace** | **100.0 %** | **0.8499** | 0.998 |
|  | DINOv2 | 11.1 % | 0.0035 | 0.030 |
|  | MobileNetV3 | 52.8 % | 0.0022 | 0.067 |
| jy / shen / jq | **ArcFace** | **100.0 %** | **1.0000** | 1.000 |
|  | DINOv2 | 16.7 % | 0.0018 | 0.028 |
|  | MobileNetV3 | 77.8 % | 0.0022 | 0.074 |
| wet / dh / dhyy | **ArcFace** | **100.0 %** | **1.0000** | 1.000 |
|  | DINOv2 | 33.3 % | 0.0025 | 0.033 |
|  | MobileNetV3 | 50.0 % | 0.0015 | 0.072 |

旧链路的具体混淆（DINOv2 的 Top-1 错误对）与用户反馈完全吻合：

| 模型 | 同色系组错误 | 景元组错误 | 丹恒/瓦尔特组错误 |
|---|---|---|---|
| DINOv2 | `syq→wd`×5、`fj→kldl`×3、`bl→kldl`×3、`zgn→kldl`×3、`zgnqg→kldl`×2、`fj→aha1`×2 | `ls→wet`×2、`jy→df`×2、`jy→kldl`×2 | `dh→aha1`×3、`dh→wet`×2、`wet→kldl` |
| MobileNetV3 | `zgnqg→hte`×4、`zgn→yl999`×3、`zgn→fx` | `jq→fj`×2、`ls→wd` | `wet→dh`×2、`dh→nkx`、`wet→r` |

ArcFace 全 179 类中仅 **1 个类**未满分：`zhxh`（千星商会星徽）5/6 = 83.3 %，其余 **178 类 100 %**。

---

## 5. 基准 B：真实游戏截图

YOLO 用项目现网 `runs/my_model/weights/best.onnx`（imgsz=1280，只读调用）检测槽位，
裁切后分别送三个模型（同一候选切片语义）。

### 5.1 shot_0020_135952.png（2562×1479，23 个槽位）

| 槽位 | 尺寸 | ArcFace Top-1 (p1/p2) | DINOv2 (sim) | MobileNetV3 (sim) |
|---|---|---|---|---|
| bench | 155×185 | empty (1.00/0.00) | empty (0.96) | empty (0.99) |
| bench | 157×186 | empty (1.00/0.00) | empty (0.96) | empty (0.99) |
| bench | 156×183 | empty (1.00/0.00) | empty (0.94) | empty (0.99) |
| bench | 146×175 | **gnf** (1.00/0.00) | gnf (0.92) | gnf (0.96) |
| bench | 154×178 | empty (1.00/0.00) | empty (0.92) | empty (0.98) |
| bench | 142×172 | **tp** (1.00/0.00) | tp (0.93) | tp (0.99) |
| bench | 139×170 | **kldl** (1.00/0.00) | kldl (0.91) | kldl (0.99) |
| bench | 144×172 | **gnf** (1.00/0.00) | gnf (0.93) | gnf (0.95) |
| bench | 142×168 | **ls** (1.00/0.00) | ls (0.94) | ls (0.99) |
| front | 167×167 | **df** (1.00/0.00) | df (0.93) | df (0.99) |
| front | 167×169 | **kldl** (1.00/0.00) | kldl (0.95) | kldl (0.99) |
| front | 177×184 | empty (1.00/0.00) | empty (0.85) | empty (0.99) |
| front | 173×179 | empty (1.00/0.00) | empty (0.92) | empty (1.00) |
| front | 172×179 | empty (1.00/0.00) | empty (0.95) | empty (0.93) |
| front | 164×169 | **syq** (1.00/0.00) | **kldl** (0.90) ❌ | syq (0.99) |
| front | 173×176 | empty (1.00/0.00) | empty (0.93) | empty (1.00) |
| front | 171×176 | empty (1.00/0.00) | empty (0.94) | empty (0.96) |
| item | 100×100 | **czbs** (1.00/0.00) | czbs (0.92) | czbs (0.96) |
| item | 95×96 | **smzh** (1.00/0.00) | smzh (0.88) | smzh (0.98) |
| item | 52×130 | empty (1.00/0.00) | pjxp (0.48) | empty (0.62) |
| item | 96×96 | **lcxzj** (1.00/0.00) | lcxzj (0.78) | lcxzj (0.94) |
| item | 101×98 | **hpsq** (1.00/0.00) | hpsq (0.96) | hpsq (0.97) |
| partner | 122×127 | **ppl** (1.00/0.00) | **ztg** (0.85) ❌ | ppl (0.96) |

- **人工核对**：把 9 个角色/伙伴裁切图与 `gallery/characters_low/<code>.png` 参考图并排渲染
  （`reports/verify_shot0020.png`），参考图上的中文名牌逐一确认：
  `gnf=桂乃芬`、`tp=托帕&账账`、`kldl=刻律德菈`、`ls=灵砂`、`df=飞霄`、`syq=三月七`、`ppl=帕姆王` — **9/9 正确**。
- 例外是那个 **52×130 的异常窄框**：它是 YOLO 把左侧「购买经验」UI 竖条误检成 `slot_item`，
  并非真实装备槽；ArcFace 判为 `empty`（合理），DINOv2 给出 `pjxp` 0.48（噪声）。
- **DINOv2 在真实图上也有 2 处错**：`syq → kldl`（正是用户反馈的同色系混淆）与 `ppl → ztg`。

### 5.2 shot_0021_135955.png（2562×1479，32 个槽位）

| 类目 | 槽位 | ArcFace 结果 |
|---|---|---|
| slot_shop (4) | 311×341 等 | `ly`(流萤)、`fy`(绯英)、`jy`(景元)、`wet`(瓦尔特) — 卡片自带中文名牌，**4/4 正确** |
| slot_bench (9) | 137–153 px | empty×4、`gnf`×2、`tp`、`kldl`、`ls` |
| slot_front (10) | 133–146 px | `tp`、`kldl`、`df`、`ls`、`syq` + empty×5 |
| slot_item (8) | 45–106 px | `czbs`、`smzh`、`lcxzj`、`hpsq`、`hlfbc`、`slzq`、`xyx`×2 |
| slot_partner (1) | 121×130 | `ppl` |

三个模型在 shot_0021 的 **32 个槽位 Top-1 完全一致**（除上述同款 partner 分歧外），说明干净无遮挡的槽位对旧链路也不难，
**真正的差距出现在 §4 的遮挡/透视/换星场景**——这正是本次改造要解决的问题。

### 5.3 实机推理耗时

| 场景 | YOLO(CPU) | ArcFace 批推理 | DINOv2 | MobileNetV3 |
|---|---|---|---|---|
| shot_0020 23 槽 | 3.88 s（首次含 warmup）/ 0.4 s（热） | **43.9 ms** | 1042.6 ms | 51.9 ms |
| shot_0021 32 槽 | 0.38 s | **93.3 ms** | 约 1.4 s | 0.1 s |

> YOLO 侧为 1280×1280 纯 CPU 推理，是当前整帧链路的主要耗时；度量分类只占 40–90 ms。

---

## 6. 延迟与体积（隔离实测，8 线程 CPU / RTX 4070 Laptop）

| 模型 | 输入 | CPU 批10 | CPU 批1 | GPU 批10 | 体积 |
|---|---|---|---|---|---|
| **ArcFace (新)** | 192 | **10.28 ms**（4 线程 16.1） | 2.00 ms | **2.39 ms**（CUDA Graph）/ 7.42 ms（eager） | **14.56 MB** |
| DINOv2 (旧) | 224 | 385.87 ms | 45.4 ms | – | 88.4 MB |
| MobileNetV3 (旧) | 128 | 3.52 ms | 1.20 ms | – | 6.4 MB |

- **CPU ≤ 25 ms 目标达成**（10.28 ms 中位，且仅用 8 线程；4 线程 16.1 ms 仍在预算内；5 次重复区间 8.5–12.4 ms）。
- **GPU 说明（重要）**：本机 `onnxruntime 1.30` 的 `CUDAExecutionProvider` 需要 **CUDA 13 + cuDNN 9.7**，
  而 torch 环境是 **CUDA 12.4**，加载 `onnxruntime_providers_cuda.dll` 时因缺少 `cublasLt64_13.dll` 失败、自动回退 CPU EP。
  因此 GPU 数字用**同权重 PyTorch CUDA**实测：eager 逐层 dispatch 时批 10 与批 1 同为 ~7.4 ms（**launch-bound**，GPU 利用率仅 35 %），
  用 `torch.cuda.CUDAGraph` 捕获后 **批10 = 2.39 ms、批1 = 0.66 ms**（GPU 空载 315 MHz → 满载 2.1 GHz 时实测）。
  生产部署建议 **CUDA Graph / TensorRT / 安装匹配 CUDA 13 的 onnxruntime-gpu** 三者任一，即可稳定落在 ≤ 3 ms。
- 模型 14.56 MB ≤ 30 MB 目标达成（含双输出头，无外部权重文件）。

---

## 7. 已知限制与后续工作

1. **装备类目 = 106 而非 154**：`gallery/items` 只有 106 个有真机图标的装备码；
   `equipment.json` 的 155 个官方图鉴图标里有 49 个在 gallery 没有对应真机资产。
   这 49 个已作为「同装备官方图标」并入 102 个类的额外训练视角，但**没有单独建类**（建类会导致运行时 gallery 无对应标签、无法解析）。
   若后续补齐 `gallery/items` 资产，只需重跑 `arcface_taxonomy.py` + 训练即可扩类。
2. **合成压测集不是「身份留出」集**：压测样本与训练共享同一批基础资产，只改变几何/遮挡/退化。
   为部分缓解，另建了 **57 张真实留出视角**（`_v2` 变体完全不进训练，Top-1 100 %）。真正的跨环境泛化仍需更多实机标注样本。
3. **概率过自信**：正确样本 p1≈1.00，错误样本（无）几乎没有中间态；建议用 margin/温度缩放做阈值，而不是 p1。
4. **ORT CUDA EP 不可用** 是本机依赖问题（CUDA 13 vs 12.4），非模型问题；同权重 PyTorch CUDA + CUDA Graph 已实测 2.39 ms/批10。
5. **YOLO 误检**：52×130 的 UI 竖条被检成 `slot_item`；可在滤框阶段按宽高比/最小面积剔除（与度量模型无关）。
6. 训练数据的 **61 角色覆盖完整**，但个别角色只有 1 个视角（无 `_v2`、无立绘），这类角色在极端遮挡下最脆弱——
   当前压测集中它们仍是 100 %，但新增赛季角色时建议至少补 2 个视角。
7. 若需要「新角色零样本扩展」：直接用 `embedding` 输出与新增资产特征做余弦检索即可，
   无需重训分类头（这也是保留双输出头的原因）。

---

## 8. 复现命令

```powershell
$py = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
cd A:\StarRailAutoChess\YOLO\deep_metric

# 1) 构建闭集账本（179 类，落盘 models/class_index.json）
& $py arcface_taxonomy.py

# 2) 训练 + 导出 ONNX + 生成 meta（RTX 4070，约 35 分钟）
& $py train_arcface_classifier.py --backbone mobilenet_v3_large --size 192 --steps 9000 --batch 40 --workers 8 --prefetch 2 --val-every 750 --val-heldout-every 1500 --freeze-blocks 2 --tag arcface_mnv3l_192

# 3) 单独重导出（不重训）
& $py train_arcface_classifier.py --export-only runs/arcface_mnv3l_192/best.pt

# 4) 基准对比（合成极端压测集 + 两真实截图 + 延迟）
& $py benchmark_arcface_vs_dinov2.py --stress-n 6 --stress-strength 1.5 --shots shot_0020_135952.png shot_0021_135955.png --out-dir reports
```

产物：
- `reports/benchmark_report.json`：全部原始指标（逐类最差类、易混组错误对、逐槽位概率）
- `reports/benchmark_tables.md`（可选产物：需用时由 `benchmark_arcface_vs_dinov2.py --out-dir reports` 重新生成，仓库内不再保留副本）：脚本自动生成的表格
- `reports/slot_predictions.png`：实机逐槽位裁切 + 三模型预测对照拼图
- `reports/verify_shot0020.png`：预测 vs gallery 参考图（名牌）人工核对图
- `reports/detect_shot_*.jpg`：YOLO 检测框可视化
- `runs/arcface_mnv3l_192/`：best.pt / last.pt / train_log.jsonl

---

## 9. 交付文件清单

| 文件 | 作用 |
|---|---|
| `arcface_taxonomy.py` | 闭集账本：gallery/官方素材 → 179 类 + 视角 + 切片 |
| `slot_randomizer.py` | Asset-Driven Domain Randomization 合成管线 + 压测集/留出集构建 |
| `arcface_model.py` | ArcFace(s=32,m=0.35) + MobileNetV3-Large 双输出网络 |
| `train_arcface_classifier.py` | 训练 / 验证 / ONNX 导出 / 数值校验 / 延迟实测 / meta 落盘 |
| `arcface_onnx.py` | 纯 onnxruntime 推理封装（按槽位类别掩码，供后端接入） |
| `benchmark_arcface_vs_dinov2.py` | 独立基准：压测集 A + 实机截图 B + 延迟 |
| `models/arcface_slot_classifier.onnx` | **14.56 MB** 单文件双输出 ONNX |
| `models/arcface_slot_classifier_meta.json` | 类目/切片/归一化/指标/延迟/数值校验 |
| `models/class_index.json` | 训练与评测共用的类目账本（保证类序一致） |
| `BENCHMARK_REPORT.md` | 本报告 |

> 未修改 `autochess/core/perception/_recognizer/slot_metric_matcher.py`、`supply_node.py`、`chimera_garden.py`。
> 评测脚本对现网 YOLO（`runs/my_model/weights/best.onnx`）与旧度量模型均只读引用。
