# YOLOv11 15 类（P2 小目标头升级版）重训交接文档

> **对应任务**：[`PROJECT_FULL_AUDIT_AND_RUST_ROADMAP_20261129.md`](<A:/StarRailAutoChess/docs/PROJECT_FULL_AUDIT_AND_RUST_ROADMAP_20261129.md>) P0-1（`BUG-YOLO-01` + §3.1）  
> **安全承诺**：当前生产权重 [`best.onnx`](<A:/StarRailAutoChess/YOLO/runs/my_model/weights/best.onnx>)（SHA256 前缀 `840aa4f00ca1cecf`）与 [`best.pt`](<A:/StarRailAutoChess/YOLO/runs/my_model/weights/best.pt>)（SHA256 前缀 `4e2cf0c7c0947bfc`）保持 **100% 原样未动**；所有训练脚本默认输出至独立候选目录 `YOLO/runs/v15_p2_candidate/`，**仅在人工/CI 门禁通过后显式传入 `--promote-to-prod` 才原子备份并替换生产权重**。

---

## 1. 唯一 15 类真值数据集实测统计

真值源包：[`my_dataset.zip`](<A:/StarRailAutoChess/YOLO/cloud_package_yolo11s_15cls_v3/my_dataset.zip>)（3.05 GB）。  
类别契约文件：[`data.yaml`](<A:/StarRailAutoChess/YOLO/my_dataset_v15/data.yaml>)（`nc: 15`，与 [`yolo_runtime.py`](<A:/StarRailAutoChess/autochess/core/perception/_recognizer/yolo_runtime.py>:20-36) 的 `CLASS_NAMES` 逐字一致）。  
旧 10 类 [`YOLO/my_dataset/data.yaml`](<A:/StarRailAutoChess/YOLO/my_dataset/data.yaml>) 顶部已加 `[DEPRECATED]` 告警，且训练入口已加硬断言拦截。

> **就位提示**：当前仓库已生成 [`YOLO/my_dataset_v15/data.yaml`](<A:/StarRailAutoChess/YOLO/my_dataset_v15/data.yaml>) 与 `classes.txt`；因执行环境的受限目录权限未允许向 `YOLO/my_dataset_v15/images/` 写入 3GB 二进制图片，以下真实统计是在临时解压目录对 `my_dataset.zip` 全量跑 `prepare_dataset_v15.py --fill-empty-labels --stats-only` 实测所得。开始重训前请先执行第 2.1 节第一条命令完成本地解压与校验。

### 1.1 全局摘要（v3 原始划分）

| 指标 | 实测值 | 说明 |
| :--- | :--- | :--- |
| **总图像数** | **942**（Train `802` / Val `140`） | 932 张为 `2562×1479`，10 张为 `2550~2551×1478~1479` |
| **缺失 `.txt` 标签** | **0** | 全部图像均已配对 `.txt`（工具仍支持自动补空 `.txt`） |
| **纯背景负样本（空 `.txt`）** | **297（31.5%）** | 满足 `>= 25%` 负样本要求 |
| **总标注框数** | **17,187** | 0 条非法格式行 |
| **MD5 重复图像** | **13 张冗余副本（9 组）** | 均位于 `train` 内，跨集 MD5 泄漏 = **0**；执行 `--resplit` 后去重为 **929** 张唯一图像 |

### 1.2 15 类逐类框数分布（实测）

| ID | 类别名称 (`CLASS_NAMES`) | Train 框数 | Val 框数 | 总框数 | 状态（`<400` 需补偿） |
| ---: | :--- | ---: | ---: | ---: | :--- |
| `0` | `btn_battle` | 549 | 97 | 646 | OK（业务权重 `1.60x`） |
| `1` | `btn_refresh` | 181 | 55 | 236 | **TAIL（<400）** |
| `2` | `btn_buy_exp` | 329 | 73 | 402 | OK |
| `3` | `num_gold` | 340 | 76 | 416 | OK |
| `4` | `num_pop` | 160 | 37 | 197 | **TAIL（<400）** |
| `5` | `slot_front` | 3,329 | 786 | 4,115 | OK |
| `6` | `slot_bench` | 2,967 | 664 | 3,631 | OK |
| `7` | `slot_shop` | 889 | 211 | 1,100 | OK（业务权重 `1.15x`） |
| `8` | `slot_item` | 4,006 | 990 | 4,996 | OK（业务权重 `1.25x`） |
| `9` | `drop_mineral` | 49 | 8 | 57 | **极长尾（<400）** |
| `10` | `num_hp` | 169 | 40 | 209 | **TAIL（<400）** |
| `11` | `num_stage` | 329 | 75 | 404 | OK |
| `12` | `slot_partner` | 339 | 75 | 414 | OK |
| `13` | `btn_auto_battle` | 50 | 9 | 59 | **极长尾（<400）** |
| `14` | `slot_special_shop` | 246 | 59 | 305 | **TAIL（<400）** |

---

## 2. 开箱即用执行命令（按顺序直接照抄）

以下全部命令默认在 `A:\StarRailAutoChess\YOLO` 目录下执行：

```powershell
cd A:\StarRailAutoChess\YOLO
$PY = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
```

### 2.1 第一步：解压 15 类真值集 + 补齐空标签 + 分场次去重划分

```powershell
# 1) 从 cloud_package_yolo11s_15cls_v3/my_dataset.zip 解压至 my_dataset_v15/，补齐缺失空 .txt 并只读统计
& $PY training\prepare_dataset_v15.py --ensure-extracted --fill-empty-labels --report-json reports\dataset_v15_stats.json

# 2) （推荐）按采集场次/对局前缀 + MD5 去重重新划分 train/val，消除 13 张连拍冗余副本
& $PY training\prepare_dataset_v15.py --resplit --val-ratio 0.18 --time-gap-minutes 20 --report-json reports\dataset_v15_resplit_stats.json
```

### 2.2 第二步：长尾类离线前景 Copy-Paste 合成扩增（独立目录，不污染原数据）

将 `drop_mineral (9)`、`btn_auto_battle (13)`、`num_pop (4)`、`num_hp (10)`、`slot_special_shop (14)` 扩增至每类至少 `400` 框，输出至独立目录 `YOLO/my_dataset_v15_aug/`（`val.txt` 保持零合成纯净验证集）：

```powershell
& $PY training\prepare_dataset_v15.py --augment-copy-paste --target-min-boxes 400 --aug-output A:\StarRailAutoChess\YOLO\my_dataset_v15_aug
```

> 如需连同 `btn_refresh`（类 1，当前 236 框）一并扩增，可在 Python 中调用 `copy_paste_augment_long_tail(..., tail_classes=(1, 4, 9, 10, 13, 14))`。

### 2.3 第三步：启动训练（P2 小目标四检测头 + 加权长尾损失 + 矩形训练）

#### 方案 A：本地 RTX 4070（8GB Laptop / 12GB Desktop）

- 1280 分辨率 + P2 四头结构显存需求较高：8GB 建议 `--batch 4 --workers 4`，12GB 建议 `--batch 6~8 --workers 4`。
- 使用 `--data A:\StarRailAutoChess\YOLO\my_dataset_v15_aug\data.yaml`（若未做离线扩增则可省略 `--data`，默认读 `my_dataset_v15/data.yaml`）。

```powershell
# RTX 4070 8GB（推荐稳妥参数；产出至 YOLO/runs/v15_p2_candidate/，不触碰生产 my_model）
& $PY training\train_weighted.py `
  --data A:\StarRailAutoChess\YOLO\my_dataset_v15_aug\data.yaml `
  --model yolo11s.pt `
  --p2 `
  --rect `
  --epochs 120 `
  --batch 4 `
  --imgsz 1280 `
  --export-shape 1280x736 `
  --lr0 0.0008 `
  --workers 4 `
  --name v15_p2_candidate
```

> 若 8GB 显存仍 OOM，可将 `--imgsz 1280` 调为 `--imgsz 1024 --export-shape 1024x576` 或 `--batch 2`。

#### 方案 B：Google Colab（T4 16GB / L4 24GB / A100 40GB）

将 `YOLO/my_dataset_v15_aug/`（或 `my_dataset_v15/`）与 `YOLO/training/` 打包上传 Colab 后：

```bash
# L4 24GB / A100 40GB 推荐参数（开启 RAM 缓存与更大 batch）
python training/train_weighted.py \
  --data /content/workspace/my_dataset_v15_aug/data.yaml \
  --model yolo11s.pt \
  --p2 \
  --rect \
  --epochs 140 \
  --batch 16 \
  --imgsz 1280 \
  --export-shape 1280x736 \
  --lr0 0.001 \
  --workers 4 \
  --cache ram \
  --name v15_p2_candidate
```

> T4 16GB 请将 `--batch` 降为 `8`（或 `--imgsz 1024 --export-shape 1024x576 --batch 12`）。

### 2.4 第四步：独立原子导出与 50 帧回归门禁验收

训练完成后会自动在 `YOLO/runs/v15_p2_candidate/weights/` 生成 `best.pt` 与静态 `best.onnx`（1280×736），并写出 `YOLO/reports/yolo_per_class.json`。如需手动重新导出静态尺寸（例如测试 `1024x576` CPU 极速版）：

```powershell
& $PY training\export.py onnx --weights runs\v15_p2_candidate\weights\best.pt --imgsz 1280x736 --output runs\v15_p2_candidate\weights\best.onnx
```

随后必须运行 **50 帧逐类召回与框数一致性回归门禁**（对比新旧 ONNX + GT 标签）：

```powershell
& $PY training\eval_yolo_regression.py `
  --baseline-onnx runs\my_model\weights\best.onnx `
  --candidate-onnx runs\v15_p2_candidate\weights\best.onnx `
  --images-dir my_dataset_v15\images `
  --val-txt my_dataset_v15\val.txt `
  --labels-dir my_dataset_v15\labels `
  --max-frames 50 `
  --min-board-match-rate 0.94 `
  --max-item-miss 0 `
  --output reports\yolo_regression_diff.json `
  --strict
```

---

## 3. 晋升生产门禁标准与回滚步骤

### 3.1 晋升生产硬门禁（全部满足方可上线）

1. **15 类全覆盖无盲区**：检查 `YOLO/reports/yolo_per_class.json`，`missing_classes` 必须为空 `[]`，全部 15 类均有非零 `mAP50`；
2. **长尾与小目标大幅改善**：`slot_item` mAP50 `>= 0.97`、`drop_mineral` / `btn_auto_battle` / `slot_special_shop` mAP50 `>= 0.90`；
3. **50 帧回归门禁通过**：`eval_yolo_regression.py --strict` 返回退出码 `0`（`gate_passed: true`），`slot_front + slot_bench` 棋盘占用一致率 `>= 94%`，`slot_item` 少检帧数 `= 0`，无任何类别出现零检出；
4. **实机干跑冒烟**：用 `autochess` 下测试或离线截图验证 `DirectOnnxYoloRunner` 加载候选 `best.onnx` 正常出框。

### 3.2 显式晋升生产权重

确认门禁全过之后，执行以下命令原子备份旧生产权重为 `.bak.onnx` / `.bak.pt` 并替换：

```powershell
& $PY training\export.py onnx `
  --weights runs\v15_p2_candidate\weights\best.pt `
  --imgsz 1280x736 `
  --promote-to-prod
```

### 3.3 一键回滚步骤

若上线后实机观察发现任何异常，立即用 `.bak.*`（或 `backups/` 中时间戳归档）原子回滚：

```powershell
Copy-Item runs\my_model\weights\best.bak.onnx runs\my_model\weights\best.onnx -Force
Copy-Item runs\my_model\weights\best.bak.pt   runs\my_model\weights\best.pt   -Force
```

---

## 4. 锁定超参契约速查

- **强制几何锁定**：`fliplr=0.0`、`flipud=0.0`、`degrees=0.0`（任何非零值都会被 `validate_train_hyperparams` 拦截）
- **防畸变与小目标增强**：`rect=True`、`mosaic=0.2`、`close_mosaic=25`、`scale=0.25`、`hsv_h=0.008`、`hsv_s=0.25`、`hsv_v=0.25`、`mixup=0.10`、`copy_paste=0.12`、`auto_augment=None`
- **损失权重**：`box=7.5`、`cls=0.6`、`dfl=1.5`、`small_target_boost=1.12`（等效 `<48×48@1280` 面积判定）、`focal_gamma=0.5`、`w_c = normalize(freq_c^-0.5 × biz_c)`
- **推理分档门限**（[`direct_onnx_yolo.py`](<A:/StarRailAutoChess/autochess/core/perception/_recognizer/direct_onnx_yolo.py>:27-41)）：`btn_battle conf=0.45`、`slot_item conf=0.20 / iou=0.55`、`num_* conf=0.30`、`slot_front/bench/shop iou=0.60`
