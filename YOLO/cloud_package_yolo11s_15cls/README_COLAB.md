# YOLOv11s（15 类）Google Colab 云端训练上传包指南

本目录 `A:\YOLO\cloud_package_yolo11s_15cls` 已整理完毕，可直接上传至 Google Drive 在 Colab 上使用 **YOLOv11s (`yolo11s.pt`)** 进行训练。

---

## 一、目录文件清单
- **`my_dataset.zip`**（886.2 MB）：294 张原图 + 294 个已重映射类别 ID 的标注文件 + 均衡分层划分清单（`train.txt` 250 张 / `val.txt` 44 张）+ `data.yaml` + `classes.txt`
- **`train_weighted.py`**：基于原 `A:\YOLO\cloud_package\train_weighted.py` 升级的自包含训练脚本（默认 `yolo11s.pt`、`epochs=80`、`batch=16`、`imgsz=960`，保留 `btn_battle` 3.0x / `slot_item` 2.0x / `slot_shop` 1.5x 惩罚与小目标 1.3x 增益，自动导出动态 ONNX 并评测全 15 类指标）
- **`train_colab.ipynb`**：Colab 一键运行 Notebook（含 Drive 挂载、高速解压、Linux 路径自愈、YOLOv11s 训练与结果回传）
- **`requirements.txt`**：依赖列表

> 说明：`yolo11s.pt` 预训练底模无需手动上传，Colab 运行训练时 Ultralytics 会自动秒级下载。

---

## 二、类别 ID 映射表（兼容原 0~9 索引）
已自动将 Label Studio 导出的字母序索引重映射为项目标准顺序（0~9 与 `A:\StarRailAutoChess\autochess` 现有代码 100% 兼容，10~14 为新增 5 类）：

| ID | 类别名 | 总框数 | 训练集框数 | 验证集框数 |
|---:|---|---:|---:|---:|
| 0 | `btn_battle` | 164 | 141 | 23 |
| 1 | `btn_refresh` | 78 | 68 | 10 |
| 2 | `btn_buy_exp` | 77 | 65 | 12 |
| 3 | `num_gold` | 84 | 71 | 13 |
| 4 | `num_pop` | 36 | 31 | 5 |
| 5 | `slot_front` | 813 | 695 | 118 |
| 6 | `slot_bench` | 698 | 591 | 107 |
| 7 | `slot_shop` | 277 | 238 | 39 |
| 8 | `slot_item` | 841 | 700 | 141 |
| 9 | `drop_mineral` | 24 | 21 | 3 |
| 10 | `num_hp` | 41 | 35 | 6 |
| 11 | `num_stage` | 78 | 65 | 13 |
| 12 | `slot_partner` | 80 | 68 | 12 |
| 13 | `btn_auto_battle` | 24 | 20 | 4 |
| 14 | `slot_special_shop` | 53 | 46 | 7 |

- 总图片数：**294 张**（正样本 162 张 + 背景负样本 132 张）
- 训练集：**250 张**（正样本 138 张 + 背景 112 张）
- 验证集：**44 张**（正样本 24 张 + 背景 20 张）
- 总标注框：**3,368 个**

---

## 三、3 步在 Google Colab 开启训练

1. **上传到 Google Drive**：
   在 Google Drive 根目录新建文件夹 **`YOLO_Train_11s`**，将本目录全部文件上传进去：
   ```text
   Google Drive/
   └── YOLO_Train_11s/
       ├── my_dataset.zip
       ├── train_weighted.py
       ├── train_colab.ipynb
       ├── requirements.txt
       └── README_COLAB.md
   ```
2. **开启 Colab GPU**：
   在 Google Drive 中双击打开 `train_colab.ipynb` → 顶部菜单 **代码执行程序 → 更改运行时类型 → 硬件加速器选择 T4 GPU**（或 L4 / A100）。
3. **顺序运行 5 个单元格**：
   自动完成挂载、解压、保留分层划分的 Linux 路径修复、YOLOv11s 80 轮加权训练与 ONNX 导出，并把 `best.pt`、`best.onnx` 及评估图表自动同步回 Google Drive 的 `YOLO_Train_11s/runs/`。
