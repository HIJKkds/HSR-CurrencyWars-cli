# YOLOv11s（15 类）Google Colab 云端训练上传包指南 (v2)

本目录 `A:\YOLO\cloud_package_yolo11s_15cls_v2` 已整理完毕，可直接上传至 Google Drive 在 Colab 上使用 **YOLOv11s (`yolo11s.pt`)** 进行训练。

---

## 一、目录文件清单
- **`my_dataset.zip`**（2482.8 MB）：705 张图片 + 705 个已重映射类别 ID 的标注文件 + 按图片 MD5 分组防泄漏的分层划分清单（`train.txt` 599 张 / `val.txt` 106 张）+ `data.yaml` + `classes.txt`
- **`train_weighted.py`**：基于 `A:\YOLO\cloud_package_yolo11s_15cls\train_weighted.py` 调优的自包含训练脚本（默认 `yolo11s.pt`、`epochs=100`、`batch=8`、`imgsz=1280`、`optimizer=AdamW`、`lr0=0.001`、`cls=0.8`、`focal_gamma=0.5`、`fliplr=0.0`、`erasing=0.0`、`mosaic=0.4`、`close_mosaic=20`，保留 `btn_battle` 2.0x / `slot_item` 1.5x / `slot_shop` 1.2x 惩罚与小目标 1.3x 增益，自动导出动态 ONNX 并评测全 15 类指标）
- **`train_colab.ipynb`**：Colab 一键运行 Notebook（含 Drive 挂载、高速解压、Linux 路径自愈、YOLOv11s 训练与结果回传）
- **`requirements.txt`**：依赖列表

> 说明：`yolo11s.pt` 预训练底模无需手动上传，Colab 运行训练时 Ultralytics 会自动下载。

---

## 二、类别 ID 映射表（兼容原 0~9 索引）
已自动将 Label Studio 导出的字母序索引重映射为项目标准顺序（0~9 与既有代码 100% 兼容，10~14 为新增 5 类）：

| ID | 类别名 | 总框数 | 训练集框数 | 验证集框数 |
|---:|---|---:|---:|---:|
| 0 | `btn_battle` | 276 | 236 | 40 |
| 1 | `btn_refresh` | 126 | 105 | 21 |
| 2 | `btn_buy_exp` | 151 | 122 | 29 |
| 3 | `num_gold` | 159 | 129 | 30 |
| 4 | `num_pop` | 64 | 50 | 14 |
| 5 | `slot_front` | 1,554 | 1,256 | 298 |
| 6 | `slot_bench` | 1,373 | 1,113 | 260 |
| 7 | `slot_shop` | 519 | 422 | 97 |
| 8 | `slot_item` | 2,063 | 1,640 | 423 |
| 9 | `drop_mineral` | 30 | 27 | 3 |
| 10 | `num_hp` | 70 | 54 | 16 |
| 11 | `num_stage` | 150 | 120 | 30 |
| 12 | `slot_partner` | 156 | 127 | 29 |
| 13 | `btn_auto_battle` | 286 | 242 | 44 |
| 14 | `slot_special_shop` | 112 | 90 | 22 |

- 总图片数：**705 张**（正样本 408 张 + 背景负样本 297 张；按图片内容 MD5 分组共 562 组，确保重复/过采样样本不会跨训练集与验证集泄漏）
- 训练集：**599 张**（正样本 347 张 + 背景 252 张）
- 验证集：**106 张**（正样本 61 张 + 背景 45 张）
- 总标注框：**7,089 个**

---

## 三、3 步在 Google Colab 开启训练

1. **上传到 Google Drive**：
   在 Google Drive 根目录新建文件夹 **`YOLO_Train_11s`**（若已有旧版请先备份或替换），将本目录全部文件上传进去：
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
   自动完成挂载、解压、保留分层划分的 Linux 路径修复、YOLOv11s 100 轮（`imgsz=1280`）加权训练与 ONNX 导出，并把 `best.pt`、`best.onnx` 及评估图表自动同步回 Google Drive 的 `YOLO_Train_11s/runs/`。
