# YOLOv11s（15 类）Google Colab 云端训练上传包指南 (v3)

本目录 `A:\YOLO\cloud_package_yolo11s_15cls_v3` 已整理完毕，整合了清理后的 `project-1`（575 份）与 `project-9`（367 份，匹配 `game-screenshots\images` 357 张 + `captures\sessions` 10 张），可直接通过 `google-colab-cli` 或 Google Drive 在 Colab 上使用 **YOLOv11s (`yolo11s.pt`)** 进行训练。

---

## 一、目录文件清单
- **`my_dataset.zip`**（2911.3 MB）：942 张图片 + 942 个已重映射类别 ID 的标注文件 + 按图片 MD5 分组防泄漏的分层划分清单（`train.txt` 802 张 / `val.txt` 140 张）+ `data.yaml` + `classes.txt`
- **`train_weighted.py`**：复用 `v2` 精度调优版自包含训练脚本（默认 `yolo11s.pt`、`epochs=100`、`batch=8`、`imgsz=1280`、`optimizer=AdamW`、`lr0=0.001`、`cls=0.8`、`focal_gamma=0.5`、`fliplr=0.0`、`erasing=0.0`、`mosaic=0.4`、`close_mosaic=20`，保留 `btn_battle` 2.0x / `slot_item` 1.5x / `slot_shop` 1.2x 惩罚与小目标 1.3x 增益，自动导出动态 ONNX 并评测全 15 类指标）
- **`train_colab.ipynb`**：Colab 一键运行 Notebook
- **`requirements.txt`**：依赖列表

---

## 二、类别 ID 映射表（兼容原 0~9 索引）
已自动将 Label Studio 导出的字母序索引重映射为项目标准顺序（0~9 与既有代码 100% 兼容，10~14 为新增 5 类）：

| ID | 类别名 | 总框数 | 训练集框数 | 验证集框数 |
|---:|---|---:|---:|---:|
| 0 | `btn_battle` | 646 | 549 | 97 |
| 1 | `btn_refresh` | 236 | 181 | 55 |
| 2 | `btn_buy_exp` | 402 | 329 | 73 |
| 3 | `num_gold` | 416 | 340 | 76 |
| 4 | `num_pop` | 197 | 160 | 37 |
| 5 | `slot_front` | 4,115 | 3,329 | 786 |
| 6 | `slot_bench` | 3,631 | 2,967 | 664 |
| 7 | `slot_shop` | 1,100 | 889 | 211 |
| 8 | `slot_item` | 4,996 | 4,006 | 990 |
| 9 | `drop_mineral` | 57 | 49 | 8 |
| 10 | `num_hp` | 209 | 169 | 40 |
| 11 | `num_stage` | 404 | 329 | 75 |
| 12 | `slot_partner` | 414 | 339 | 75 |
| 13 | `btn_auto_battle` | 59 | 50 | 9 |
| 14 | `slot_special_shop` | 305 | 246 | 59 |

- 总图片数：**942 张**（正样本 645 张 + 背景负样本 297 张；按图片内容 MD5 分为 929 组，确保重复图片不会跨 `train`/`val` 泄漏）
- 训练集：**802 张**（正样本 550 张 + 背景 252 张）
- 验证集：**140 张**（正样本 95 张 + 背景 45 张）
- 总标注框：**17,187 个**
