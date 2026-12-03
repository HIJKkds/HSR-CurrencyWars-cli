# YOLOv11 云端训练 (Google Colab) 上传与运行指南

本文件夹 `cloud_package` 已整理好所有准备打包上传至 Google Drive 的必要文件。
训练脚本已合并为**单一参数化入口** `train_weighted.py`（原多份重复拷贝的配置全部由 `--preset` 复现）。

---

## 包含文件清单
- **`my_dataset.zip`**: 已去重并清洗完毕的高纯净度数据集（1,110 张图片与对应标注，10 类）
- **`train_weighted.py`**: 类别敏感加权惩罚训练脚本（合并版单一入口）
  - 预置方案 `--preset n10 | s15 | s15-hires | auto`，覆盖数据集路径、模型规模、类别权重、epochs/batch/imgsz、输出目录等全部差异参数
  - 其余任何参数均可用 CLI 逐项覆盖（`--epochs --batch --imgsz --model --penalty --focal-gamma --lr0 --patience --mosaic ...`）
  - 自动构建/无损修复跨平台 `train.txt` 与 `val.txt`、自动备份最佳权重至 `best.pt/backups/`、训练后导出 ONNX（默认 FP32 动态轴，`--half` 可开 FP16）并输出验证集整体/分类指标
- **`train_colab.ipynb`**: 预置好的 Colab 快速启动 Notebook
- **`yolo11n.pt`**: 官方预训练初始底模权重（`s15` / `s15-hires` 预置会在缺失时自动下载 `yolo11s.pt`）
- **`requirements.txt`**: 依赖项列表

---

## 预置方案一览（`--preset`）

| 预置 | 对应历史脚本 | 模型 | epochs / batch / imgsz | 类别惩罚 | focal | 关键超参 |
| --- | --- | --- | --- | --- | --- | --- |
| `n10` | 原 `cloud_package/train_weighted.py` | `yolo11n.pt` | 50 / 16 / 960 | 0:3.0 7:1.5 8:2.0 | 1.5 | lr0=0.002, patience=18, 自动续训 best.pt |
| `s15` | 原 `cloud_package_yolo11s_15cls/` | `yolo11s.pt` | 80 / 16 / 960 | 0:3.0 7:1.5 8:2.0 | 1.5 | lr0=0.002, patience=25 |
| `s15-hires` | 原 `cloud_package_yolo11s_15cls_v2/` 与 `_v3/` | `yolo11s.pt` | 100 / 8 / 1280 | 0:2.0 7:1.2 8:1.5 | 0.5 | AdamW lr0=0.001, cls=0.8, fliplr=0, mosaic=0.4, close_mosaic=20 |
| `auto`（默认） | — | 按 `data.yaml` 的 `nc` 选择 | — | — | — | `nc<=10` → `n10`，否则 → `s15-hires` |

查看全部预置与最终生效配置：

```bash
python train_weighted.py --list-presets
python train_weighted.py --dry-run --preset s15-hires   # 只打印配置，不训练
```

---

## 3 步在 Google Colab 上开启训练

### 第一步：上传到 Google Drive
1. 打开 [Google Drive](https://drive.google.com/)。
2. 在网盘根目录下新建一个名为 **`YOLO_Train`** 的文件夹。
3. 将本文件夹下的全部文件（或将整个文件夹内容）上传到 Google Drive 的 `YOLO_Train` 中：
   ```text
   Google Drive/
   └── YOLO_Train/
       ├── my_dataset.zip
       ├── train_weighted.py
       ├── train_colab.ipynb
       ├── yolo11n.pt
       └── requirements.txt
   ```

### 第二步：在 Colab 中打开并配置 GPU
1. 在 Google Drive 中，双击打开 **`train_colab.ipynb`**（关联 Google Colaboratory 打开）。
2. 在 Colab 顶部菜单栏点击：**代码执行程序 -> 更改运行时类型**。
3. 将 **硬件加速器** 改选为 **T4 GPU**（或 A100 / L4），点击保存。

### 第三步：顺序点击运行
依次点击执行 Notebook 中的 5 个单元格：
1. 挂载 Google Drive 并安装依赖；
2. 自动从 Google Drive 将 `my_dataset.zip` 极速解压到 Colab 本地 NVMe 磁盘；
3. 自动生成 Linux 环境路径的 `train.txt` 与 `val.txt`；
4. 运行加权训练 `!python train_weighted.py --preset n10 --epochs 30`（默认 `epochs=50, batch=16, imgsz=960`，默认导出 FP32 动态 ONNX，加 `--half` 可启用 FP16）；
5. 自动将训练出的 `best.pt`、`best.onnx` 与 `backups/` 回传存入 Google Drive 的 `YOLO_Train/runs/` 目录。

---

## 常用命令

```bash
# 兼容旧用法：位置参数 epochs / batch（其余取当前数据集对应的 auto 预置）
python train_weighted.py 30
python train_weighted.py 30 16

# 复现历史版本配置
python train_weighted.py --preset n10
python train_weighted.py --preset s15
python train_weighted.py --preset s15-hires --cache ram      # 等价原 v3 的 --cache ram

# 完全自定义（逐项覆盖预置）
python train_weighted.py --preset s15-hires --model yolo11m.pt \
    --epochs 150 --batch 4 --imgsz 1536 --penalty "0=2.2,7=1.3,8=1.6" \
    --focal-gamma 0.6 --name v15_hires_m --no-rect

# 只做一次续训微调并跳过导出/评测
python train_weighted.py --preset n10 --resume-best --no-export --no-val
```

## 主要参数说明

| 参数 | 说明 |
| --- | --- |
| `--preset` | `auto`(默认) / `n10` / `s15` / `s15-hires`；亦接受别名 `legacy`、`15cls`、`v2`、`v3`、`hires` |
| `--data` | 数据集 `data.yaml` 路径（默认 `<脚本目录>/my_dataset/data.yaml`） |
| `--model` | 基础预训练权重（默认随预置：`yolo11n.pt` / `yolo11s.pt`） |
| `--epochs` `--batch` `--imgsz` | 训练规模，覆盖预置默认 |
| `--penalty` | 类别惩罚倍率，如 `"0=3.0,7=1.5,8=2.0"`；`none` 表示不额外加权 |
| `--focal-gamma` `--small-target-boost` | Quality Focal 指数 / 小目标局部增强系数 |
| `--optimizer` `--lr0` `--lrf` `--patience` `--box` `--cls` `--dfl` | 优化器与损失增益 |
| `--mosaic` `--close-mosaic` `--fliplr` `--erasing` `--hsv-s` `--hsv-v` `--rect` | 数据增强控制（UI 场景建议 `--fliplr 0`） |
| `--resume-best` / `--no-resume-best` | 是否从 `runs/<name>/weights/best.pt` 增量续训（默认随预置） |
| `--cache` | `ram` / `disk` / 空（关闭） |
| `--project` `--name` | 输出根目录与实验名（默认 `runs/my_model`） |
| `--half` `--onnx-shape` `--static-onnx` `--no-export` `--no-val` | 导出与评测开关 |
| `--dry-run` | 只打印解析后的完整配置，不写文件、不训练 |

> 提示：原 `cloud_package_yolo11s_15cls`、`_v2`、`_v3` 目录中的重复训练脚本已可由本脚本 `--preset s15` /
> `--preset s15-hires` 完整复现，无需再单独维护副本。
