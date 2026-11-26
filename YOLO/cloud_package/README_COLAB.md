# YOLOv11 云端训练 (Google Colab) 上传与运行指南

本文件夹 `cloud_package` 已整理好所有准备打包上传至 Google Drive 的必要文件。

---

## 包含文件清单
- **`my_dataset.zip`**: 已去重并清洗完毕的高纯净度数据集（1,110 张图片与对应标注）
- **`train_weighted.py`**: 类别敏感加权惩罚训练脚本（btn_battle 3.0x, slot_item 2.0x, slot_shop 1.5x），支持 `argparse` 命令行参数（`[epochs] [batch_size] [--imgsz] [--half]`）、自动构建/无损修复跨平台 `train.txt` 与 `val.txt`、权重自动备份至 `backups/` 及默认 FP32（可选 `--half` FP16）动态 ONNX 导出
- **`train_colab.ipynb`**: 预置好的 Colab 快速启动 Notebook
- **`yolo11n.pt`**: 官方预训练初始底模权重
- **`requirements.txt`**: 依赖项列表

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
4. 运行加权训练 `!python train_weighted.py 30`（默认 `epochs=50, batch_size=16, imgsz=960`，默认导出 FP32 动态 ONNX，加 `--half` 可启用 FP16）；
5. 自动将训练出的 `best.pt`、`best.onnx` 与 `backups/` 回传存入 Google Drive 的 `YOLO_Train/runs/` 目录。
