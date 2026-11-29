# YOLOv11s-P2（15 类 · v4）Google Colab 云端训练指南

本目录位于 `A:\StarRailAutoChess\YOLO\cloud_package_yolo11s_15cls_v4_p2\`，包含开箱即用的 Colab 15 类 P2 小目标头升级训练包。

## 一、上传到 Google Drive（最快只需传 2 个小文件！）
1. 在 Google Drive 根目录新建文件夹 **`YOLO_Train_v15_P2`**；
2. 上传本目录里的 2 个文件（合计不到 **100 KB**）：
   - `train_colab_v15_p2.ipynb`
   - `code_v4_p2.zip`
3. **数据集免重复上传**：Notebook 会自动检测你之前上传在 `MyDrive/YOLO_Train_11s/my_dataset.zip` 的 15 类 v3 数据集包；如果云盘里没有，再把 `YOLO/cloud_package_yolo11s_15cls_v3/my_dataset.zip` 上传到 `MyDrive/YOLO_Train_v15_P2/` 即可。

## 二、Colab 一键运行
1. 在 Google Drive 中右键 `train_colab_v15_p2.ipynb` -> 用 **Google Colaboratory** 打开；
2. 顶部菜单确认：`代码执行程序` -> `更改运行时类型` -> **T4 / L4 / A100 GPU**；
3. 点击 **全部运行**，Notebook 会自动完成：
   - 解压 15 类真值集并校验 `nc==15` & `names==CLASS_NAMES`；
   - 按场次 + MD5 去重重划分（`--resplit --val-ratio 0.18 --time-gap-minutes 20`，防超大场次导致 train/val 失衡，保证 `val` 严格在目标比例 `±5%` 误差内、15 类全覆盖且 `val` 零泄漏）；
   - 长尾类（`btn_refresh` / `num_pop` / `drop_mineral` / `num_hp` / `btn_auto_battle` / `slot_special_shop`，默认 `--tail-classes 1,4,9,10,13,14 --max-synth-images 400`）离线 Copy-Paste 扩增至 `>= 400` 框/类；
   - 启动 `yolo11s-p2-15cls.yaml` 四检测头矩形加权训练（140 epochs，自动按显存选 batch）；
   - 原子导出并校验静态 `1280x736` `best.onnx` + 逐类 `yolo_per_class.json`，备份回 `MyDrive/YOLO_Train_v15_P2/outputs/v15_p2_candidate/`。

## 三、下载回本地验收与晋升生产
将云端产出的 `best.pt`、`best.onnx` 放至 `A:\StarRailAutoChess\YOLO\runs\v15_p2_candidate\weights\`，按 `docs/RETRAIN_HANDOFF_YOLO_V15.md` 第 2.4 & 3.2 节跑 50 帧回归门禁通过后执行 `--promote-to-prod` 即可无缝上线。
