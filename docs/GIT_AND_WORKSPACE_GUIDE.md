# StarRailAutoChess 统一 Git 仓库与工作区使用指南

> **适用版本**：Monorepo (`A:\StarRailAutoChess`)  
> **远端仓库**：`origin` → `https://github.com/HIJKkds/HSR-CurrencyWars-cli.git`（Private 私有仓库，`main` 分支）  
> **更新日期**：2026-11-29  
> **仓库布局**：统一单仓管理 `autochess/`（原 `working/`，决策中枢、Agent 接口层与桌面端）与 `YOLO/`（视觉感知底座）

---

## 1. 背景与目录架构

此前仓库建在盘符根目录 `A:\.git`，通过白名单过滤 `working/` 与 `YOLO/`，存在以下隐患：
- IDE 仅打开子目录时常无法识别盘符根 `.git`，且在存放大量其他软件与文档的盘符根目录放置 `.git` 存在误操作风险；
- 早期提交混入了训练集备份图片与历史归档权重，导致 `.git` 膨胀至 **368 MB**。

现在项目已整合为独立、干净的统一单仓 **`A:\StarRailAutoChess`**：

```text
A:\StarRailAutoChess\
├── .git\                         # 独立单仓 Git 元数据（约 160 MB，无历史垃圾）
├── .gitignore                    # 根级过滤规则（缓存、IDE 配置、临时日志等）
├── README.md                     # 仓库总览入口
├── docs\
│   └── GIT_AND_WORKSPACE_GUIDE.md # 本文档
├── autochess\                    # 决策与控制中枢（原 working/）
│   ├── .gitignore                # 忽略 captures/、desktop 构建产物等
│   ├── core\                     # 分层业务核心（infra / perception / season / decision / state_machine）
│   ├── api\ & web\ & desktop\    # FastAPI 后端、Web 调优台、Tauri 桌面端
│   ├── data\ & assets\           # 声明式规则表（YAML/JSON）与赛季资产
│   ├── tests\                    # 单元 / 集成 / 契约 / 压力测试套件
│   ├── tools\                    # 采集、切片、标注导出与调优脚本
│   └── start_desktop.bat         # 一键启动（已改为自动定位 ..\YOLO\.venv）
└── YOLO\                         # 视觉感知与特征度量底座
    ├── .gitignore                # 忽略 .venv/、原始图像、压缩包、历史备份；保留核心推理模型
    ├── .venv\                    # 统一 Python 3.11.9 虚拟环境（PyTorch CUDA + ONNX + PyQt6）
    ├── deep_metric\              # DINOv2 / MobileNetV3 特征检索与图库
    ├── rapid_ocr\                # PP-OCRv4 文本/数字识别引擎与模型
    ├── runs\my_model\weights\    # 仅追踪当前生产权重 best.onnx 与 best.pt
    ├── my_dataset\               # 追踪标注 labels/ 与配置，忽略原始图片 images/
    └── training\ & scripts\      # 训练、评估、导出工具链
```

---

## 2. 切换 IDE 工作区与清理旧目录（重要！）

为防止后续编辑落入旧目录造成**双目录分叉**，请务必按以下步骤完成切换：

### 第一步：将 IDE 工作区切换为唯一目录
1. 关闭当前打开旧路径（`A:\working`、`A:\YOLO`）的 IDE 窗口和占用终端；
2. 在 Antigravity / VS Code 中选择 **打开文件夹** -> **`A:\StarRailAutoChess`**；
3. 如仍需使用标注目录，可按需额外添加 `A:\label` 到多根工作区，但**不要再打开旧的 `A:\working` 或 `A:\YOLO`**；
4. 在左侧源代码管理（Source Control）面板确认识别到 `A:\StarRailAutoChess`（分支 `main`）。

### 第二步：核对后删除旧目录（可释放约 23 GB 空间）
在确认 `A:\StarRailAutoChess` 下测试与启动均正常后，执行以下 PowerShell 命令删除旧目录：

```powershell
# 删除前建议先确认无未同步改动
Remove-Item -Recurse -Force "A:\working"
Remove-Item -Recurse -Force "A:\YOLO"
```

> [!TIP]
> 若提示文件被占用，先关闭所有打开旧目录的 IDE 窗口、终端或后台 `python.exe` 进程，再执行删除即可。

---

## 3. Git 追踪与忽略策略

本仓库采用**“源码 + 配置 + 图库 + 当前生产推理模型全追踪，训练原始数据与构建产物严过滤”**策略：

### 已纳入 Git 追踪的核心推理模型（11 个核心模型/索引文件，约 175 MB）

| 模块 | 文件路径 | 大小 | 说明 |
| :--- | :--- | ---: | :--- |
| YOLO 检测 | `YOLO/runs/my_model/weights/best.onnx` | 36.57 MB | 生产端侧 15 分类 ONNX 检测模型 |
| YOLO 检测 | `YOLO/runs/my_model/weights/best.pt` | 18.37 MB | 生产 PyTorch 权重 |
| ArcFace 分类 | `YOLO/deep_metric/models/arcface_slot_classifier.onnx` | 13.89 MB | L2 槽位角色/装备 ArcFace ONNX 分类器 |
| DeepMetric | `YOLO/deep_metric/models/dinov2_vits14.onnx` | 84.26 MB | DINOv2-Small 特征提取主干（< 100 MB 限制） |
| DeepMetric | `YOLO/deep_metric/models/metric_mobilenetv3.onnx` | 6.09 MB | MobileNetV3 轻量特征模型 |
| DeepMetric | `YOLO/deep_metric/gallery/gallery_features*.npz` | ~4.0 MB | 角色/装备特征向量索引 |
| RapidOCR | `YOLO/rapid_ocr/models/ch_PP-OCRv4_det_infer.onnx` | 4.53 MB | OCR 文本检测模型 |
| RapidOCR | `YOLO/rapid_ocr/models/ch_PP-OCRv4_rec_infer.onnx` | 10.35 MB | OCR 文本识别模型 |
| RapidOCR | `YOLO/rapid_ocr/models/ch_ppocr_mobile_v2.0_cls_infer.onnx` | 0.56 MB | OCR 方向分类模型 |
| 阵容 ML 排序 | `autochess/data/ml/models/lineup_ranker.onnx` | 0.67 MB | 40 维账号无关阵容排序器 ONNX 权重 |

### 已严格忽略的大体积与运行时目录
- **虚拟环境**：`YOLO/.venv/`（约 5.6 GB）
- **训练原始图片与压缩包**：`YOLO/my_dataset/images/`、`YOLO/my_dataset/labels.cache`、`*.zip`（`cloud_package*/my_dataset.zip` 合计约 10 GB）
- **历史训练归档与备份权重**：`YOLO/runs/archive/`、`YOLO/runs/my_model/weights/backups/`、`YOLO/runs/my_model/weights/last.pt`、`YOLO/weights/`、`YOLO/deep_metric/runs/`
- **运行时截图、日志与会话状态**：`autochess/captures/`、`autochess/logs/`、`autochess/shot_*.png`、`autochess/crop_*.png`、`autochess/data/sessions/`
- **前端与桌面端构建产物**：`autochess/desktop/node_modules/`、`autochess/desktop/dist/`、`autochess/desktop/src-tauri/target/`
- **个人规则笔记与未脱敏对局记录**：`autochess/data/user_special_rule_notes.json`、`autochess/data/ml/live_match_logs/`、`autochess/data/ml/user_settlement_matches.jsonl`
- **Python 缓存与日志**：`__pycache__/`、`.pytest_cache/`、`*.log`

---

## 4. 环境、路径规范与日常验证

### 路径编写规范
- 项目核心代码、测试与工具脚本均已改造为**动态相对路径**（基于 `Path(__file__).resolve()` 及 `core.infra.config.SystemConfig` 自动发现同级 `../YOLO` 目录）。
- **新增脚本与测试时，请勿硬编码 `A:\working`、`A:\StarRailAutoChess\autochess` 或 `A:\YOLO`**，统一使用：
  - Python 业务代码：`from core.infra.config import get_project_root, get_yolo_home`
  - 独立脚本/测试：`Path(__file__).resolve().parents[N]`
  - 批处理脚本：`%~dp0` 相对路径

### 常用验证与启动命令

```powershell
# 1. 验证虚拟环境与 GPU/核心库
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -c "import torch, onnxruntime, cv2, faiss, PyQt6, rapidocr_onnxruntime, fastapi, ultralytics; print('OK', torch.__version__, 'CUDA=', torch.cuda.is_available())"

# 2. 运行单元与桌面端集成测试
cd A:\StarRailAutoChess\autochess
..\YOLO\.venv\Scripts\pytest.exe tests/unit tests/integration/test_desktop_api.py -q

# 3. 启动桌面端（自动调用 ..\YOLO\.venv）
A:\StarRailAutoChess\autochess\start_desktop.bat
```

---

## 5. 日常 Git 工作流与远程推送说明

### 日常提交建议
```powershell
cd A:\StarRailAutoChess

# 查看变更与差异
git status -sb
git diff --stat

# 按功能分组暂存并提交
git add autochess/...
git commit -m "feat(decision): 简明描述本次改动"

# 查看最近提交历史
git log --oneline --decorate -n 10
```

### 后续如需推送到 GitHub / Gitee
```powershell
cd A:\StarRailAutoChess
git remote add origin <你的仓库URL>
git push -u origin main
```

> [!NOTE]
> 当前追踪的最大单文件为 `YOLO/deep_metric/models/dinov2_vits14.onnx`（**84.26 MB**），小于 GitHub 的 100 MB 单文件硬限制（Gitee 免费版通常限制 100 MB）。
> 如果未来替换更大的模型文件（接近或超过 100 MB），请先启用 `git lfs track "*.onnx"` 或改由网盘/Release 分发，避免直接提交进普通 Git 对象库导致推送被拒。
