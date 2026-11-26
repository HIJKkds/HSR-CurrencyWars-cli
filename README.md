# StarRailAutoChess Monorepo (`working/` + `YOLO/`)

《崩坏：星穹铁道》「货币战争：入画奇航」多模态视觉自动化与战术决策系统统一代码仓库（v3.1.0）。

## 仓库结构

```text
StarRailAutoChess/
├── working/    # 决策与控制中枢（DAG 编排、状态机、经济/羁绊策略、Web/Tauri 桌面端、测试套件）
└── YOLO/       # 视觉感知与特征度量底座（YOLOv11 检测、DeepMetric 特征检索、PP-OCRv4、训练工具链）
```

详细文档请参阅：
- 仓库、工作区切换与 Git 使用指南：[docs/GIT_AND_WORKSPACE_GUIDE.md](docs/GIT_AND_WORKSPACE_GUIDE.md)
- 决策与控制中枢：[working/README.md](working/README.md)
- 视觉感知底座：[YOLO/README.md](YOLO/README.md)

## 运行环境

- 统一虚拟环境位于 `YOLO/.venv`（Python 3.11.9）
- 启动桌面端：`working/start_desktop.bat`
- 运行测试：
  ```powershell
  cd working
  ..\YOLO\.venv\Scripts\pytest.exe tests/unit
  ```

## Git 追踪策略

- **已追踪**：`working/` 与 `YOLO/` 全部源码、配置、文档、测试、图库资产及核心推理模型（`YOLO/runs/my_model/weights/best.{onnx,pt}`、`YOLO/deep_metric/models/*.onnx`、`YOLO/rapid_ocr/models/*.onnx`）。
- **已忽略**：虚拟环境（`.venv/`）、训练原始图片与压缩包（`my_dataset/images/`、`*.zip`）、历史训练归档（`runs/archive/`、`runs/my_model/weights/backups/`）、运行时截图（`working/captures/`）与前端构建产物（`desktop/node_modules/`、`desktop/src-tauri/target/`）。
