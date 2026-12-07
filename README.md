# HSR-CurrencyWars-cli

<div align="center">

**《崩坏：星穹铁道》「货币战争」（S2）纯视觉全自动引擎 & AI Agent 协同控制平台**

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](CHANGELOG.md)
[![CI](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/verify.yml/badge.svg)](https://github.com/HIJKkds/HSR-CurrencyWars-cli/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#快速安装与启动)

*纯视觉感知 · 零内存读写 · 100% 本地运行 · 硬件急停熔断 · 内置自动引擎 + AI Agent 双轨驱动*

</div>

---

## 核心特性

- **内置全自动对局**：YOLOv11 + ArcFace + PP-OCRv4 本地视觉感知，`ScreenStateRouter v3` 界面路由 + **58 维双头 ONNX 模型**（买牌排序 + 经济决策），支持**定量打 N 局**自动暂停与**演练模式**零风险试用。
- **一体化原生桌面端**：Tauri v2 桌面端统一托管本地后端（`127.0.0.1:18765`）、实时预览、原生策略/账号练度调参台、战报复盘与游戏右上角穿透 HUD（`F9` 显隐）。
- **多平台 AI Agent 协同**：内置标准 **MCP stdio 服务**与 **DSH 原生插件**，兼容 Claude Code / Codex CLI / Antigravity / DSH / Grok Build，提供 **8 个 `cw_*` 工具**、**30 个语义动作**与 **19 类 SSOT 知识查询**。
- **Rust 原生加速 & 无头仿真器**：`cw-core` 提供低延迟截屏与拟人输入；`cw_sim` 支持无游戏窗口的高难基准评测与蒸馏训练。

## 快速安装与启动

### 1. 环境自检（源码运行推荐）

```powershell
python scripts\preflight_check.py
```

### 2. 启动桌面端

右键 `currency-war-desktop.exe` 选择 **「以管理员身份运行」**（源码开发：`cd autochess\desktop && npm run tauri dev`）：

- 首次建议先在标题栏保持 **「演练模式」**（不控键鼠）或直接**上传本地截图**验证识别效果，确认无误后再切「实机模式」。
- **快捷键**：`F7` 启动/暂停 · `F8` 单帧截图 · `F9` 显隐 HUD · `Shift + Esc`（或鼠标移至屏幕极左上角）立即触发急停熔断。

### 3. 接入 AI Agent（保持桌面端运行）

```powershell
# 一键安装至 Claude Code / Codex CLI / Antigravity / DSH（支持 --targets 与 --dry-run）
node cli_plugin\install_agent_plugins.mjs

# 或手动通过官方 CLI 注册 MCP
claude mcp add --transport stdio currency-wars -- node cli_plugin/mcp/server.mjs
codex mcp add currency-wars -- node cli_plugin/mcp/server.mjs
```

也可直接调用便携 CLI：

```powershell
$CW = "cli_plugin\cw.cmd"
& $CW status --lite
& $CW config --target-matches 3
& $CW observe --with-hints
& $CW act wait-until --until ready --timeout 45
& $CW query playbook
& $CW daemon release
```

## 常用排查与验证命令

```powershell
# 1. 环境与模型权重体检（缺包 / GPU 加速 / 端口占用）
python scripts\preflight_check.py

# 2. 查看后端启动日志与 18765 端口状态
Get-Content autochess\logs\api_server.log -Tail 40
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:18765/api/v1/system/health -TimeoutSec 2
netstat -ano | findstr 18765

# 3. 清理残留状态文件（报「会话令牌失配 / 401」时执行后重启桌面端）
Remove-Item autochess\logs\cw_api_server.json -ErrorAction SilentlyContinue

# 4. 前台手动启动后端查看完整 Traceback
YOLO\.venv\Scripts\python.exe autochess\api_server.py --host 127.0.0.1 --port 18765
```

**常见问题：**
- **启动后鼠标不动**：确认标题栏已从「演练模式」切到「实机模式」、已**以管理员身份运行**（避免 Windows UIPI 拦截）、且游戏窗口处于前台。
- **A 卡 / 核显支持**：无 CUDA 时 ONNXRuntime 会自动回退 DirectML 或 CPU。

**开发者验证（CI 门禁）：**

```bash
python scripts/ast_guard.py --check && python scripts/ast_guard.py --check-prod-paths
python autochess/tools/verify_data.py --strict
PYTHONPATH=autochess:YOLO:. python -m unittest autochess.tests.test_lineup_ranker_v2 autochess.tests.test_match_quota autochess.tests.test_unknown_unit_guard autochess.tests.test_regression_fixes cw_sim.tests.test_cw_sim -v
```

## 模块与文档

- **代码模块**：[`autochess/`](autochess/README.md) · [`YOLO/`](YOLO/README.md) · [`cw-core/`](cw-core/README.md) · [`cli_plugin/`](cli_plugin/README.md) · [`cw_sim/`](cw_sim/README.md) · `contract/cw-bridge.v1.json`
- **进阶文档**：[项目综合说明](docs/PROJECT_GUIDE.md) · [安全策略](SECURITY.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md) · [模型 v2 重训策略](docs/RETRAIN_HANDOFF_LINEUP_RANKER_V2.md)

---

本项目仅供学习、计算机视觉与 AI Agent 决策研究交流，遵循 [MIT License](LICENSE) 开源；仅采用纯视觉识别与标准系统输入接口，不含任何内存修改或封包篡改功能；对使用本项目程序进行游戏导致的任何意外后果概不负责。
