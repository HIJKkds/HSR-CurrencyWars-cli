# Changelog

All notable changes to **HSR-CurrencyWars-cli** are documented in this file.

## [1.0.0] - 2026-12-05

首个公开稳定发布版本，覆盖《崩坏：星穹铁道》「货币战争：入画奇航」（S2 / V4.7）全流程视觉自动化、AI Agent 协同控制、Rust 原生数据面与无头仿真训练闭环。

### ✨ 核心亮点
- **统一桌面端与原生悬浮窗（Tauri v2 + React）**：
  - 唯一受控 FastAPI 本地后端（`127.0.0.1:18765`）+ 右上角鼠标穿透 Tauri HUD（`F9` 显隐、失焦不隐、防截屏遮挡）。
  - 首次无痛试用闭环：支持「演练模式（不控制键鼠）」开关与未检测到游戏时的「上传本地截图测试识别」入口。
  - 预览画面按需内存 JPEG 渲染与节流，彻底释放自动战斗快路径，零磁盘 I/O。
- **双轨智能决策系统**：
  - **轨 1（内置全自动引擎）**：机会式状态机 + 40 维 ML 阵容排序器 + A8_20 教师策略蒸馏先验（盲测 100% 通关率、+12.24 平均剩余血量），自动应对商店决策、站位部署、装备三桶合成/拆装/重铸、投资环境/策略/主角光环/奇遇伙伴/茶歇/补给/奇美拉等全场景。
  - **轨 2（外部 AI Agent 插件）**：提供 8 个原生 DSH 工具、便携 CLI（`cw.cmd`/`cw.ps1`）与 Antigravity 技能，支持 28 个语义动作、18 类可分页 SSOT 知识查询（含 `prior` 蒸馏先验与 `kb` 轻量目录索引 `name="index"`）及文本优先（Text-First）低 Token 监考模式。
- **Rust 原生数据面（`cw-core`）**：
  - Win32 窗口探测、16:9 0px 几何换算、无锁三缓冲截屏、WindMouse 拟人轨迹、ONNX 推理与用户级 ACL 命名管道服务。
- **独立无头仿真器（`cw_sim`）**：
  - 纯 Python 标准库 + 可选 Rust 加速，支持全机制回放、A/B 评测、DNA 进化、先验蒸馏与排序样本导出。

### 🛡️ 安全与稳定性加固
- **硬件级急停与隔离**：修复 `FAST_RESTORE` 急停前置、`cw-core` `reset_abort` 与 `dry_run` 共享门闩分离、`wait_until` 并发收紧防回滚，以及 Agent 接管与内置引擎的全生命周期互斥隔离（覆盖 `observe` / `act` / `wait_until` / `capture_milestone`）。
- **权限与本机鉴权**：修复 Windows 管理员态状态文件 ACL（按登录用户真实 SID 授权）、Tauri `relaunch_as_admin` 计划任务安全前置校验、Studio `tauri.localhost` Origin 放行与流式 10MB 请求体上限。
- **零崩溃与资源治理**：完成全仓 57 项缺陷清零（涵盖 64 位 Windows `ctypes` 句柄签名、三缓冲并发消费与 pin 归属、WGC/BitBlt 句柄回收、`runner.stop()` 防 Use-After-Close、ArcFace 异常越界守卫、`board_ledger` 换人/升星装备回收与人口重算、DirectML/CUDA 显存释放等）。
- **隐私与插件净化**：彻底移除 DSH 插件被动抓取聊天回合的 `agent/turn-stopping` 钩子，清理全仓硬编码本机路径。
