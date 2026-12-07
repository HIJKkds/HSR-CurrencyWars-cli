# Changelog

All notable changes to **HSR-CurrencyWars-cli** are documented in this file.

## [1.1.0] - 2026-12-07

全面升级至 **v2.2 双头 58 维阵容排序 + 经济决策模型**、**ScreenStateRouter v3 画面路由**、**原生 Tauri React Studio 整合**与 **Agent Bridge 30 动作 / 19 类查询**，并完成 23 项全仓 P1/P2/P3 深度审计清零与模型重训。

### ✨ 核心新特性
- **58 维双头 ONNX 模型（`lineup_ranker.onnx` v2.2）**：
  - 在 51 维基础上新增 7 维 S2 深度先验特征（账号星魂强度 `account_power_signal`、羁绊强度 `bond_viability_score`、禁用自动角色标记 `is_banned_auto_role`、生存需求匹配、普攻协同、装备优先级与 `plane2_hp_pivot_urgency`），联合 26 维宏观经济头（`economy_head`）。
  - 修复第 57 维 `plane2_hp_pivot_urgency` 因上下文漏写 `"hp"` 导致的恒为 `0` 缺陷、`v22_account_signal_aug` 标签截断上限（`3.0 → 4.5`）及稀疏条件特征归一化方差下限保护，并基于全量 9 份对局/蒸馏 pairs 重训导出：攻略验证 `top1_hit = 0.9863 / ndcg3 = 0.9799 / trap_avoid = 1.0`，自博弈验证 `top1_hit = 0.8634 (+2.0%) / ndcg3 = 0.8201 / mrr = 0.9240`，经济头验证 `accuracy = 0.8779 / macro_f1 = 0.8916`。
- **ScreenStateRouter v3 独立画面状态分类器**：
  - 引入轻量 `screen_state_router.onnx`，与规则兜底融合提升复杂弹窗、长战斗与过场帧归类稳定性，并新增战斗 OCR 特征归类与光环角标星级防误读守卫。
- **原生 Tauri React Studio 全面统一**：
  - 将独立 HTML Studio 页面完全收口至原生 Tauri + React 应用（含账号星魂配置、特殊多选覆盖、主角光环/茶歇、别名/伙伴/阶段与一键 ZIP 导出），并退役独立旧版 HTML 页面。
- **Agent Bridge & MCP 插件升级（30 语义动作 / 19 类查询）**：
  - 新增 `roll_and_buy` 原子批量搜买原语（支持常规商店 `1~5` / `d` / `f` 快捷键加速）、`cw overlay clear` 轻量清空播报、以及 `cw_query(kind="playbook", name="<主C>")` 一步拉齐主 C 站位/搭档/BIS/光环与首领红线。
  - 兼容 `equipment`/`--name`/`--unit`/`--item`/`advance` 等高频 CLI 别名，`strategy` 直接附带 `prior_bias`，`record_match` 不再覆盖精修公共经验条目，HTTP `/query` `limit` 上限统一对齐至 `500`。

### 🛡️ 23 项审计加固（4×P1 + 10×P2 + 9×P3）
- **安全与并发**：彻底移除 `ClickMode.BACKGROUND_MSG` 旁路并补全 `park_cursor_safely` 急停前置检查；修复 `ClickMode.FAST_RESTORE` 吞掉 `SendInput` 失败的问题；修复 `ScreenStateRouter._ensure_loaded` 双重检查锁竞态；消除 `claim_takeover()` 与 `EngineService.start()` 的 TOCTOU 互斥空窗。
- **状态机与坐标**：修复 `ledger_sync._has_protagonist_halo` 误读不存在属性导致的光环 2★→3★ 防闪烁守卫失效；`btn_auto_battle` 快路径同步更新 `current_state` 与 `match_quota`；修复 `CoordinateTransformer.capture_to_client` 在跨分辨率/DPI 缩放下先扣边框再缩放引起的坐标偏移。
- **Studio 与仿真器**：修复 `apiClient.parseErrorPayload` 丢弃 `error` 文案、CSV 输入框输入逗号被吞（新增 `CsvInput.tsx`）、投资倍率无法输入 `0.5`、`rule_id` 无法清空、Tab 卸载丢弃 `special_rules` 防抖保存、以及 Tauri 环境下 ZIP 导出 IPC base64 兜底与 413 响应；`cw_sim` 改为直接从 `season_rules.yaml` 动态加载全量装备角色/羁绊/分类约束；CI `verify.yml` 扩展为全量 `pytest` + 前端 `vitest run`。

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
