# Currency Wars CLI / DSH 独立插件包 (`cli_plugin/`)

本目录将货币战争的 **外部 Agent 插件壳层**（终端 CLI、DSH 原生 Cordis 工具、Antigravity 技能包与置顶思维悬浮窗入口）从主程序 `autochess/` 中独立出来，实现清晰分层：

```text
<repo_root>\
├── autochess/          # 核心视觉感知 + 操控引擎 + 桌面端 GUI（共享底座）
├── YOLO/               # 模型权重与训练管线
├── contract/           # 跨端单一真源契约 cw-bridge.v1.json（Python / Rust / Node 共用）
└── cli_plugin/         # ← 独立外部 Agent 插件包（零硬编码路径，可单独分发/挂载）
    ├── bridge.py       # 独立 Python 入口（通过 CW_APP_DIR 或相对路径自动发现 autochess/）
    ├── cw.cmd / cw.ps1 # 跨目录便携 CLI 启动器（stdout 纯 UTF-8 JSON）
    ├── cw_admin.cmd    # 一键以管理员身份拉起（统一后端由桌面端托管）
    ├── cw_overlay.cmd  # 一键唤醒游戏右上角 Tauri 思维悬浮窗（不创建进程）
    ├── dsh/            # DSH 原生插件（8 个 cw_* 工具 + install_dsh_plugin.mjs + SKILL.md）
    └── antigravity/    # Antigravity(Gemini) 插件副本真源（SKILL.md + cw.cmd/cw.ps1，由安装脚本同步）
```

## 架构：唯一受控后端 + 游戏右上角 Tauri 悬浮窗

| 组成 | 端口 / 形态 | 说明 |
| :--- | :--- | :--- |
| **统一后端（唯一）** | `127.0.0.1:18765`，前缀 `/api/v1/agent` | 由 **CurrencyWarDesktop** 独占托管（FastAPI）；状态发现文件 `logs/cw_api_server.json`，令牌 `CW_API_TOKEN` |
| **悬浮窗** | **Tauri HUD，贴合游戏右上角** | 全鼠标穿透、失焦不隐、`WDA_EXCLUDEFROMCAPTURE` 防截屏、`F9` 显隐；由桌面端常驻托管，**零 PyQt 进程** |
| **实时推流** | `EventBus` 主题 `agent.feed` → `/ws/events` | `observe` / `act` / `overlay/push` / `overlay/clear` / `coach(guide)` 自动广播到右上角 HUD |
| **legacy（已弃用）** | `18766`，无前缀 | 仅当显式 `CW_ALLOW_LEGACY_DAEMON=1` + `CW_BRIDGE_PORT=18766` 时启用；**默认严格走 18765 统一接管锁** |

> 启动方式只有一种：**打开货币战争桌面端**。`cw daemon start` 在线时纯复用（`already_running`），离线返回 `desktop_backend_not_running` 引导；`cw daemon stop` 拒绝强杀托管后端（关闭桌面端即自动清理整个进程树）。

## 能力规模（与 `contract/cw-bridge.v1.json` 严格一致）

| 维度 | 数量 | 说明 |
| :--- | :--- | :--- |
| 原生工具 | **8** | `cw_status` / `cw_daemon` / `cw_observe` / `cw_act` / `cw_config` / `cw_query` / `cw_overlay` / `cw_coach` |
| 只读查询 | **19** | `summary` `playbook` `role` `bond` `item`（兼容 `equipment`）`recipe` `guides` `kb` `dossier` `blackbox_stats` `strategy` `environment` `halo` `boss` `affix` `partner` `special_rules` `lessons` `prior`（支持 `limit<=500` / `offset` 分页与 `--name` 别名；`max_chars` 默认 1500 / 硬上限 2400） |
| 语义动作 | **30** | 含批量原子搜买 `roll_and_buy`（支持商店 `1~5`/`d`/`f` 快捷键）、`retract` / `set_protagonist` / `hover` / `scroll` / `reset_abort` 与本地等待 `wait_until` |

## 低速按需截屏与临时截图策略（JSON-First · 零污染主仓）
- **默认按需低速截屏（`--capture-mode on_demand`，`--capture-interval 0.35`）**：CLI/Agent 以阅读结构化 JSON 为主，仅在 `observe` 时按需抓取单帧，**不常驻 60fps 后台截屏线程**（空闲 0% 截屏占用）；若显式切换 `--capture-mode stream`，也默认限速 `--capture-fps 2.0`；
- 插件/CLI 标注截图默认不生成（引导模型优先读 JSON、尽量少读图）；仅在排障传 `--save-annotated` 时写入系统临时目录 `%TEMP%\currency_wars_cli_captures\live_annotated.jpg`（单文件覆盖写）；
- 即使 Agent 误传 `autochess/` 下的路径，运行时也会自动重定向至 `%TEMP%\currency_wars_cli_captures\`；
- 守护进程关闭（`cw daemon stop`）或桥接释放时自动清理临时目录。

## 文本优先（Text-First）读图纪律

1. Play 与 Coach 模式下，**95% 以上的决策只读结构化 JSON / OCR 文本**：`hud`、`board`/`bench`/`shop`/`bag`、`modal.cards[].ocr`、`modal.boss_preview`（首领/词缀/奇遇伙伴/克制对策）、`modal.protagonist_slot`、`buttons.extra`、`ocr_summary`、`hints`；Coach 侧读 `cw_coach(poll)` 返回的 `milestones[].summary` 与 `reading_policy="text_first"`。
2. **只有三种情况才按需读图**：某条里程碑 `needs_image_review === true`、OCR 文本确实缺失、或 `state.id == "unknown"` 持续无法归类（此时先看自动附带的像素 `diagnostics`）。
3. `state.id == "unknown"` 时自动附带 `frame_changed` / `diff_mean` / `brightness` / `dhash`，可直接区分黑屏加载、画面静止与过场动画，**无需截图**。

### 自动战斗 / 画面波动**禁读图**铁律（覆盖以上全部条款）

只要 `hud.auto_combat`、`hud.in_action`、`hud.auto_battle_visible`（检出 `btn_auto_battle`）、`state.id == "combat"`、`hud.screen_fluctuating` **任一为真**：
- **绝对禁止** `--save-annotated`、禁止打开/读取任何截图（含里程碑 JPEG）；
- `observe` 会附带 `hud.do_not_read_image: true` 与 `hud.recommended_action`，直接照做：
- 用 `& $CW act wait-until --until combat-end --timeout 45`（自动战斗）或 `--until ready`（波动期）本地等待；
- Coach 侧 `derive_image_review()` 对这些帧强制 `needs_image_review=false`，战斗里程碑永远不会索要图片。

### 局后公共经验记忆（`agent_lessons_memory.md`）与字数控管

| 约束 | 数值 |
| :--- | :--- |
| 单条教训 | **<= 140 字（硬上限）**，建议 **<= 120 字** |
| 条目上限 | **15 条**（FIFO 淘汰最旧的非置顶条目，`pinned` 受保护） |
| 读取预算 | 默认 **1500 字**，**硬上限 2400 字**，最小 200 字 |

- 开局读一次：`& $CW query lessons --max-chars 1500`；
- 每局结算写一条：`& $CW coach record-lesson --lesson "…<=120字…" --carry 阿格莱雅 --bond 连击 --outcome clear --grade SSS`；
- 按需裁剪：`& $CW coach prune-lessons --keep 10`（或 `--match-id` / `--clear-non-pinned`）。

## 快速使用

```powershell
$CW = "<repo_root>\cli_plugin\cw.cmd"
# 唯一启动方式：先打开货币战争桌面端（CurrencyWarDesktop）→ 自动托管 18765 后端 + 右上角 Tauri 悬浮窗
& $CW daemon status                           # unified_api | legacy_daemon | absent
& $CW daemon start                            # 在线纯复用 {already_running, unified_backend, port:18765}；离线回 desktop_backend_not_running
& $CW daemon release                          # 释放 Agent 实机接管锁，允许桌面端恢复内置自动对局
& $CW status --lite                           # 极简检查窗口/前台/管理员/熔断状态
& $CW observe --with-hints                    # 默认紧凑 JSON（省略 box/center，省 ~29% Token）+ 利息/对子/可合配方提示
& $CW observe --lite                          # 超轻量轮询包（≤260 字符，帧未变自动返回 unchanged:true）
& $CW act wait-until --until ready --timeout 45   # 本地低频等待战斗/过场结束（1 次调用替代 60 轮空转，上限 600s）
& $CW act roll-and-buy --targets 绯英,风堇 --min-gold 30 --max-rolls 10  # 原子批量搜牌与购买（支持快捷键加速）
& $CW act retract --from front:0 --to bench:2     # 场上单位撤回备战席空位（下场，不进出卖区）
& $CW act set-protagonist --from front:1          # 主角光环界面把场上角色拖入固定主角位 protagonist:0（自动适配迷你棋盘）
& $CW act reset-abort --confirm                   # 解除物理急停熔断锁存（status.fused → false）
& $CW act batch --json '[{"action":"buy","index":0}]' --allow-shifting-handles  # 移位句柄护栏显式放行
& $CW query playbook 绯英                         # 一步拉齐主 C 站位/搭档/BIS 散件/光环/首领红线
& $CW query boss 可可利亚                       # 首领 SSOT + 机制克制对策
& $CW query special-rules                      # 用户特殊规则备注 + 特殊多选权重表
& $CW coach poll --since-offset 0 --since-seq 0  # 教练看板：reading_policy=text_first + milestones[].summary
& $CW query lessons --max-chars 1500              # 开局读跨局公共复盘经验（严格控字数）
& $CW coach record-lesson --lesson "阿格莱雅单核位面2前必须凑齐火力风暴潮+反重力皮靴" --grade SSS  # 每局结算写 1 条 <=120 字
& $CW coach prune-lessons --keep 10              # 裁剪旧条目（置顶受保护）
& $CW overlay say --thinking "..." --plan "..." --output "..."   # 实时推送到游戏右上角 Tauri 悬浮窗（F9 显隐/全穿透/失焦不隐）
& $CW overlay clear                              # 局末轻量清空本局 HUD 播报
# 结束：直接关闭桌面端（后端 + 引擎 + 悬浮窗一起退出）；cw daemon stop 会拒绝强杀托管后端
```

### 安全铁律

- **`dry_run` 严格单调（只紧不松）**：禁止 `True -> False`；试图用 `cw_config(dry_run=false)` 放开会被 `monotonic_dry_run_violation` 拒绝，必须 `cw_daemon(command="start", dry_run=false)` 以 UAC 提权重启；
- **`click_mode` 仅 `physical` / `fast_restore`**，`background_msg` 已移除（PostMessage 直发会绕过前台焦点守护）；
- **`batch` 移位句柄护栏**：同一批次内多个 `bag:*` / `mineral:*` 会被 `shifting_handle_in_batch` 拒绝，需拆分或显式 `allow_shifting_handles=true`；
- **`reset_abort` 必须 `confirm: true`**，熔断锁存期间所有动作与等待都会被 `emergency_abort` 拦截。

## 主流 Agent 平台官方协议接入（MCP + Agent Skills）

`cli_plugin/mcp/server.mjs` 是零第三方依赖的标准 **MCP（Model Context Protocol）stdio JSON-RPC 2.0** 服务端，直接复用 `cli_plugin/dsh/index.js` 中的全部 8 个 `cw_*` 工具实现（单一真源，零重复代码）。

| 平台 | 官方协议 / 配置位置 | 一键接入命令 |
| :--- | :--- | :--- |
| **一键全平台安装** | 自动同步 DSH + Antigravity + Claude Code + Codex | `node cli_plugin/install_agent_plugins.mjs` |
| **Claude Code** | 项目级 `.mcp.json`（已内置开箱即用）或 `~/.claude.json` + `~/.claude/skills/currency-wars-cli/SKILL.md` | `claude mcp add --transport stdio currency-wars -- node cli_plugin/mcp/server.mjs` |
| **OpenAI Codex CLI** | `~/.codex/config.toml` (`[mcp_servers.currency-wars]`) + `AGENTS.md` + `~/.agents/skills/currency-wars-cli/SKILL.md` | `codex mcp add currency-wars -- node cli_plugin/mcp/server.mjs` |
| **Google Antigravity** | `~/.gemini/config/mcp_config.json` (`mcpServers.currency-wars`) + `~/.agents/skills/currency-wars-cli/SKILL.md` | `node cli_plugin/install_agent_plugins.mjs --targets antigravity` |
| **DeepSeek Harness (DSH)** | 原生 Cordis 插件 (`dsh-currency-wars`) + `~/.agents/skills/currency-wars-cli/SKILL.md` | `node cli_plugin/dsh/install_dsh_plugin.mjs` |
| **Grok Build / Windsurf** | 标准 MCP stdio（直接复用仓库根目录 `.mcp.json`） | 在 MCP 设置中指向 `node cli_plugin/mcp/server.mjs` |

> 支持 `--dry-run` 预览安装变更，以及 `--targets dsh,antigravity,claude,codex` 按需指定目标平台；所有已有配置文件在修改前自动生成带时间戳的 `.bak-*` 备份。

### 仅安装 / 同步 DSH（兼容入口）
```powershell
node cli_plugin\dsh\install_dsh_plugin.mjs
```

> 该脚本是幂等的：把 `dsh-currency-wars` 装进所有现存 DSH profile 的 `node_modules`、在 `cordis.patch.yml` 注册插件、同步 `~/.agents/skills/currency-wars-cli/SKILL.md`，并在检测到 `~/.gemini/config/plugins/currency-wars-cli` 时把 `cli_plugin/antigravity/` 的 `SKILL.md` 与 `cw.cmd` / `cw.ps1` 一并同步过去（缺失该目录则跳过，不影响退出码）。

> 可通过环境变量 `CW_REPO_DIR` / `CW_APP_DIR` / `CW_PYTHON` 指向任意位置的仓库根、`autochess/` 与 `.venv`（即使把 `cli_plugin/` 单独拷贝到别处也能直接运行）。
