# Currency Wars CLI / DSH 独立插件包 (`cli_plugin/`)

本目录将货币战争的 **外部 Agent 插件壳层**（终端 CLI、DSH 原生 Cordis 工具、Antigravity 技能包与置顶思维悬浮窗入口）从主程序 `autochess/` 中独立出来，实现清晰分层：

```text
A:\StarRailAutoChess\
├── autochess/          # 核心视觉感知 + 操控引擎 + 桌面端 GUI（共享底座）
├── YOLO/               # 模型权重与训练管线
└── cli_plugin/         # ← 独立外部 Agent 插件包（零硬编码路径，可单独分发/挂载）
    ├── bridge.py       # 独立 Python 入口（通过 CW_APP_DIR 或相对路径自动发现 autochess/）
    ├── cw.cmd / cw.ps1 # 跨目录便携 CLI 启动器（stdout 纯 UTF-8 JSON）
    ├── cw_admin.cmd    # 一键 Windows UAC 提权启动守护进程 (127.0.0.1:18766)
    ├── cw_overlay.cmd  # 一键打开置顶 Agent 思维悬浮窗
    └── dsh/            # DSH 原生插件（7 个 cw_* 工具 + install_dsh_plugin.mjs + SKILL.md）
```

## 低速按需截屏与临时截图策略（JSON-First · 零污染主仓）
- **默认按需低速截屏（`--capture-mode on_demand`，`--capture-interval 0.35`）**：CLI/Agent 以阅读结构化 JSON 为主，仅在 `observe` 时按需抓取单帧，**不常驻 60fps 后台截屏线程**（空闲 0% 截屏占用）；若显式切换 `--capture-mode stream`，也默认限速 `--capture-fps 2.0`；
- 插件/CLI 标注截图默认不生成（引导模型优先读 JSON、尽量少读图）；仅在排障传 `--save-annotated` 时写入系统临时目录 `%TEMP%\currency_wars_cli_captures\live_annotated.jpg`（单文件覆盖写，与本体 `live_preview.jpg` 一致）；
- 即使 Agent 误传 `autochess/` 下的路径，运行时也会自动重定向至 `%TEMP%\currency_wars_cli_captures\`；
- 守护进程关闭（`cw daemon stop`）或桥接释放时自动清理临时目录。

## 快速使用

```powershell
$CW = "A:\StarRailAutoChess\cli_plugin\cw.cmd"
& $CW daemon start                            # 实机模式自动弹 UAC 提权 + 随游戏自动维护置顶思维悬浮窗
& $CW daemon restart --dry-run                # 优雅重启守护进程并切换模式
& $CW status --lite                           # 极简检查窗口/前台/管理员状态（~110 字符）
& $CW observe --with-hints                    # 默认紧凑 JSON（省略 box/center，省 ~29% Token）+ 利息/对子/可合配方提示
& $CW observe --lite                          # 超轻量轮询包（≤260 字符，帧未变自动返回 unchanged:true）
& $CW act wait-until --until ready            # 本地低频等待战斗/过场结束（1 次调用替代 60 轮空转）
& $CW act buy --index 0 --observe-after       # 全局与动作参数前后置均兼容，报错也严格输出 UTF-8 JSON
& $CW query item 折叠小刀                      # 基础散件自动内联可合成成装 builds_into 与效果说明
& $CW daemon stop                             # 优雅关闭守护进程、自动关闭悬浮窗并清理临时截图
```

## 安装 / 同步到 DSH
```powershell
node A:\StarRailAutoChess\cli_plugin\dsh\install_dsh_plugin.mjs
```

> 可通过环境变量 `CW_APP_DIR` 与 `CW_PYTHON` 指向任意位置的 `autochess/` 与 `.venv`（即使把 `cli_plugin/` 单独拷贝到别处也能直接运行）。
