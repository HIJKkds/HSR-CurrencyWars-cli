# AGENTS.md — HSR-CurrencyWars-cli Agent 接入指引

本仓库内置标准 **MCP（Model Context Protocol）** 工具服务（`cli_plugin/mcp/server.mjs`）与 **DSH 原生插件**（`cli_plugin/dsh/index.js`），完整实战操控规范见 [`cli_plugin/dsh/SKILL.md`](cli_plugin/dsh/SKILL.md)。

## 工具使用原则

1. **优先调用 8 个 `cw_*` MCP/原生工具**：`cw_status`、`cw_daemon`、`cw_observe`、`cw_act`、`cw_config`、`cw_query`、`cw_overlay`、`cw_coach`。仅在未挂载 MCP 工具的纯终端环境下回退至 `cli_plugin/cw.ps1`（PowerShell 推荐，避免 `cmd.exe` 转义 `->` 和引号）或 `cli_plugin/cw.cmd`（支持 `buy-exp --times N`、`pickup-all-minerals`、`--b64`/`--stdin`）。
2. **统一受控后端**：所有实时操作均直连桌面端（`CurrencyWarDesktop`）托管的 `127.0.0.1:18765`（`/api/v1/agent`），不要自行拉起独立守护进程。
3. **文本优先（Text-First）与低 Token 纪律（含未知界面兜底）**：
   - `cw_observe` 默认 `compact=true`、`with_hints=false`，正常回合只读结构化 JSON/OCR，不读截图；
   - 自动战斗或画面波动期（`hud.auto_combat` / `hud.in_action` / `hud.auto_battle_visible` / `hud.screen_fluctuating` / `state.id == "combat"`）严禁读图，直接调用 `cw_act(action="wait_until", params={"until": "combat_end"})` 或 `until="ready"`（内置闪黑/过曝门禁与多帧连续确认）；
   - **无法识别稳定态兜底**：当非战斗稳定帧出现 `state.id == "unknown"` 且返回 `unknown_fallback` 时，具备视觉能力的 Agent 应读取 `unknown_fallback.image_path` 确认画面；纯文本 Agent 应读取 `unknown_fallback.ocr_elements`（含每段文本与像素中心坐标 `center`）并用 `click(x, y)` 定位操作。
   - **未识别 `slot_shop` 标注区 OCR 兜底**：若识别模型无法辨认某个 `slot_shop`（`needs_ocr: true` / `hud.shop_ocr_hint`）且程序未执行 OCR，可针对其标注框 `box` 执行一次 OCR（如 `cw_observe(run_ocr=true)` 或局部标注区 OCR）。
   - **高危二次确认弹窗**：`modal.text` / `modal.danger_warning` 会显式透出居中确认框正文（如替换已有光环提示），确认前务必先读 `modal.text`。
   - 知识库按需查询（强引导）：开局先查 `cw_query(kind="lessons", max_chars=1500)`，锁定主 C 后直接调 1 次 **`cw_query(kind="playbook", name="<主C>")`** 拿齐站位/搭档限制/BIS散件配方/光环与首领词缀红线，再按需查其余场景表（共 19 类，支持 `limit`/`offset` 分页与 `next_queries` 链式引导）。
4. **双轨隔离**：实机 `cw_act` 会自动接管并停止内置自动引擎；交还控制权时调用 `cw_daemon(command="release")`。在内置自动模式运行期间监考时，使用无侵入的 `cw_coach(command="poll")` 与 `cw_coach(command="guide")`。
5. **安全红线**：`dry_run` 单调收紧；`reset_abort` 需显式 `confirm: true`；遵守「随便骰子」零装备规则与受保护角色禁卖守卫。
6. **定量对局与结束评判**：可通过 `cw_config(target_matches=n)`（`0` 表示无限）设定目标局数（启动默认计入第 1 局，大厅首次检测到的开始按钮不重复计数）。会话结束评判为以下任一条件满足：① 用户主动终止；② `cw_observe` 返回 `hud.match_quota.quota_reached === true`（或 `cw_act(action="battle")` / `wait_until` 返回 `reason="match_quota_reached"`）。达标后应立即停止继续开局、记录本批战报并调用 `cw_daemon(command="release")` 交还控制权。
