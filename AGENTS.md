# AGENTS.md — HSR-CurrencyWars-cli Agent 接入指引

本仓库内置标准 **MCP（Model Context Protocol）** 工具服务（`cli_plugin/mcp/server.mjs`）与 **DSH 原生插件**（`cli_plugin/dsh/index.js`），完整实战操控规范见 [`cli_plugin/dsh/SKILL.md`](cli_plugin/dsh/SKILL.md)。

## 工具使用原则

1. **优先调用 8 个 `cw_*` MCP/原生工具**：`cw_status`、`cw_daemon`、`cw_observe`、`cw_act`、`cw_config`、`cw_query`、`cw_overlay`、`cw_coach`。仅在未挂载 MCP 工具的纯终端环境下回退至 `cli_plugin/cw.cmd`。
2. **统一受控后端**：所有实时操作均直连桌面端（`CurrencyWarDesktop`）托管的 `127.0.0.1:18765`（`/api/v1/agent`），不要自行拉起独立守护进程。
3. **文本优先（Text-First）与低 Token 纪律**：
   - `cw_observe` 默认 `compact=true`、`with_hints=false`，正常回合只读结构化 JSON/OCR，不读截图；
   - 自动战斗或画面波动期（`hud.auto_combat` / `hud.in_action` / `hud.auto_battle_visible` / `hud.screen_fluctuating` / `state.id == "combat"`）严禁读图，直接调用 `cw_act(action="wait_until", params={"until": "combat_end"})` 或 `until="ready"`；
   - 知识库按需查询：开局先查 `cw_query(kind="lessons", max_chars=1500)` + `cw_query(kind="kb", name="index")`，再按需拉取单章或对应场景表（共 18 类，支持 `limit`/`offset` 分页与 `kind="prior"` 蒸馏先验）。
4. **双轨隔离**：实机 `cw_act` 会自动接管并停止内置自动引擎；交还控制权时调用 `cw_daemon(command="release")`。在内置自动模式运行期间监考时，使用无侵入的 `cw_coach(command="poll")` 与 `cw_coach(command="guide")`。
5. **安全红线**：`dry_run` 单调收紧；`reset_abort` 需显式 `confirm: true`；遵守「随便骰子」零装备规则与受保护角色禁卖守卫。
6. **定量对局与结束评判**：可通过 `cw_config(target_matches=n)`（`0` 表示无限）设定目标局数（启动默认计入第 1 局，大厅首次检测到的开始按钮不重复计数）。会话结束评判为以下任一条件满足：① 用户主动终止；② `cw_observe` 返回 `hud.match_quota.quota_reached === true`（或 `cw_act(action="battle")` / `wait_until` 返回 `reason="match_quota_reached"`）。达标后应立即停止继续开局、记录本批战报并调用 `cw_daemon(command="release")` 交还控制权。
